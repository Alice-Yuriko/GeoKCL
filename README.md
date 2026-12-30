# GeoKCL

**GeoKCL: A Knowledge-Enhanced Contrastive Learning Framework for Hyper-Relation Extraction from Geological Reports**

## Overview

GeoKCL extracts directed core triplets and their associated qualifiers from geological reports. A BERT encoder represents entity spans. A position-aware network and a qualifier interaction network combine global attention with multi-scale convolutions to predict entities, core relations, and qualifier relations.

Stage I trains the extractor with separate contrastive objectives for the two relation roles. Stage II continues extraction training with geological knowledge contrast, using positive and negative descriptions and a set of spatial and geological rules.

## Project structure

```text
GeoKCL/
├── src/geokcl/     Model, losses, data readers, training, decoding, and metrics
├── configs/        Training, inference, and experiment settings
├── scripts/        Command-line entry points
├── examples/       Synthetic sentences, knowledge examples, labels, and toy vocabulary
└── tests/          Data, model, checkpoint, and evaluation tests
```

## Requirements and installation

Use Python 3.11 or newer, PyTorch 2.8 or newer within the 2.x series, and Transformers 4.57.1. Run commands from the repository root.

```bash
git clone https://github.com/Alice-Yuriko/GeoKCL.git
cd GeoKCL
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Alternatively, use `conda env create -f environment.yml` followed by `conda activate geokcl`.

## Quick start

Run the tests and a short two-stage CPU example with a randomly initialized, single-layer BERT. The example uses only the supplied synthetic data and vocabulary.

```bash
python -B -m unittest discover -s tests -v
python -B scripts/cpu_smoke.py --out outputs/demo
```

The run writes checkpoints under `outputs/demo/stage1/` and `outputs/demo/stage2/`. Inspect `stage2/initialization.json` for the transferred parameters, `test.metrics.json` for evaluation, and `raw.predictions.jsonl` for predictions from plain text. Use a fresh output directory for each run.

## Data preparation

The defaults in [base.json](configs/base.json) read UTF-8 JSON Lines from `data/train.jsonl`, `data/dev.jsonl`, and `data/test.jsonl`. Each line describes one sentence with a unique ID. Spans are zero-based character offsets with an exclusive end. The following example places a sandstone layer above a mudstone layer and records its contact with shale.

```json
{"id":"s1","text":"砂岩层位于泥岩层上部，与页岩层相接。","entities":[[0,3,"Entity"],[5,8,"Entity"],[12,15,"Entity"]],"gold":[{"head":[0,3],"relation":"上部","tail":[5,8],"qualifiers":[{"relation":"相接","entity":[12,15]}]}]}
```

Use one `gold` entry per directed core, with an empty `qualifiers` list for an unqualified core. Every referenced span must occur in `entities`. The [label map](examples/label.json) groups numeric IDs by entity, core relation (`[r]`), and qualifier relation (`[k]`). Omit those prefixes in sentence records.

Provide one knowledge group per line in `data/knowledge.jsonl`. Use a key from the [rule definitions](src/geokcl/rules.json). The reader also accepts a JSON array, as in [knowledge.json](examples/knowledge.json).

```json
{"input_text":"砂岩层位于泥岩层上部。","contrastive_samples":{"governing_knowledge":"空间关系规律-反对称性","positive_sample":"泥岩层位于砂岩层下部。","negative_sample":"砂岩层位于泥岩层上部，泥岩层也位于砂岩层上部。"}}
```

Place a local BERT checkpoint in `models/bert/` with `config.json`, `vocab.txt`, and compatible weights. The character vocabulary must include `[unused1]` through `[unused4]` for entity markers. Set `max_length` to accommodate the sentence plus four special tokens. Set `max_entities` to cover the candidate spans.

To override paths, create `configs/local.json` with `{"base":"base.json","encoder":"models/bert","confirmed":false}`. Configuration inheritance resolves relative to the JSON file. Data and model paths resolve relative to the repository root.

```bash
python -B scripts/check_data.py --config configs/local.json --out outputs/audit
```

Review `outputs/audit/manifest.json` for file fingerprints, duplicates, and overlap with development and test sentences. Training rejects overlap by default. Set `confirmed` to `true` in your local configuration after checking the data and encoder.

## Training

### Stage I: Relation-supervised contrastive learning

Train the extraction heads and encoder jointly with contrastive losses for core and qualifier labels.

```bash
python -B scripts/train_stage1.py --config configs/local.json --out outputs/stages
```

### Stage II: Geological knowledge-enhanced contrastive learning

The default `init` setting, `shared`, transfers the encoder and extraction network from Stage I. Use `encoder` to transfer only BERT. Stage II combines extraction loss with knowledge contrastive loss and disables the Stage I contrastive objective.

```bash
python -B scripts/train_stage2.py --config configs/local.json --checkpoint outputs/stages/stage1/best.pt --out outputs/stages
```

To run both stages and evaluate the final model in one command, use the following alternative.

```bash
python -B scripts/train_full.py --config configs/local.json --out outputs/full
```

Use `--device cuda` for a CUDA device. Each stage selects `best.pt` by complete hyper-relation micro-F1 on the development set. To resume at an epoch boundary, use the same stage command and output directory with `--resume` pointing to that stage's `last.pt`. Omit `--checkpoint` when resuming.

## Inference and evaluation

These commands use the quick-start checkpoint. For your own model, supply its configuration and checkpoint. Plain text input needs only `id` and `text` per line.

```bash
python -B scripts/predict.py --config configs/cpu_smoke.json --checkpoint outputs/demo/stage2/best.pt --input examples/raw.jsonl --entity-mode raw --out outputs/predict
python -B scripts/evaluate.py --config configs/cpu_smoke.json --checkpoint outputs/demo/stage2/best.pt --out outputs/eval
python -B scripts/score.py --input outputs/eval/test.predictions.jsonl
```

Prediction writes `input.predictions.jsonl`. In `raw` mode, GeoKCL proposes spans up to `span_width` characters and retains at most `max_entities` candidates. The default evaluation protocol, `provided`, takes candidate boundaries from `entities`. Use `--entity-mode raw` to evaluate from text alone. Evaluation checks the test file against the checkpoint's data fingerprint.

The scorer reports corpus micro-precision, recall, and F1. Core matching requires exact directed head and tail spans and the relation label. Complete matching additionally requires the same set of qualifier labels and entity spans. Repeated cores within a sentence share a deduplicated qualifier set.

## Ablation studies

Generate the [ablation plan](configs/ablation.json) and [hyperparameter grid](configs/hyperparameter.json) without training.

```bash
python -B scripts/run_ablation.py
python -B scripts/run_hyperparameter.py
```

The five variants are the full model, Stage I without contrastive supervision, Stage I alone, Stage II without geological laws, and Stage II without spatial rules. For custom runs, create a local configuration inheriting from `ablation.json` or `hyperparameter.json` and supply the verified paths and `confirmed` setting. Pass it via `--config` and add `--execute` to run the plan. Hyperparameter selection uses development scores.

[Source attribution](SOURCES.md)
