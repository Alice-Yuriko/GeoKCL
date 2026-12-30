"""Console entry points. Configured input paths are relative to the project."""

from pathlib import Path
import argparse
import json
import os
from .data import dump, export, convert_grouped, read_geoshr, knowledge

ROOT = Path(__file__).resolve().parents[2]


def config(path, parents=()):
    path = Path(path).resolve()
    if path in parents:
        raise ValueError("cyclic configuration")
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    base = value.pop("base", None)
    return {**(config(path.parent / base, (*parents, path)) if base else {}), **value}


def convert(args):
    if not args.input or not args.out:
        raise ValueError("specify --input and --out for conversion")
    source = Path(args.input)
    if Path(args.out).exists():
        raise FileExistsError("choose a new output file")
    if args.format == "grouped":
        roles = (
            json.loads(Path(args.mapping).read_text(encoding="utf-8-sig")) if args.mapping else None
        )
        rows = list(convert_grouped(source, roles))
    elif args.format == "knowledge":
        rows = knowledge(source)
    else:
        rows = read_geoshr(source)
    export(args.out, rows)
    print(f"Converted {len(rows)} records")


def experiments(cfg):
    if cfg["action"] == "ablation":
        for name in cfg["variants"]:
            yield name, dict(cfg, variant=name)
    else:
        # One-factor-at-a-time. Do not cross products or tune on test predictions.
        for parameter, values in cfg["grid"].items():
            if parameter not in {"null_weight", "tau_scl", "tau_kcl"}:
                raise ValueError(parameter)
            for v in values:
                run = dict(cfg, **{parameter: v})
                if parameter == "tau_scl":
                    run["variant"] = "without_knowledge"
                yield f"{parameter}_{v}", run


def main(command=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if command is None:
        parser.add_argument(
            "action",
            choices=[
                "stage1",
                "stage2",
                "full",
                "evaluation",
                "inference",
                "smoke",
                "ablation",
                "hyperparameter",
                "inspect",
                "convert",
            ],
        )
    parser.add_argument("--config")
    parser.add_argument("--out")
    parser.add_argument("--checkpoint", help="stage-I best for stage2, or an evaluation checkpoint")
    parser.add_argument("--resume", help="last.pt within a single stage")
    parser.add_argument("--device")
    parser.add_argument("--input")
    parser.add_argument("--format", choices=["grouped", "knowledge", "geoshr"], default="geoshr")
    parser.add_argument("--mapping")
    parser.add_argument("--entity-mode", choices=["raw", "provided"])
    parser.add_argument("--execute", action="store_true", help="start planned training jobs")
    args = parser.parse_args()
    action = command or args.action
    for name in ("out", "config", "checkpoint", "input", "mapping", "resume"):
        if getattr(args, name):
            setattr(args, name, str(Path(getattr(args, name)).resolve()))
    os.chdir(ROOT)
    if action == "convert":
        convert(args)
        return
    default = {"smoke": "cpu_smoke", "inspect": "base"}.get(action, action)
    cfg = config(args.config or ROOT / "configs" / (default + ".json"))
    cfg["action"] = action
    for name in ("device", "entity_mode", "out"):
        if getattr(args, name):
            cfg[name] = getattr(args, name)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", str(cfg["threads"]))
    if args.resume and args.checkpoint:
        parser.error("choose either --checkpoint or --resume")
    if action == "stage2" and not (args.resume or args.checkpoint):
        parser.error("stage II requires --checkpoint or --resume")
    if args.resume and action not in ("stage1", "stage2"):
        parser.error("resume one training stage at a time")
    if action in ("ablation", "hyperparameter"):
        jobs = list(experiments(cfg))
        for name, run in jobs:
            run["out"] = str(Path(cfg["out"]) / name)
        dump(Path(cfg["out"]) / "plan.json", dict(jobs))
        if not args.execute:
            print(f"Planned {len(jobs)} jobs. No model has been run.")
            return
        from .training import full, checkpoint

        results = {}
        for name, run in jobs:
            best = full(run, test=action == "ablation")
            results[name] = dict(
                best_dev_complete_f1=checkpoint(best)["best"], checkpoint=str(best)
            )
            dump(Path(cfg["out"]) / "development.json", results)
        return
    from .training import fit, full, evaluate_checkpoint, dataset

    if action == "inspect":
        dataset(cfg, cfg["out"], True, training=False)
    elif action == "stage1":
        fit(cfg, 1, resume=args.resume)
    elif action == "stage2":
        fit(cfg, 2, initial=args.checkpoint, resume=args.resume)
    elif action in ("evaluation", "inference"):
        if not args.checkpoint or (action == "inference" and not args.input):
            parser.error("required --checkpoint and, for inference, --input")
        metrics = evaluate_checkpoint(
            cfg,
            args.checkpoint,
            args.input or cfg["test"],
            cfg["out"],
            "test" if action == "evaluation" else "input",
        )
        print(json.dumps(metrics, ensure_ascii=False))
    elif action == "smoke":
        if not cfg["tiny"] or cfg["device"] != "cpu" or not 0 < cfg["max_steps"] <= 5:
            raise ValueError("smoke requires tiny CPU configuration and limited steps")
        if not args.out:
            path = Path(cfg["out"])
            i = 1
            while Path(cfg["out"]).exists():
                cfg["out"] = str(path.with_name(path.name + "_" + str(i)))
                i += 1
        print("Smoke artifacts:", cfg["out"])
        best = full(cfg)
        evaluate_checkpoint(
            dict(cfg, entity_mode="raw"), best, ROOT / "examples/raw.jsonl", cfg["out"], "raw"
        )
    elif action == "full":
        full(cfg)


if __name__ == "__main__":
    main()
