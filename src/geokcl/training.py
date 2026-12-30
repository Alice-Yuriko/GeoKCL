"""Two-stage optimization, auditable hand-off, and epoch-boundary resume."""

from pathlib import Path
import json
import random
import os
import torch
from torch.utils.data import DataLoader
from .batch import HeadDataset, Collator, knowledge_batch
from .data import RULES, dump, export, inspect_data, knowledge, read_geoshr, Labels, sha
from .inference import move, predict
from .metrics import evaluate
from .model import GeoKCL, load_encoder


VARIANTS = ("full", "without_relation", "without_knowledge", "without_laws", "without_spatial")


def plan(cfg, stage):
    name = cfg["variant"]
    if name not in VARIANTS or stage not in (1, 2):
        raise ValueError("invalid variant or stage")
    if stage == 2 and name == "without_knowledge":
        raise ValueError("without_knowledge ends at the stage-I checkpoint")
    active = {
        k: v
        for k, v in RULES.items()
        if not (name == "without_laws" and k.startswith("地质定律"))
        and not (name == "without_spatial" and k.startswith("空间关系规律"))
    }
    return dict(
        stage=stage,
        hre=True,
        scl=stage == 1 and name != "without_relation",
        kcl=stage == 2,
        rules=active if stage == 2 else {},
    )


def seed(cfg):
    torch.set_num_threads(cfg["threads"])
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if str(cfg["device"]).startswith("cuda"):
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        torch.cuda.manual_seed_all(cfg["seed"])


def model_for(cfg, labels, initialize=True):
    tok, bert = load_encoder(cfg, initialize)
    return GeoKCL(bert, labels, cfg).to(cfg["device"]), Collator(tok, labels, cfg)


def checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def vocabulary_id(cfg):
    return sha(cfg["vocab"] if cfg["tiny"] else Path(cfg["encoder"]) / "vocab.txt")


def transfer(model, ck, labels, cfg, report_path):
    """Load all shared extraction parameters unless encoder-only is requested."""
    mode = cfg["init"]
    if mode not in ("shared", "encoder"):
        raise ValueError("init must be shared or encoder")
    if ck["stage"] != 1 or ck["schema"] != labels.schema or ck["vocab"] != vocabulary_id(cfg):
        raise ValueError("incompatible stage, labels or vocabulary")
    if plan(ck["config"], 1)["scl"] != plan(cfg, 1)["scl"]:
        raise ValueError("stage-I relation supervision does not match the ablation")
    if mode == "shared" and any(
        ck["config"][k] != cfg[k] for k in ("pair_slot", "features", "max_entities", "heads")
    ):
        raise ValueError("incompatible feature layout")
    if ck.get("data") and any(ck["data"].get(k) != sha(cfg[k]) for k in ("train", "dev", "test")):
        raise ValueError("data changed between stages")
    state = model.state_dict()
    old = ck["model"]

    def shared(k):
        return k.startswith("bert.") if mode == "encoder" else not k.startswith(("kcl.", "scl."))

    inherited = [k for k in state if shared(k)]
    mismatches = [k for k in inherited if k not in old or state[k].shape != old[k].shape]
    unknown = [k for k in old if k not in state and shared(k)]
    report = dict(
        mode=mode,
        source_step=ck["step"],
        inherited_shapes={k: list(state[k].shape) for k in inherited},
        initialized=[k for k in state if not shared(k)],
        excluded=[k for k in old if not shared(k)],
        mismatches=mismatches,
        unexpected=unknown,
        verified=False,
    )
    dump(report_path, report)
    if mismatches or unknown:
        raise ValueError("incompatible state; see initialization report")
    state.update({k: old[k] for k in inherited})
    model.load_state_dict(state, strict=True)
    report["verified"] = all(
        torch.equal(model.state_dict()[k].cpu(), old[k].cpu()) for k in inherited
    )
    dump(report_path, report)
    if not report["verified"]:
        raise RuntimeError("weight transfer verification failed")
    return report


class KnowledgeCycle:
    def __init__(self, samples, active, cfg, tok):
        if any(s["rule"] is None for s in samples):
            raise ValueError("free-form rules cannot supply an unambiguous ten-rule negative pool")
        self.pool = [s for s in samples if s["rule"] in active]
        if not self.pool:
            raise ValueError("empty active knowledge set")
        self.cfg, self.active, self.tok = cfg, active, tok
        self.rng = random.Random(cfg["seed"] + 113)
        self.order = []
        self.index = 0

    def state(self):
        return dict(order=self.order, index=self.index, rng=self.rng.getstate())

    def restore(self, snapshot):
        self.order, self.index = snapshot["order"], snapshot["index"]
        self.rng.setstate(snapshot["rng"])

    def take(self):
        if self.index >= len(self.order):
            self.order = list(range(len(self.pool)))
            self.rng.shuffle(self.order)
            self.index = 0
        indices = self.order[self.index : self.index + self.cfg["knowledge_batch"]]
        self.index += len(indices)
        rows = [self.pool[i] for i in indices]
        encoded, choices = knowledge_batch(rows, self.tok, self.active, self.cfg, self.rng)
        return move(encoded, self.cfg["device"]), [r["id"] for r in rows], choices


def prepare_model(model, mode):
    for name, p in model.named_parameters():
        enabled = not (
            name.startswith("scl.")
            and not mode["scl"]
            or name.startswith("kcl.")
            and not mode["kcl"]
        )
        p.requires_grad_(enabled)
        p.grad = None


def update(model, batch, optim, cfg, mode, cycle, step, audit=False):
    """One HRE update. Every interval-th step adds KCL to that same update."""
    optim.zero_grad(set_to_none=True)
    out = model(batch, contrast=mode["scl"])
    total = out["hre"] + out.get("scl", 0)
    if not torch.isfinite(total):
        raise FloatingPointError("invalid extraction loss")
    total.backward()
    record = {k: float(x.detach()) for k, x in out.items() if x.ndim == 0}
    del out
    if mode["kcl"] and step % cfg["interval"] == 0:
        enc, ids, others = cycle.take()
        # KCL denominators are per group, so chunks can be accumulated without
        # deleting negatives or changing the weight of the last, shorter chunk.
        chunk = cfg.get("knowledge_microbatch") or len(ids)
        width = enc["input_ids"].shape[0] // len(ids)
        value = 0.0
        for i in range(0, len(ids), chunk):
            n = min(chunk, len(ids) - i)
            subset = {k: v[i * width : (i + n) * width] for k, v in enc.items()}
            kl = model.knowledge_loss(subset, n) * (n / len(ids))
            if not torch.isfinite(kl):
                raise FloatingPointError("invalid knowledge loss")
            kl.backward()
            value += float(kl.detach())
        record.update(kcl=value, knowledge_ids=ids, other_rules=others)
    record["objective"] = float(total.detach()) + record.get("kcl", 0)
    if audit:
        record["gradients"] = {
            n: float(p.grad.norm()) if p.grad is not None else None
            for n, p in model.named_parameters()
        }
    record["norm"] = float(
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"], error_if_nonfinite=True)
    )
    optim.step()
    return record


def dataset(cfg, out, use_knowledge, training=True):
    labels = Labels(cfg["labels"])
    paths = {k: cfg[k] for k in ("train", "dev", "test", "labels")}
    splits = {k: read_geoshr(paths[k], labels) for k in ("train", "dev", "test")}
    samples = []
    if use_knowledge:
        paths["knowledge"] = cfg["knowledge"]
        samples = knowledge(cfg["knowledge"])
    report = inspect_data(splits, samples, paths)
    dump(Path(out) / "manifest.json", report)
    if training:
        if not all(splits.values()) or any("gold" not in r for ss in splits.values() for r in ss):
            raise ValueError("training requires labeled non-empty splits")
        if any(report["intersection"]["compact"].values()):
            print(
                "WARNING: split/knowledge overlaps. Inspect manifest.json before using these data."
            )
            if not cfg["allow_overlap"]:
                raise ValueError(
                    "evaluation overlap detected; supply clean inputs or explicitly acknowledge"
                )
        if not cfg["tiny"] and not cfg["confirmed"]:
            raise ValueError("confirm the data version and encoder in a separate run configuration")
    return labels, splits, samples, report["sha256"]


def write_checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def score_export(model, rows, collate, cfg, directory, split):
    path = Path(directory)
    result = list(predict(model, rows, collate, cfg))
    export(path / (split + ".predictions.jsonl"), result)
    if result and all("gold" in r for r in result):
        metrics = evaluate(result)
        dump(path / (split + ".metrics.json"), metrics)
        return metrics
    return {}


def fit(cfg, stage, initial=None, resume=None):
    seed(cfg)
    path = Path(cfg["out"]) / f"stage{stage}"
    path.mkdir(parents=True, exist_ok=True)
    mode = plan(cfg, stage)
    if any(
        cfg[k] <= 0
        for k in (
            "interval",
            "stage1_batch",
            "stage2_batch",
            "knowledge_batch",
            "null_weight",
            "tau_scl",
            "tau_kcl",
        )
    ):
        raise ValueError("non-positive training setting")
    if (cfg.get("knowledge_microbatch") is not None and cfg["knowledge_microbatch"] < 1) or (
        cfg["negative_rules"] is not None and cfg["negative_rules"] < 1
    ):
        raise ValueError("invalid KCL microbatch or negative count")
    if (path / "last.pt").exists() and not resume:
        raise FileExistsError("use an empty output folder or resume the run explicitly")
    labels, splits, samples, hashes = dataset(cfg, path, stage == 2)
    if stage == 2 and not (initial or resume):
        raise ValueError("stage II requires a stage-I checkpoint")
    model, collate = model_for(cfg, labels, initialize=stage == 1 and not resume)
    if stage == 2 and not resume:
        transfer(model, checkpoint(initial), labels, cfg, path / "initialization.json")
    prepare_model(model, mode)
    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )
    cycle = KnowledgeCycle(samples, mode["rules"], cfg, collate.tokenizer) if stage == 2 else None
    first, step, best = 0, 0, -1.0
    if resume:
        ck = checkpoint(resume)
        if ck.get("epoch_complete") is False:
            raise ValueError("cannot resume a partial epoch as a completed epoch")
        if (
            ck["stage"] != stage
            or ck["schema"] != labels.schema
            or ck["data"] != hashes
            or ck["vocab"] != vocabulary_id(cfg)
        ):
            raise ValueError("resume requires identical stage, labels, data and vocabulary")
        for k, v in ck["config"].items():
            if (
                k not in ("epochs1", "epochs2", "device", "max_steps", "threads", "out", "action")
                and cfg.get(k) != v
            ):
                raise ValueError("resume configuration changed: " + k)
        if (
            Path(resume).resolve() != (path / "last.pt").resolve()
            or not (path / "best.pt").is_file()
        ):
            raise ValueError("resume the last checkpoint in its original directory")
        model.load_state_dict(ck["model"], strict=True)
        optim.load_state_dict(ck["optimizer"])
        first, step, best = ck["epoch"], ck["step"], ck["best"]
        torch.set_rng_state(ck["torch_rng"])
        if ck["cuda_rng"] and str(cfg["device"]).startswith("cuda"):
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        if cycle:
            cycle.restore(ck["cycle"])
        del ck
    if not resume and (path / "updates.jsonl").exists():
        raise FileExistsError("choose an empty output folder for a new run")
    dump(
        path / ("config.json" if not resume else f"resume_{step}.json"),
        dict(
            settings=cfg,
            mode=mode,
            init=str(initial),
            resume=str(resume),
            parent_hash=sha(initial or resume) if initial or resume else None,
            torch=str(torch.__version__),
            vocabulary=vocabulary_id(cfg),
            active_groups=len(cycle.pool) if cycle else 0,
        ),
    )
    train = HeadDataset(splits["train"], cfg, train=True)
    if not len(train):
        raise ValueError("no entity candidates")
    for epoch in range(first, cfg[f"epochs{stage}"]):
        if cfg["max_steps"] and step >= cfg["max_steps"]:
            break
        gen = torch.Generator().manual_seed(cfg["seed"] + epoch)
        loader = DataLoader(
            train,
            batch_size=cfg[f"stage{stage}_batch"],
            collate_fn=collate,
            shuffle=True,
            num_workers=0,
            generator=gen,
        )
        model.train()
        with (path / "updates.jsonl").open("a", encoding="utf8") as log:
            for batch_number, batch in enumerate(loader, 1):
                rec = update(
                    model,
                    move(batch, cfg["device"]),
                    optim,
                    cfg,
                    mode,
                    cycle,
                    step,
                    audit=cfg["tiny"] and step == 0,
                )
                step += 1
                log.write(
                    json.dumps(
                        dict(epoch=epoch + 1, step=step, **rec), ensure_ascii=False, allow_nan=False
                    )
                    + "\n"
                )
                if cfg["max_steps"] and step >= cfg["max_steps"]:
                    break
        metrics = score_export(model, splits["dev"], collate, cfg, path, f"dev_{epoch+1}")
        f1 = metrics["complete"]["f1"]
        state = dict(
            model=model.state_dict(),
            stage=stage,
            epoch=epoch + 1,
            step=step,
            schema=labels.schema,
            config=cfg,
            vocab=vocabulary_id(cfg),
            data=hashes,
            best=max(best, f1),
        )
        if f1 > best:
            write_checkpoint(path / "best.pt", state)
            best = f1
        write_checkpoint(
            path / "last.pt",
            dict(
                **state,
                optimizer=optim.state_dict(),
                epoch_complete=batch_number == len(loader),
                torch_rng=torch.get_rng_state(),
                cuda_rng=(
                    torch.cuda.get_rng_state_all() if str(cfg["device"]).startswith("cuda") else []
                ),
                cycle=cycle.state() if cycle else None,
            ),
        )
        print(f"stage={stage} epoch={epoch+1} step={step} dev_complete_f1={f1:.6f}")
    if not (path / "best.pt").exists():
        raise ValueError("no completed training updates")
    return path / "best.pt"


def evaluate_checkpoint(cfg, file, input_path, output, split="test"):
    ck = checkpoint(file)
    old = ck["config"]
    for k in (
        "max_entities",
        "max_length",
        "features",
        "pair_slot",
        "projection",
        "heads",
        "tiny",
        "dropout",
    ):
        cfg[k] = old[k]
    cfg["allow_ties"] = old.get("allow_ties", True)
    seed(cfg)
    labels = Labels(cfg["labels"])
    if ck["schema"] != labels.schema or vocabulary_id(cfg) != ck["vocab"]:
        raise ValueError("label/vocabulary mismatch")
    if split == "test" and sha(input_path) != ck["data"]["test"]:
        raise ValueError("test file version differs from checkpoint manifest")
    rows = read_geoshr(input_path, labels)
    if split == "test" and (not rows or any("gold" not in x for x in rows)):
        raise ValueError("test needs gold")
    model, collate = model_for(cfg, labels, initialize=False)
    model.load_state_dict(ck["model"], strict=True)
    dump(
        Path(output) / (split + ".run.json"),
        dict(
            checkpoint_sha256=sha(file),
            input_sha256=sha(input_path),
            entity_mode=cfg["entity_mode"],
            stage=ck["stage"],
            variant=old["variant"],
            decode=cfg["decode"],
        ),
    )
    del ck
    return score_export(model, rows, collate, cfg, output, split)


def full(cfg, test=True):
    first = fit(cfg, 1)
    best = first if cfg["variant"] == "without_knowledge" else fit(cfg, 2, initial=first)
    if test:
        evaluate_checkpoint(cfg.copy(), best, cfg["test"], cfg["out"])
    return best
