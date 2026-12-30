"""Synthetic checks, including a real six-view round trip and checkpoint resume."""

from pathlib import Path
import copy
import random
import tempfile
import sys
import os
import math
import unittest
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
import torch
from geokcl.cli import config, experiments
from geokcl.batch import HeadDataset, targets, Collator, knowledge_batch
from geokcl.data import (
    Labels,
    RULES,
    read_geoshr,
    knowledge,
    dump,
    convert_grouped,
    validate,
    inspect_data,
)
from geokcl.inference import decode, predict
from geokcl.losses import supervised, geological
from geokcl.metrics import evaluate
from geokcl.training import (
    plan,
    model_for,
    prepare_model,
    seed,
    update,
    fit,
    checkpoint,
    transfer,
    KnowledgeCycle,
    dataset,
    evaluate_checkpoint,
)


def setUpModule():
    old = Path.cwd()
    unittest.addModuleCleanup(os.chdir, old)
    os.chdir(ROOT)


def setting():
    return config(ROOT / "configs/cpu_smoke.json")


class LossTests(unittest.TestCase):
    def test_supervised_known_value_self_and_null(self):
        # Three identical vectors, two positives and a singleton.
        z = torch.ones(4, 8, requires_grad=True)
        y = torch.tensor([1, 1, 2, 0])
        a = supervised(z, y, 0.1)
        self.assertAlmostEqual(a.item(), 2 * math.log(2) / 3, places=5)
        self.assertAlmostEqual(supervised(z, y, 0.1, "valid").item(), math.log(2), places=5)
        self.assertAlmostEqual(
            supervised(z, y, 0.1, include_null=True).item(), math.log(3) / 2, places=5
        )
        self.assertAlmostEqual(
            supervised(z, torch.ones(4, dtype=torch.long), 0.1).item(), math.log(3), places=5
        )
        self.assertEqual(supervised(z, y, 0.1, group=torch.tensor([1, 1, 2, 3])).item(), 0)

    def test_no_positive_empty_ignored(self):
        for labels in ([-1, 0], [1, 2], [1], []):
            x = torch.randn(len(labels), 7, requires_grad=True)
            loss = supervised(x, torch.tensor(labels, dtype=torch.long), 0.01)
            self.assertEqual(loss.item(), 0)
            loss.backward()
            self.assertIsNotNone(x.grad)

    def test_knowledge_closed_form_and_gradients(self):
        z = torch.ones(2, 7, 5)
        self.assertAlmostEqual(float(geological(z, 0.1)), math.log(3), places=5)
        x = torch.randn(3, 6, 10, requires_grad=True)
        loss = geological(x, 0.1)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for role in range(6):
            self.assertGreater(x.grad[:, role].abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(geological(x, 0.001)))
        with self.assertRaises(ValueError):
            geological(x, 0)


class DataAndDecode(unittest.TestCase):
    def setUp(self):
        self.cfg = setting()
        self.lab = Labels(self.cfg["labels"])
        self.rows = read_geoshr(self.cfg["train"], self.lab)

    def test_six_views_pair_slot_multiple_and_ties(self):
        spans = [(i, i + 1) for i in range(5)]

        def fact(a, t, r, qs):
            return dict(
                head=list(spans[a]),
                tail=list(spans[t]),
                relation=r,
                qualifiers=[dict(entity=list(spans[j]), relation=k) for j, k in qs],
            )

        facts = [
            fact(2, 0, "上部", [(1, "相接"), (3, "西")]),
            fact(4, 1, "东", []),
            fact(0, 4, "下部", [(4, "相交")]),
        ]
        row = dict(id="test", text="甲乙丙丁戊", gold=facts)
        targets_by_slot = targets(row, {s: i for i, s in enumerate(spans)}, self.lab)
        self.assertEqual(len(targets_by_slot), 15)
        # Synthetic scores are constructed only for the decoder unit test.
        r = torch.zeros(5, 5, 6, len(self.lab.names))
        k = torch.zeros_like(r)
        r[:, :, :, 0] = k[:, :, :, 0] = 10
        for slot, values in targets_by_slot.items():
            a, b = next(iter(values))
            r[slot + (a,)] = 100
            k[slot + (b,)] = 100
        e = torch.zeros(5, 5, 2)
        e[:, :, 1] = 1
        for method in ("mean_logprob", "mean_probability"):
            _, pred, _ = decode(spans, e, r, k, self.lab, dict(self.cfg, decode=method))
            self.assertEqual(evaluate([dict(row, pred=pred)])["exact_match"], 1, pred)
        self.assertEqual(decode(spans, e * 0, r, k, self.lab, self.cfg)[1], [])
        null = torch.zeros_like(r)
        self.assertEqual(decode(spans, e, null, null, self.lab, self.cfg)[1], [])

    def test_grouped_requires_mapping_and_boundaries(self):
        data = [
            dict(
                task_id="z",
                user_content="甲乙丙",
                content=[
                    {
                        "头实体": "甲",
                        "尾实体": t,
                        "头实体_位置": [0, 1],
                        "尾实体_位置": [i, i + 1],
                        "空间关系": "相接",
                    }
                    for i, t in enumerate("乙丙", 1)
                ],
            )
        ]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tasks.json"
            dump(p, data)
            self.assertEqual(list(convert_grouped(p)), data)
            self.assertRaises(ValueError, read_geoshr, p)
            v = list(convert_grouped(p, {"z": [{"core": 1, "qualifiers": [0]}]}))[0]
            self.assertEqual(validate(v, self.lab)["gold"][0]["tail"], [2, 3])
            self.assertRaises(ValueError, validate, dict(v, entities=[[0, 5, "Entity"]]), self.lab)

    def test_data_gate_and_split_audit(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, "overlap"):
                dataset(dict(self.cfg, test=self.cfg["train"]), d, True)
            self.assertTrue((Path(d) / "manifest.json").exists())
        report = inspect_data({"train": self.rows, "dev": self.rows[:1]}, [], {})
        self.assertEqual(report["intersection"]["compact"]["train/dev"], 1)

    def test_collation_markers_padding_and_conflicts(self):
        model, col = model_for(self.cfg, self.lab)
        ds = HeadDataset(self.rows, self.cfg)
        a = col([ds[0]])
        n = a["ner"].size(1)
        length = a["ids"].size(1) - 2 * n
        self.assertFalse(a["mask"][0, :length, length:].any())
        self.assertTrue(a["mask"][0, length, :length].all())
        self.assertTrue(a["mask"][0, length, length + n])
        self.assertFalse(a["mask"][0, length, length + 1])
        row = copy.deepcopy(self.rows[0])
        row["gold"].append(dict(row["gold"][0], relation="东"))
        other = HeadDataset([row], dict(self.cfg, negative_spans=2), train=True)
        b = col([ds[0], other[0]])
        self.assertGreater(b["extra"].shape[0], 0)
        model.eval()
        with torch.no_grad():
            expected = model(a, loss=False)["ner"][0]
            actual = model(b, loss=False)["ner"][0, :n]
            self.assertTrue(torch.allclose(expected, actual, atol=1e-5))
        col.cfg = dict(self.cfg, max_length=5)
        self.assertRaises(ValueError, col, [ds[0]])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.cfg = setting()
        seed(self.cfg)
        self.labels = Labels(self.cfg["labels"])
        self.rows = read_geoshr(self.cfg["train"])
        self.ds = HeadDataset(self.rows, self.cfg, True)

    def test_effective_gradients_and_ablation(self):
        cfg = self.cfg
        model, col = model_for(cfg, self.labels)
        inputs = col([self.ds[i] for i in range(15)])
        samples = [
            dict(knowledge(cfg["knowledge"])[0], rule=k, description=d, id=str(i))
            for i, (k, d) in enumerate(RULES.items())
        ]
        for name, stage, kinds in [
            ("full", 1, 0),
            ("without_relation", 1, 0),
            ("without_knowledge", 1, 0),
            ("full", 2, 10),
            ("without_relation", 2, 10),
            ("without_laws", 2, 4),
            ("without_spatial", 2, 6),
        ]:
            v = dict(cfg, variant=name)
            mode = plan(v, stage)
            prepare_model(model, mode)
            cycle = (
                KnowledgeCycle(samples, mode["rules"], cfg, col.tokenizer) if stage == 2 else None
            )
            self.assertEqual(len(mode["rules"]), kinds)
            if cycle:
                self.assertEqual(len(cycle.pool), kinds)
            expected_scl = stage == 1 and name != "without_relation"
            opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
            before = model.qia.dynamic.detach().clone()
            rec = update(model, inputs, opt, cfg, mode, cycle, 0, True)
            self.assertTrue(torch.isfinite(torch.tensor(rec["objective"])))
            self.assertTrue(rec["hre"] > 0)
            self.assertEqual("scl" in rec, expected_scl)
            self.assertEqual("kcl" in rec, stage == 2)
            self.assertFalse(torch.equal(before, model.qia.dynamic.detach()))
            if expected_scl:
                self.assertGreater(rec["qualifier_scl"], 0)
                self.assertGreater(rec["triplet_scl"], 0)
            if cycle:
                self.assertGreater(rec["kcl"], 0)
                for choices in rec["other_rules"]:
                    self.assertTrue(set(choices) <= set(mode["rules"]))
            for key, grad in rec["gradients"].items():
                if (
                    key.startswith("scl.")
                    and not expected_scl
                    or key.startswith("kcl.")
                    and not cycle
                ):
                    self.assertIsNone(grad)
                else:
                    self.assertTrue(math.isfinite(grad), key)
            for prefix in (
                "bert.",
                "entity.",
                "core.",
                "qualifier.",
                "position.",
                "qia.",
                "fusion.",
            ):
                self.assertGreater(
                    sum(g for k, g in rec["gradients"].items() if k.startswith(prefix)), 0
                )
        with self.assertRaises(ValueError):
            plan(dict(cfg, variant="without_knowledge"), 2)

    def test_interval_and_alternative_layout(self):
        c = dict(self.cfg, features="geox", interval=3, negative_rules=None)
        model, col = model_for(c, self.labels)
        b = col([self.ds[i] for i in range(3)])
        mode = plan(c, 2)
        prepare_model(model, mode)
        opt = torch.optim.AdamW(model.parameters(), lr=c["lr"])
        cycle = KnowledgeCycle(knowledge(c["knowledge"]), RULES, c, col.tokenizer)
        self.assertNotIn("kcl", update(model, b, opt, c, mode, cycle, 1))
        rec = update(model, b, opt, c, mode, cycle, 3)
        self.assertEqual(len(rec["other_rules"][0]), 9)
        self.assertNotIn("scl", rec)

    def test_kcl_microbatch_gradient_and_shared_encoder(self):
        c = dict(self.cfg, knowledge_batch=5, negative_rules=3)
        model, col = model_for(c, self.labels)
        model.eval()
        mode = plan(c, 2)
        prepare_model(model, mode)
        batch = col([self.ds[i] for i in range(4)])
        values = []
        for chunk in (2, 5):
            cfg = dict(c, knowledge_microbatch=chunk)
            cycle = KnowledgeCycle(knowledge(c["knowledge"]), RULES, cfg, col.tokenizer)
            opt = torch.optim.SGD(model.parameters(), lr=0)
            rec = update(model, batch, opt, cfg, mode, cycle, 0)
            values.append((rec["kcl"], model.kcl[0].weight.grad.detach().clone()))
        self.assertAlmostEqual(values[0][0], values[1][0], places=5)
        self.assertTrue(torch.allclose(values[0][1], values[1][1], atol=1e-5))
        model.zero_grad(set_to_none=True)
        enc, ids, _ = cycle.take()
        model.knowledge_loss(enc, len(ids)).backward()
        self.assertGreater(model.bert.embeddings.word_embeddings.weight.grad.norm().item(), 0)
        self.assertIsNone(model.entity.weight.grad)

    def test_scl_backpropagates_both_roles(self):
        model, col = model_for(self.cfg, self.labels)
        items = [self.ds[i] for i in range(15)]
        output = model(col(items), contrast=True)
        for name in ("triplet_scl", "qualifier_scl"):
            grads = torch.autograd.grad(
                output[name],
                [model.bert.embeddings.word_embeddings.weight, model.scl[0].weight],
                retain_graph=True,
            )
            self.assertTrue(all(torch.isfinite(g).all() and g.norm() > 0 for g in grads))

    def test_checkpoint_handoff_failure_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = dict(self.cfg, out=folder, max_steps=None, stage1_batch=30, stage2_batch=30)
            initial = fit(cfg, 1)
            a = checkpoint(initial)
            best = fit(cfg, 2, initial)
            p = best.parent
            report = json.loads((p / "initialization.json").read_text(encoding="utf8"))
            self.assertTrue(report["verified"])
            self.assertIn("fusion.weight", report["inherited_shapes"])
            self.assertIn("kcl.0.weight", report["initialized"])
            test = evaluate_checkpoint(cfg.copy(), best, cfg["test"], folder)
            self.assertEqual(test["sentences"], 2)
            model, _ = model_for(cfg, self.labels)
            a["model"]["entity.bias"] = torch.zeros(12)
            with self.assertRaisesRegex(ValueError, "incompatible state"):
                transfer(model, a, self.labels, cfg, p / "bad.json")
            c = dict(cfg, epochs2=2)
            fit(c, 2, resume=p / "last.pt")
            resumed = checkpoint(p / "last.pt")
            self.assertEqual(resumed["step"], 2)
            self.assertEqual(resumed["cycle"]["index"], 4)
            other = fit(dict(c, out=str(p / "continuous")), 2, initial)
            uninterrupted = checkpoint(other.parent / "last.pt")
            for k, v in resumed["model"].items():
                self.assertTrue(torch.equal(v, uninterrupted["model"][k]), k)

    def test_partial_epoch_resume_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = dict(self.cfg, out=folder, max_steps=1, stage1_batch=2)
            first = fit(cfg, 1)
            with self.assertRaisesRegex(ValueError, "partial epoch"):
                fit(dict(cfg, max_steps=None, epochs1=2), 1, resume=first.parent / "last.pt")

    def test_raw_inference_and_planning(self):
        model, col = model_for(self.cfg, self.labels)
        rows = read_geoshr(ROOT / "examples/raw.jsonl")
        result = list(predict(model, rows, col, dict(self.cfg, entity_mode="raw")))[0]
        self.assertNotIn("gold", result)
        self.assertIn("predicted_entities", result)
        self.assertGreater(len(result["candidate_spans"]), 0)
        self.assertEqual(len(list(experiments(config(ROOT / "configs/hyperparameter.json")))), 17)
        self.assertEqual(len(list(experiments(config(ROOT / "configs/ablation.json")))), 5)


if __name__ == "__main__":
    unittest.main()
