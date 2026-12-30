import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geokcl.metrics import evaluate, sentence_counts

A = {"head": [0, 1], "tail": [1, 2], "relation": "相接"}
B = {"head": [1, 2], "tail": [0, 1], "relation": "相接"}
Q = {"relation": "包含", "entity": [2, 3]}
R = {"relation": "东", "entity": [3, 4]}


def f(*qs):
    return dict(A, qualifiers=list(qs))


def s(gold, pred, uid="a"):
    return {"id": uid, "text": "甲乙丙丁甲", "gold": gold, "pred": pred}


class MetricsTests(unittest.TestCase):
    def test_dedup_and_order(self):
        rows = [s([f(Q, R), A, B], [B, B, f(R), f(Q, Q)])]
        self.assertEqual(evaluate(rows)["complete"]["tp"], 2)
        self.assertEqual(evaluate(rows)["exact_match"], 1)

    def test_missing_qualifiers(self):
        row = s([f(Q, R)], [A])
        self.assertEqual(evaluate([row])["core_minus_complete_f1"], 1)
        self.assertEqual(sentence_counts(row)["qualifiers_missing"], 1)
        self.assertEqual(sentence_counts(row)["omitted_qualifier_items"], 2)

    def test_wrong_and_extra(self):
        for qs in [(R,), (Q, R)]:
            row = s([f(Q)], [f(*qs)])
            self.assertEqual(sentence_counts(row)["qualifiers_wrong_or_extra"], 1)
            self.assertEqual(sentence_counts(row)["qualifiers_missing"], 0)

    def test_direction_boundary_and_relation(self):
        changed = dict(A, relation="包含")
        for p in (B, changed, dict(A, head=[4, 5])):
            self.assertEqual(evaluate([s([A], [p])])["core"]["tp"], 0)
        self.assertEqual(sentence_counts(s([A], [changed]))["incorrect_relation"], 1)

    def test_micro_and_ids(self):
        result = evaluate([s([A, B], [A, B]), s([A], [], "b")])
        self.assertEqual(result["exact_match"], 0.5)
        self.assertEqual(result["core"]["f1"], 0.8)
        self.assertEqual(result["complete"]["gold"], 3)
        with self.assertRaises(ValueError):
            evaluate([s([], []), s([], [])])

    def test_corrupt_inputs(self):
        record = s([A], [f({"entity": [8, 9], "relation": "东"}), None])
        report = evaluate([record])
        self.assertEqual(report["errors"]["parse_error"], 1)
        self.assertEqual(report["errors"]["invalid_parts"], 2)
        self.assertEqual(report["core"]["tp"], 1)
        self.assertEqual(report["complete"]["tp"], 0)
        with self.assertRaises(ValueError):
            evaluate([s([{}], [])])
        with self.assertRaises(KeyError):
            evaluate([{"id": "a", "text": "a", "gold": []}])

    def test_empty_and_failure(self):
        self.assertEqual(evaluate([s([], [])])["exact_match"], 1)
        self.assertEqual(evaluate([dict(s([], []), parse_error="failed")])["exact_match"], 0)
        with self.assertRaises(ValueError):
            evaluate([])


if __name__ == "__main__":
    unittest.main()
