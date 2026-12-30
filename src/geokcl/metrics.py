"""Sentence-local exact span evaluation for GeoKCL. No training dependencies.

All offsets are zero-based and end-exclusive character offsets in the original
text. Labels are directed, literal and unprefixed. Each sentence ID occurs once.
Within a sentence, equal (head, relation, tail) keys pool their qualifiers.
"""

from collections import Counter, defaultdict


def _span(value, size):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("expected span [start, end)")
    a, b = value
    if not (type(a) is int and type(b) is int and 0 <= a < b <= size):
        raise ValueError("invalid character offsets")
    return a, b


def _label(value):
    if not isinstance(value, str) or not value.strip() or value in {"None", "NIL"}:
        raise ValueError("missing or null relation label")
    if value.startswith(("[r]", "[k]")):
        raise ValueError("strip role prefixes during conversion")
    return value


def _group(facts, size, *, strict):
    grouped = defaultdict(set)
    invalid = set()
    dropped = 0
    if not isinstance(facts, list):
        if strict:
            raise ValueError("expected list of gold facts")
        return {}, set(), 1
    for f in facts:
        try:
            core = (_span(f["head"], size), _label(f["relation"]), _span(f["tail"], size))
        except (KeyError, TypeError, ValueError) as exc:
            if strict:
                raise ValueError("invalid gold core") from exc
            dropped += 1
            continue
        target = grouped[core]
        qs = f.get("qualifiers", [])
        if not isinstance(qs, list):
            if strict:
                raise ValueError("invalid gold qualifier list")
            invalid.add(core)
            dropped += 1
            continue
        for q in qs:
            try:
                target.add((_label(q["relation"]), _span(q["entity"], size)))
            except (KeyError, TypeError, ValueError) as exc:
                if strict:
                    raise ValueError("invalid gold qualifier") from exc
                invalid.add(core)
                dropped += 1
    return dict(grouped), invalid, dropped


ERRORS = (
    "missing_core",
    "extra_core",
    "incorrect_relation",
    "qualifiers_missing",
    "qualifiers_wrong_or_extra",
    "qualifiers_invalid",
    "omitted_qualifier_items",
    "extra_qualifier_items",
    "parse_error",
    "invalid_parts",
)


def sentence_counts(row):
    """Return per-sentence counts. Invalid gold or absent predictions fail closed.

    An explicit parse_error with an empty prediction is an unsuccessful attempt.
    Valid cores with malformed qualifiers still count for core-only evaluation.
    """
    if not isinstance(row["text"], str):
        raise ValueError("expected text string")
    size = len(row["text"])
    g, _, _ = _group(row["gold"], size, strict=True)
    p, invalid, dropped = _group(row["pred"], size, strict=False)
    common = g.keys() & p.keys()
    matched = sum(g[k] == p[k] and k not in invalid for k in common)
    wrong = sum(bool(p[k] - g[k]) for k in common - invalid)
    missing = sum(p[k] < g[k] for k in common - invalid)
    parse_error = int(bool(row.get("parse_error")) or bool(dropped))
    # A wrong relation is a subset of extra_core. Match the two endpoint spans.
    pairs = {(h, t) for h, _, t in g}
    return {
        "gold": len(g),
        "predicted": len(p),
        "core_tp": len(common),
        "complete_tp": matched,
        "missing_core": len(g) - len(common),
        "extra_core": len(p) - len(common),
        "incorrect_relation": sum((h, t) in pairs for h, _, t in p.keys() - g.keys()),
        "qualifiers_missing": missing,
        "qualifiers_wrong_or_extra": wrong,
        "qualifiers_invalid": len(common & invalid),
        "omitted_qualifier_items": sum(len(g[k] - p[k]) for k in common),
        "extra_qualifier_items": sum(len(p[k] - g[k]) for k in common),
        "parse_error": parse_error,
        "invalid_parts": dropped,
        "exact": int(not parse_error and len(g) == len(p) == matched),
    }


def scores(tp, predicted, gold):
    """Micro metrics, with undefined ratios displayed as 0 and raw counts retained."""
    return {
        "precision": tp / predicted if predicted else 0.0,
        "recall": tp / gold if gold else 0.0,
        "f1": 2 * tp / (predicted + gold) if predicted + gold else 0.0,
        "tp": tp,
        "fp": predicted - tp,
        "fn": gold - tp,
        "predicted": predicted,
        "gold": gold,
    }


def evaluate(rows):
    """Score all attempted sentences without pooling facts across sentence IDs."""
    sums = Counter()
    seen = set()
    for row in rows:
        uid = row["id"]
        if not isinstance(uid, str) or not uid.strip() or uid in seen:
            raise ValueError(f"expected unique nonempty string sentence id, got {uid!r}")
        seen.add(uid)
        sums.update(sentence_counts(row))
    if not seen:
        raise ValueError("cannot evaluate an empty dataset")
    core = scores(sums["core_tp"], sums["predicted"], sums["gold"])
    complete = scores(sums["complete_tp"], sums["predicted"], sums["gold"])
    return {
        "core": core,
        "complete": complete,
        "core_minus_complete_f1": core["f1"] - complete["f1"],
        "sentences": len(seen),
        "exact_match": sums["exact"] / len(seen),
        "exact_count": sums["exact"],
        "errors": {k: sums[k] for k in ERRORS},
    }
