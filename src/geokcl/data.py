"""File readers and lineage checks, deliberately independent of PyTorch."""

from collections import Counter
from pathlib import Path
import hashlib
import json
import re

RULES = json.loads(Path(__file__).with_name("rules.json").read_text(encoding="utf8"))


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def export(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def objects(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig") as f:
        first = next((line for line in f if line.strip()), "")
        f.seek(0)
        if first.lstrip().startswith("["):
            yield from json.load(f)
        else:
            for line in f:
                if line.strip():
                    yield json.loads(line)


class Labels:
    """Two roles share a reversible label space, as in the six-view decoder."""

    def __init__(self, file):
        self.schema = json.loads(Path(file).read_text(encoding="utf-8-sig"))
        inv = {v: k for k, v in self.schema["id"].items()}

        def names(key):
            return [inv[j] for j in self.schema[key]]

        self.entities = ["NIL"] + names("entity")
        self.r, self.q = names("relation"), names("qualifier")
        if not all(s.startswith("[r]") for s in self.r) or not all(
            s.startswith("[k]") for s in self.q
        ):
            raise ValueError("role prefixes [r] and [k] required")
        self.base = self.r + self.q
        self.names = ["NIL"] + self.base + [v + "-1" for v in self.base]
        self.index = {s: i for i, s in enumerate(self.names)}
        if len(self.index) != len(self.names):
            raise ValueError("ambiguous label schema")

    def inverse(self, i):
        n = len(self.base)
        return 0 if not i else (i - 1 + n) % (2 * n) + 1


def span(s, n):
    a, b = s
    if type(a) is not int or type(b) is not int or not 0 <= a < b <= n:
        raise ValueError(f"invalid span {s}, text size {n}")
    return a, b


def validate(row, labels=None):
    text = row["text"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty sentence")
    seen = {}
    for a, b, name in row.get("entities", []):
        s = span((a, b), len(text))
        if s in seen and seen[s] != name:
            raise ValueError("conflicting entity types")
        if labels and name not in labels.entities:
            raise ValueError(name)
        seen[s] = name
    for h in row.get("gold", []):
        if labels and "[r]" + h["relation"] not in labels.r:
            raise ValueError(h)
        for s in [h["head"], h["tail"]] + [q["entity"] for q in h["qualifiers"]]:
            if span(s, len(text)) not in seen:
                raise ValueError(f"missing candidate {s} in {row['id']}")
        for q in h["qualifiers"]:
            if labels and "[k]" + q["relation"] not in labels.q:
                raise ValueError(q)
    return row


def read_geoshr(path, labels=None, limit=None):
    """GeoX JSON Lines (inclusive token ends) or canonical sentence JSONL.
    For multi-sentence documents offsets are document-global, as in ACE.
    """
    result, ids = [], set()
    for i, x in enumerate(objects(path), 1):
        if "user_content" in x:
            raise ValueError("unmapped grouped tasks require explicit role mapping")
        if "text" in x:
            x["id"] = str(x.get("id", f"{Path(path).stem}:{i}"))
            rows = [x]
        else:
            rows, start = [], 0
            if not len(x["sentences"]) == len(x["ner"]) == len(x["relations"]):
                raise ValueError("unaligned document fields")
            for j, tokens in enumerate(x["sentences"]):
                edges = [0]
                for token in tokens:
                    edges.append(edges[-1] + len(token))

                def convert(a, b):
                    if not start <= a <= b < start + len(tokens):
                        raise ValueError((i, j, a, b))
                    return [edges[a - start], edges[b - start + 1]]

                ent = [convert(a, b) + [label] for a, b, label in x["ner"][j]]
                facts = []
                for a, b, c, d, r, qs in x["relations"][j]:
                    if not r.startswith("[r]") or any(not q[2].startswith("[k]") for q in qs):
                        raise ValueError("unexpected relation role")
                    facts.append(
                        dict(
                            head=convert(a, b),
                            tail=convert(c, d),
                            relation=r[3:],
                            qualifiers=[
                                dict(entity=convert(u, v), relation=q[3:]) for u, v, q in qs
                            ],
                        )
                    )
                key = x.get("doc_key") or f"{Path(path).stem}:{i}"
                rows.append(
                    dict(
                        id=f"{key}:{j}",
                        text="".join(tokens),
                        token_length=len(tokens),
                        entities=ent,
                        gold=facts,
                    )
                )
                start += len(tokens)
        for row in rows:
            if row["id"] in ids:
                raise ValueError(f"duplicate sentence id {row['id']}")
            ids.add(row["id"])
            result.append(validate(row, labels))
            if limit and len(result) >= limit:
                return result
    return result


def convert_grouped(path, mapping=None):
    """Lossless default. A supplied role mapping lists core and qualifier indices."""
    for x in objects(path):
        if mapping is None:
            yield x
            continue
        parts = x["content"]
        used, facts, entities = set(), [], set()

        def get_span(item, k):
            a, b = item[k + "_位置"]
            if x["user_content"][a:b] != item[k]:
                raise ValueError(f"unaligned entity in {x['task_id']}")
            entities.add((a, b, "Entity"))
            return [a, b]

        for entry in mapping[x["task_id"]]:
            indices = [entry["core"], *entry["qualifiers"]]
            if not all(0 <= i < len(parts) for i in indices):
                raise ValueError(indices)
            used.update(indices)
            core = parts[indices[0]]
            head = get_span(core, "头实体")
            qs = []
            for j in indices[1:]:
                if get_span(parts[j], "头实体") != head:
                    raise ValueError("inconsistent head")
                qs.append(dict(entity=get_span(parts[j], "尾实体"), relation=parts[j]["空间关系"]))
            facts.append(
                dict(
                    head=head,
                    tail=get_span(core, "尾实体"),
                    relation=core["空间关系"],
                    qualifiers=qs,
                )
            )
        if used != set(range(len(parts))):
            raise ValueError("incomplete role assignment")
        yield validate(
            dict(id=x["task_id"], text=x["user_content"], entities=sorted(entities), gold=facts)
        )


def knowledge(path, limit=None):
    records = []
    for i, row in enumerate(objects(path), 1):
        if "rule" in row and "description" in row:
            s, p, m, k, desc = (
                row[field] for field in ("anchor", "pos", "neg", "rule", "description")
            )
            if k is not None and k not in RULES:
                raise ValueError(f"unknown rule {k}")
        elif "contrastive_samples" in row:
            c = row["contrastive_samples"]
            s, p, m, k = (
                row["input_text"],
                c["positive_sample"],
                c["negative_sample"],
                c["governing_knowledge"],
            )
            desc = RULES[k]
        else:
            s, p, m = (row[f] for f in ("原始文本", "正样本", "负样本"))
            num = str(row.get("地质知识编号", ""))
            if num and num not in {str(j) for j in range(1, 11)}:
                raise ValueError(f"unknown rule {num}")
            k = list(RULES)[int(num) - 1] if num else None
            desc = row["地质知识"]
        if not all(isinstance(t, str) and t.strip() for t in (s, p, m, desc)):
            raise ValueError(f"missing knowledge fields, item {i}")
        records.append(
            dict(
                id=str(row.get("task_id", row.get("id", i))),
                anchor=s,
                pos=p,
                neg=m,
                rule=k,
                description=desc,
            )
        )
        if limit and len(records) >= limit:
            break
    return records


def inspect_data(splits, samples, paths):
    stats = {"sha256": {k: sha(p) for k, p in paths.items() if p}, "sets": {}, "intersection": {}}
    for mode, norm in [("exact", str), ("compact", lambda s: re.sub(r"\s+", "", s))]:
        pools = {k: {norm(r["text"]) for r in rows} for k, rows in splits.items()}
        for name, rows in splits.items():
            stats["sets"][name] = dict(
                rows=len(rows),
                unique=len({x["text"] for x in rows}),
                duplicate_records=len(rows)
                - len(
                    {
                        json.dumps({k: v for k, v in x.items() if k != "id"}, sort_keys=True)
                        for x in rows
                    }
                ),
            )
        for key in ("anchor", "pos", "neg"):
            pools[key] = {norm(x[key]) for x in samples}
        stats["intersection"][mode] = {
            f"{a}/{b}": len(u & pools[b])
            for a, u in pools.items()
            for b in ("dev", "test")
            if b in pools and a != b and not (a == "test" and b == "dev")
        }
    stats["knowledge"] = dict(
        rows=len(samples),
        rules=dict(Counter(str(x["rule"]) for x in samples)),
        duplicate_groups=len(samples)
        - len({(x["anchor"], x["pos"], x["neg"], x["description"]) for x in samples}),
    )
    return stats
