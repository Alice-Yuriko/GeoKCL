"""Fixed head markers and levitated boundary pairs for candidate entities."""

from collections import defaultdict
import random
import torch
from torch.utils.data import Dataset

# (order, swap the role classifiers, invert core direction, invert qualifier)
VIEWS = [
    ((0, 1, 2), False, False, False),
    ((1, 0, 2), False, True, False),
    ((0, 2, 1), True, False, False),
    ((1, 2, 0), True, True, False),
    ((2, 0, 1), True, False, True),
    ((2, 1, 0), False, False, True),
]


def targets(row, positions, labels, pair_slot=True):
    """Sparse multi-target table. The last column represents no qualifier."""
    out = defaultdict(set)
    n = len(positions)
    for fact in row.get("gold", []):
        h, t = (positions[tuple(fact[k])] for k in ("head", "tail"))
        r = labels.index["[r]" + fact["relation"]]
        if pair_slot and not fact["qualifiers"]:
            out[h, t, n].add((r, 0))
            if h != t:
                out[t, h, n].add((labels.inverse(r), 0))
        for qual in fact["qualifiers"]:
            q = positions[tuple(qual["entity"])]
            k = labels.index["[k]" + qual["relation"]]
            seq = (h, t, q)
            # Encode tied positions in the
            # original orientation only so they are not counted six times.
            for order, swap, ir, ik in VIEWS if len(set(seq)) == 3 else VIEWS[:1]:
                a = labels.inverse(r) if ir else r
                b = labels.inverse(k) if ik else k
                out[tuple(seq[i] for i in order)].add((b, a) if swap else (a, b))
    return out


def candidates(row, cfg, train=False):
    ent = {(a, b): t for a, b, t in row.get("entities", [])}
    if train:
        rng = random.Random(str(cfg["seed"]) + "/" + row["id"])
        size = len(row["text"])
        count = min(cfg["negative_spans"], cfg["max_entities"] - len(ent))
        left = max(0, count)
        for _ in range(20 * left):
            if not left:
                break
            a = rng.randrange(size)
            b = min(size, a + rng.randint(1, cfg["span_width"]))
            if (a, b) not in ent:
                ent[a, b] = "NIL"
                left -= 1
    if len(ent) > cfg["max_entities"]:
        raise ValueError(f"{row['id']}: too many candidates, increase max_entities")
    return sorted(ent), ent


class HeadDataset(Dataset):
    def __init__(self, rows, cfg, train=False):
        self.rows = rows
        self.samples = []
        self.bank = []
        for i, row in enumerate(rows):
            spans, types = candidates(row, cfg, train)
            self.bank.append((spans, types))
            self.samples.extend((i, h) for h in range(len(spans)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, j):
        i, h = self.samples[j]
        return self.rows[i], *self.bank[i], h


class Collator:
    def __init__(self, tokenizer, labels, cfg):
        self.tokenizer, self.labels, self.cfg = tokenizer, labels, cfg
        vocab = tokenizer.get_vocab()
        if not all(f"[unused{i}]" in vocab for i in range(1, 5)):
            raise ValueError("BERT vocabulary must include [unused1] through [unused4]")
        self.mark = [vocab[f"[unused{i}]"] for i in range(1, 5)]

    def __call__(self, items):
        tok, labels = self.tokenizer, self.labels
        B = len(items)
        N = max(len(sp) for _, sp, _, _ in items)
        L = max(len(row["text"]) for row, *_ in items) + 4
        if L > self.cfg["max_length"]:
            raise ValueError(
                f"length {L} including markers exceeds limit. No silent span truncation"
            )
        T = L + 2 * N
        tokens = torch.full((B, T), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros(B, T, T, dtype=torch.bool)
        positions = torch.zeros_like(tokens)
        subj = torch.zeros(B, 2, dtype=torch.long)
        ner = torch.full((B, N), -1, dtype=torch.long)
        valid = torch.zeros(B, N, N + 1, dtype=torch.bool)
        primary = torch.full((B, N, N + 1, 2), -1, dtype=torch.long)
        extra = []
        # Padded attention rows attend only to CLS, avoiding all-masked rows.
        mask[:, :, 0] = True
        for b, (row, spans, types, h) in enumerate(items):
            s = row["text"]
            n = len(spans)
            left, right = spans[h]
            # One vocabulary lookup per character, preserving every raw offset.
            ids = tok.convert_tokens_to_ids([ch.lower() for ch in s])
            ids = (
                [tok.cls_token_id]
                + ids[:left]
                + [self.mark[0]]
                + ids[left:right]
                + [self.mark[1]]
                + ids[right:]
                + [tok.sep_token_id]
            )
            length = len(ids)
            tokens[b, :length] = torch.tensor(ids)
            positions[b, :length] = torch.arange(length)
            mask[b, :length, :length] = True
            subj[b] = torch.tensor([left + 1, right + 2])

            def pos(x):
                return 1 + x + int(x >= left) + int(x >= right)

            for j, (a, e) in enumerate(spans):
                i1, i2 = L + j, L + N + j
                tokens[b, i1], tokens[b, i2] = self.mark[2:]
                positions[b, i1], positions[b, i2] = pos(a), pos(e - 1)
                for v in (i1, i2):
                    mask[b, v, :length] = True
                    mask[b, v, i1] = mask[b, v, i2] = True
                ner[b, j] = labels.entities.index(types[a, e])
            mapping = {v: j for j, v in enumerate(spans)}
            y = targets(row, mapping, labels, self.cfg["pair_slot"])
            for t in range(n):
                for q in range(n + 1):
                    if q == n and not self.cfg["pair_slot"]:
                        continue
                    values = sorted(y.get((h, t, q), ()))
                    if not self.cfg.get("allow_ties", True) and (h == t or h == q or t == q):
                        continue
                    col = N if q == n else q
                    valid[b, t, col] = True
                    primary[b, t, col] = torch.tensor(values[0] if values else (0, 0))
                    extra.extend((b, t, col, r, k) for r, k in values[1:])
        return dict(
            ids=tokens,
            mask=mask,
            positions=positions,
            subj=subj,
            ner=ner,
            valid=valid,
            targets=primary,
            extra=torch.tensor(extra, dtype=torch.long).reshape(-1, 5),
        )


def knowledge_batch(rows, tok, rules, cfg, rng):
    """Encode exactly the active rule pool. Never use a removed rule as a negative."""
    texts, choices = [], []
    for r in rows:
        if r["rule"] not in rules:
            raise ValueError("unclassified or excluded knowledge in KCL")
        other = [k for k in rules if k != r["rule"]]
        if cfg["negative_rules"] is not None:
            other = rng.sample(other, min(len(other), cfg["negative_rules"]))
        choices.append(other)
        texts.extend(
            [r["anchor"], r["pos"], r["description"], r["neg"], *[rules[k] for k in other]]
        )
    encoded = tok(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=cfg["max_length"]
    )
    return {k: encoded[k] for k in ("input_ids", "attention_mask")}, choices
