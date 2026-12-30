"""Decode ordered positions back to directed, sentence-local hyper-relations."""

from collections import defaultdict
from itertools import product
import torch
from .batch import VIEWS


def move(tensors, device):
    return {k: t.to(device) for k, t in tensors.items()}


def decode(spans, ner, r, k, labels, cfg):
    """Logits are indexed [fixed head, tail, qualifier, label]."""
    n = len(spans)
    if cfg["decode"] not in ("mean_logprob", "mean_probability"):
        raise ValueError("unknown aggregation")
    prob = torch.log_softmax if cfg["decode"] == "mean_logprob" else torch.softmax
    r, k = prob(r.float(), -1), prob(k.float(), -1)
    inv = [labels.inverse(i) for i in range(len(labels.names))]
    entity_prob = ner.float().softmax(-1).mean(0)
    types = entity_prob.argmax(-1).tolist()
    ents = [[*spans[i], labels.entities[y]] for i, y in enumerate(types) if y]
    valid = [i for i, y in enumerate(types) if y]
    facts = defaultdict(set)
    details = []

    def add(h, t, a, q=None, b=None):
        key = (spans[h], labels.names[a][3:], spans[t])
        group = facts[key]
        if q is not None:
            group.add((labels.names[b][3:], spans[q]))

    # The extra column only represents a core without any qualifier.
    if cfg["pair_slot"]:
        for h, t in product(valid, repeat=2):
            if h == t and not cfg.get("allow_ties", True):
                continue
            scores = r[h, t, n]
            if h != t:
                scores = (scores + r[t, h, n, inv]) / 2
            a = int(scores.argmax())
            if labels.names[a] in labels.r:
                add(h, t, a)
                details.append([h, t, None, a, 0, float(scores[a]), None])

    # Each ordered basis receives every view, mapped back through the exact
    # inverse of batch.targets. Role and direction must match the basis.
    if valid:
        basis = torch.tensor(list(product(valid, repeat=3)), dtype=torch.long)
        h, t, q = basis.T
        ties = (h == t) | (h == q) | (t == q)
        sr, sk = r[h, t, q].clone(), k[h, t, q].clone()
        for order, swap, ir, ik in VIEWS[1:]:
            u, v, w = basis[~ties][:, list(order)].T
            a, b = (k, r) if swap else (r, k)
            x, y = a[u, v, w], b[u, v, w]
            sr[~ties] += x[:, inv] if ir else x
            sk[~ties] += y[:, inv] if ik else y
        sr[~ties] /= 6
        sk[~ties] /= 6
        for j, (a, b) in enumerate(zip(sr.argmax(1).tolist(), sk.argmax(1).tolist())):
            if ties[j] and not cfg.get("allow_ties", True):
                continue
            if labels.names[a] not in labels.r:
                continue
            u, v, w = basis[j].tolist()
            if labels.names[b] in labels.q:
                add(u, v, a, w, b)
            elif not b and cfg["pair_slot"] and not ties[j]:
                add(u, v, a)
            else:
                continue
            details.append([u, v, w, a, b, float(sr[j, a]), float(sk[j, b])])
    facts_list = [
        dict(
            head=list(h),
            relation=rname,
            tail=list(t),
            qualifiers=[dict(entity=list(q), relation=qname) for qname, q in sorted(vals)],
        )
        for (h, rname, t), vals in sorted(facts.items())
    ]
    return ents, facts_list, details


def propose(row, model, collator, cfg):
    """Unannotated text only. Deterministic bounded spans, no external NER."""
    n = len(row["text"])
    spans = [(i, j) for i in range(n) for j in range(i + 1, min(n, i + cfg["span_width"]) + 1)]
    size = cfg["max_entities"]
    scores = []
    for start in range(0, len(spans), size):
        chunk = spans[start : start + size]
        types = dict.fromkeys(chunk, "NIL")
        # One head per block for the inexpensive initial candidate screen.
        b = collator([(row, chunk, types, 0)])
        out = model(move(b, cfg["device"]), loss=False)
        conf = 1 - out["ner"][0].softmax(-1)[:, 0]
        scores.extend(zip(conf.cpu().tolist(), chunk))
    return sorted(s for _, s in sorted(scores, reverse=True)[:size])


@torch.no_grad()
def predict(model, rows, collator, cfg):
    model.eval()
    labels = collator.labels
    for record in rows:
        # Never forward gold labels, even when spans are supplied for evaluation.
        row = {k: record[k] for k in ("id", "text")}
        mode = cfg["entity_mode"]
        if mode == "raw":
            spans = propose(row, model, collator, cfg)
        elif mode == "provided":
            if "entities" not in record:
                raise ValueError("provided mode needs candidate boundaries, use raw mode for text")
            spans = sorted({(a, b) for a, b, *_ in record["entities"]})
        else:
            raise ValueError(mode)
        if len(spans) > cfg["max_entities"]:
            raise ValueError("too many spans")
        types = dict.fromkeys(spans, "NIL")
        if spans:
            items = [(row, spans, types, h) for h in range(len(spans))]
            pieces = []
            for i in range(0, len(items), cfg.get("eval_batch", 8)):
                batch = move(collator(items[i : i + cfg.get("eval_batch", 8)]), cfg["device"])
                pred = model(batch, loss=False)
                pieces.append({k: v.cpu() for k, v in pred.items()})
            logits = {k: torch.cat([p[k] for p in pieces]) for k in ("ner", "r", "k")}
            ents, facts, details = decode(spans, labels=labels, cfg=cfg, **logits)
        else:
            ents, facts, details = [], [], []
        row.update(
            pred=facts,
            predicted_entities=ents,
            entity_mode=mode,
            core_triples=[{k: h[k] for k in ("head", "relation", "tail")} for h in facts],
            token_length=record.get("token_length", len(row["text"])),
        )
        if "gold" in record:
            row.update(gold=record["gold"], gold_entities=record.get("entities", []))
        if cfg["save_intermediate"]:
            row.update(candidate_spans=spans, components=details)
        yield row
