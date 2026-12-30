"""Stable batch objectives. No special-case detached scalar losses."""

import torch
from torch.nn import functional as F


def supervised(z, labels, temperature, normalize="batch", include_null=False, group=None):
    """Eq. (2)-(5), one role at a time. Same slot never contrasts against itself."""
    if temperature <= 0 or normalize not in ("batch", "valid"):
        raise ValueError("temperature or normalization")
    keep = labels.ge(0 if include_null else 1)
    z, y = F.normalize(z[keep].float(), dim=-1), labels[keep]
    if len(z) < 2:
        return z.sum() * 0
    group = group[keep] if group is not None else torch.arange(len(y), device=z.device)
    # Chunks bound memory for the optional background-inclusive objective.
    total = z.sum() * 0
    count = z.new_zeros(())
    for start in range(0, len(z), 256):
        sl = slice(start, start + 256)
        logits = z[sl] @ z.T / temperature
        candidates = group[sl, None].ne(group[None, :])
        pos = y[sl, None].eq(y[None, :]) & candidates
        log_norm = torch.logsumexp(
            logits.masked_fill(~candidates, torch.finfo(logits.dtype).min), 1
        )
        n = pos.sum(1)
        term = log_norm - (logits * pos).sum(1) / n.clamp(min=1)
        total = total + term.masked_fill(n == 0, 0).sum()
        count = count + (n > 0).sum()
    return total / (len(z) if normalize == "batch" else count.clamp(min=1))


def geological(z, temperature):
    """Each row is [original, positive, rule, negative, unrelated rules ...]."""
    if temperature <= 0 or z.ndim != 3 or z.shape[1] < 4:
        raise ValueError("invalid KCL inputs")
    z = F.normalize(z.float(), dim=-1)
    logits = (z[:, 0:1] @ z[:, 1:].transpose(1, 2)).squeeze(1) / temperature
    return (torch.logsumexp(logits, 1) - torch.logsumexp(logits[:, :2], 1)).mean()


def weighted_ce(logits, target, null_weight):
    keep = target.ge(0)
    if not keep.any():
        return logits.sum() * 0
    weights = logits.new_ones(logits.size(-1))
    weights[0] = null_weight
    return F.cross_entropy(logits[keep], target[keep], weight=weights)
