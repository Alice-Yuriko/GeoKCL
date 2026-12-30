"""Shared BERT encoder, interaction layers, and hyper-relation classifiers."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig, BertModel, BertTokenizer
from .losses import supervised, geological, weighted_ce


def load_encoder(cfg, initialize=True):
    if cfg["tiny"]:
        tok = BertTokenizer(vocab_file=cfg["vocab"], do_lower_case=True)
        spec = BertConfig(
            vocab_size=len(tok),
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_hidden_layers=1,
            max_position_embeddings=512,
            pad_token_id=tok.pad_token_id,
        )
    else:
        path = cfg["encoder"]
        tok = BertTokenizer(vocab_file=str(path) + "/vocab.txt", do_lower_case=True)
        spec = BertConfig.from_pretrained(path, local_files_only=True)
    spec.hidden_dropout_prob = spec.attention_probs_dropout_prob = cfg["dropout"]
    spec._attn_implementation = "eager"  # 3-D asymmetric levitated attention
    if cfg["tiny"] or not initialize:
        bert = BertModel(spec, add_pooling_layer=False)
    else:
        bert, report = BertModel.from_pretrained(
            path,
            config=spec,
            add_pooling_layer=False,
            local_files_only=True,
            output_loading_info=True,
            weights_only=True,
            attn_implementation="eager",
        )
        if report["missing_keys"] or report["mismatched_keys"]:
            raise ValueError(f"uninitialized encoder parameters: {report}")
    if cfg["max_length"] > spec.max_position_embeddings:
        raise ValueError("markers exceed encoder position capacity")
    if len(tok) > spec.vocab_size:
        # Preserve all existing rows and explicitly accommodate additional tokens.
        bert.resize_token_embeddings(len(tok), mean_resizing=False)
    return tok, bert


class PositionAware(nn.Module):
    def __init__(self, d, n, legacy):
        super().__init__()
        self.qkv = nn.Conv1d(d, d * 3, 1)
        self.legacy = legacy
        self.bias = nn.Parameter(torch.zeros(n, n) if legacy else torch.zeros(2 * n - 1))

    def forward(self, x, active):
        n = x.size(1)
        q, k, v = self.qkv(x.transpose(1, 2)).transpose(1, 2).chunk(3, -1)
        i = torch.arange(n, device=x.device)
        bias = (
            self.bias[:n, :n]
            if self.legacy
            else self.bias[i[:, None] - i[None, :] + self.bias.numel() // 2]
        )
        # Query-specific key attention, normalized along the key positions.
        logits = k[:, None] + bias[None, :, :, None]
        weights = logits.masked_fill(~active[:, None, :, None], -1e4).softmax(2)
        value = (weights * v[:, None]).sum(2)
        return torch.sigmoid(q) * value if self.legacy else F.relu(q * value)


class Interaction(nn.Module):
    def __init__(self, d, h, dropout, legacy):
        super().__init__()
        self.attention = nn.MultiheadAttention(d, h, dropout=dropout, batch_first=True)
        # Expose the very same V projection to the global and local paths.
        self.conv = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(d, d, k, padding=k // 2, groups=d) if k > 1 else nn.Identity(),
                nn.Conv1d(d, d, 1),
                nn.Identity() if legacy else nn.ReLU(),
            )
            for k in (1, 3, 5)
        )
        self.dynamic = nn.Parameter(torch.zeros(3))

    def forward(self, x, active):
        att = self.attention
        global_out = att(x, x, x, key_padding_mask=~active, need_weights=False)[0]
        v = F.linear(x, att.in_proj_weight[-x.size(-1) :], att.in_proj_bias[-x.size(-1) :])
        v = v.masked_fill(~active[:, :, None], 0).transpose(1, 2)
        local = sum(w * m(v) for w, m in zip(self.dynamic.softmax(0), self.conv))
        return global_out + local.transpose(1, 2)


class TripleHead(nn.Module):
    def __init__(self, d, classes):
        super().__init__()
        self.parts = nn.ModuleList(nn.Linear(d, classes) for _ in range(3))

    def forward(self, h, t, q):
        a, b, c = self.parts
        return a(h)[:, None, None] + b(t) + c(q)


def projection(d, out):
    return nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, out))


class GeoKCL(nn.Module):
    def __init__(self, bert, labels, cfg):
        super().__init__()
        self.bert, self.cfg = bert, cfg
        d = bert.config.hidden_size
        self.dropout = nn.Dropout(cfg["dropout"])
        if cfg["features"] not in ("paper", "geox"):
            raise ValueError("features must be paper or geox")
        self.legacy = cfg["features"] == "geox"
        self.position = PositionAware(2 * d, cfg["max_entities"] + 1, self.legacy)
        self.qia = Interaction(2 * d, cfg["heads"], cfg["dropout"], self.legacy)
        self.fusion = nn.Linear(4 * d, 2 * d)
        self.entity = nn.Linear(2 * d, len(labels.entities))
        self.core = TripleHead(2 * d, len(labels.names))
        self.qualifier = TripleHead(2 * d, len(labels.names))
        self.scl = projection(d, cfg["projection"])
        self.kcl = projection(d, cfg["projection"])

    def fuse(self, x, active):
        return self.fusion(torch.cat([self.position(x, active), self.qia(x, active)], -1))

    def features(self, bounds, active):
        # Both modes use paired floating boundaries at the original positions.
        B, N, D = bounds.shape
        if self.legacy:
            base = self.fuse(bounds, active)
            return base, base[:, :, None, :], F.pad(base, (0, 0, 0, 1))[:, None, :, :]
        # Fbase=[h_tail; h_qual]. The extra slot is a zero qualifier.
        ent = bounds.reshape(B, N, 2, D // 2).mean(2)
        qent = F.pad(ent, (0, 0, 0, 1))
        am = F.pad(active, (0, 1), value=False)
        am[:, -1] = self.cfg["pair_slot"]
        x = torch.cat(
            [ent[:, :, None].expand(-1, -1, N + 1, -1), qent[:, None].expand(-1, N, -1, -1)], -1
        )
        # Keep the null column immediately after real entities for each item,
        # so convolution results do not depend on other items' padding.
        idx = torch.arange(N + 1, device=x.device)[None].expand(B, -1).clone()
        count = active.sum(-1)
        idx[torch.arange(B), count] = N
        idx[:, -1] = count
        ix = idx[:, None, :, None].expand(B, N, N + 1, D)
        x = x.gather(2, ix).reshape(B * N, N + 1, D)
        mask = am.gather(1, idx)[:, None, :].expand(-1, N, -1).reshape(-1, N + 1)
        grid = (
            self.fuse(x.masked_fill(~mask[:, :, None], 0), mask)
            .reshape(B, N, N + 1, D)
            .gather(2, ix)
        )
        # Stack row-level fused tail descriptors and pair-specific interactions.
        pooled = (grid * am[:, None, :, None]).sum(2) / am.sum(1)[:, None, None]
        return pooled, pooled[:, :, None, :], grid

    def forward(self, batch, contrast=False, loss=True):
        b = batch
        B, N = b["ner"].shape
        h = self.bert(
            input_ids=b["ids"], attention_mask=b["mask"].long(), position_ids=b["positions"]
        ).last_hidden_state
        ids = torch.arange(B, device=h.device)
        head = h[ids[:, None], b["subj"]].flatten(1)
        bounds = torch.cat([h[:, -2 * N : -N], h[:, -N:]], -1)
        feat, t, q = self.features(self.dropout(bounds), b["ner"].ge(0))
        head = self.dropout(head)
        ner = self.entity(feat)
        r, k = self.core(head, t, q), self.qualifier(head, t, q)
        out = dict(ner=ner, r=r, k=k)
        if not loss:
            return out
        # Preserve every distinct co-labelled slot rather than overwriting it.
        slots = torch.cat([b["valid"].nonzero(), b["extra"][:, :3]])
        i, j, l = slots.unbind(1)
        y = torch.cat([b["targets"][b["valid"]], b["extra"][:, 3:]])
        cfg = self.cfg
        out["ner_loss"] = weighted_ce(ner, b["ner"], cfg["null_weight"])
        out["re_loss"] = weighted_ce(r[i, j, l], y[:, 0], cfg["null_weight"])
        out["q_loss"] = weighted_ce(k[i, j, l], y[:, 1], cfg["null_weight"])
        out["hre"] = out["ner_loss"] + out["re_loss"] + out["q_loss"]
        if contrast:
            # Mean pool the head-marked text and the selected floating pairs only.
            length = h.size(1) - 2 * N
            txtmask = b["mask"][:, 0, :length]
            sums = (h[:, :length] * txtmask.unsqueeze(-1)).sum(1)
            pairs = F.pad(bounds.view(B, N, 2, -1).sum(2), (0, 0, 0, 1))
            denom = txtmask.sum(1)[i] + 2 + 2 * l.ne(N)
            pooled = (sums[i] + pairs[i, j] + pairs[i, l]) / denom[:, None]
            z = self.scl(pooled)
            group = (i * N + j) * (N + 1) + l
            for col, name in enumerate(("triplet_scl", "qualifier_scl")):
                out[name] = supervised(
                    z, y[:, col], cfg["tau_scl"], cfg["normalize"], cfg["contrast_null"], group
                )
            out["scl"] = out["triplet_scl"] + out["qualifier_scl"]
        return out

    def knowledge_loss(self, encoded, count):
        h = self.bert(**encoded).last_hidden_state
        m = encoded["attention_mask"].unsqueeze(-1)
        z = self.kcl((h * m).sum(1) / m.sum(1).clamp(min=1))
        return geological(z.reshape(count, -1, z.size(-1)), self.cfg["tau_kcl"])
