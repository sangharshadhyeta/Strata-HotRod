"""The window chooser: from the router input x_t and the attention window w_t of one attention layer, scores over that layer's
experts for the window t+1..t+W (the set the model's own router will pick).

Built on tools/predictor/aar_router.py (AarRouter: g = (1 - alpha) W_r h + alpha phi(w) A, alpha = sigmoid(G [h || phi(w)])).
Changes to the module, each one stated:
  * W_r (the model's own router of the layer) is FROZEN (train_router=False) and is the start point. The learned part is A, G and
    an output bias. This keeps the trainable size under 5M (a trainable W_r copy alone is 524k per layer, 5.2M for ten layers).
  * G is FACTORED: Linear(d + M', r, bias=False) then Linear(r, E) with bias, r = `rank` (32). The full G of AarRouter is
    256 x 2109 = 540k per layer (5.4M for ten layers). The factored gate keeps the same input and per-expert alpha.
  * INIT (the choice, and why it can learn): the second gate layer starts at zero weight and bias 0, so alpha = 0.5 for every
    expert at the start, not 0 (AarRouter's exact init gives zero gradient to A and G; see aar_router.py docstring). A starts at
    zero. At the start the chooser ranks the experts exactly as the model's router does (the logits are 0.5 W_r x, the same
    order), so it begins at the baseline (b) of the task, and every parameter gets a nonzero gradient: A through alpha * dL/dg,
    the gate's second layer through the difference (g_attn - g_std), the first gate layer once the second is nonzero.
  * an output bias b (E per layer, zero init) is added to the logits, so the BCE targets can be matched in scale.
  * The layer id is implicit: one cell per attention layer (the layer id selects the cell); the cell list is in `layers` order.
  * x-only model (the baseline (c) of the task): use_attn=False feeds w = 0, so phi(w) = 0 and the gate sees only h.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "predictor"))
from aar_router import AarRouter, phi_dim  # noqa: E402

M_WINDOW = 40
N_EXPERTS = 256
RANK = 32


class FactoredGate(nn.Module):
    """Per-expert gate logits from [h || phi(w)] through a rank-r bottleneck (see the module docstring)."""

    def __init__(self, din, n_experts, rank):
        super().__init__()
        self.down = nn.Linear(din, rank, bias=False)
        self.up = nn.Linear(rank, n_experts, bias=True)
        nn.init.normal_(self.down.weight, std=1.0 / np.sqrt(din))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)          # alpha = sigmoid(0) = 0.5 at the start

    def forward(self, z):
        return self.up(self.down(z))


class WindowCell(AarRouter):
    """One attention layer: the AarRouter form with a frozen W_r, a factored gate and an output bias."""

    def __init__(self, W_r, M=M_WINDOW, use_dft=True, rank=RANK):
        super().__init__(W_r, M=M, use_dft=use_dft, gate_bias=0.0, train_router=False)
        self.G = FactoredGate(self.d + self.Mp, self.E, rank)     # replaces AarRouter's full G (same input, same alpha form)
        self.b = nn.Parameter(torch.zeros(self.E))

    def forward(self, h, w):
        g, alpha = super().forward(h, w)
        return g + self.b, alpha


class WindowChooser(nn.Module):
    """One WindowCell per attention layer.  forward(layer_index, h [B, H], w [B, M]) -> (logits [B, E], alpha [B, E])."""

    def __init__(self, W, use_attn=True, rank=RANK, use_dft=True, M=M_WINDOW):
        super().__init__()
        W = np.asarray(W, dtype=np.float32)
        if W.ndim != 3 or W.shape[1] != N_EXPERTS:
            raise ValueError("W must be [L, %d, H]" % N_EXPERTS)
        self.use_attn, self.M, self.n_layers, self.H = use_attn, M, W.shape[0], W.shape[2]
        self.cells = nn.ModuleList([WindowCell(torch.from_numpy(W[i]), M=M, use_dft=use_dft, rank=rank) for i in range(W.shape[0])])

    def forward(self, layer_index, h, w):
        if not self.use_attn:
            w = torch.zeros_like(w)
        return self.cells[layer_index](h, w)

    def param_counts(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        return {"trainable": int(trainable), "frozen_router_copies": int(frozen), "phi_dim": phi_dim(self.M, True)}


def window_targets(ids, last, W):
    """Targets of the window chooser for rows laid out in blocks (one block = one request and layer, rows in position order).

    ids  [n, k]: the model's own top-k picks of each row (its expert ids).
    last [n]:    the row index of the last row of the row's block.
    A row t is valid when its whole window fits: t + W <= last[t].  Its target is the union of the picks of rows t+1..t+W.
    Returns (valid bool [n], Y uint8 [n, 256] multi-hot)."""
    ids = np.asarray(ids).astype(np.int64)
    n = len(ids)
    idx = np.arange(n)
    valid = idx + W <= np.asarray(last)
    Y = np.zeros((n, N_EXPERTS), np.uint8)
    rows = idx[valid]
    for j in range(1, W + 1):
        Y[rows[:, None], ids[rows + j]] = 1
    return valid, Y


def append_experts(model, n_new):
    """Appends n_new output experts (the donor's experts, indexed after the host's 256) to every cell, without touching the host
    columns.  Every expert's score depends only on its own row of each output matrix: W_r[e] (frozen), A[:, e], up.weight[e],
    up.bias[e] and b[e]; the shared inputs (h, phi(w)) and the shared bottleneck `down` do not mix experts.  So the new rows
    are zero (score 0, alpha 0.5 like the host start) and the host's scores are bit-identical before and after (test_router_train).
    The caller later sets the new W_r rows (the donor's mapped router rows) and trains them; nothing else changes."""
    for cell in model.cells:
        E_old = cell.E
        E_new = E_old + n_new
        Wr = cell.W_r.data
        extra_W = torch.zeros(n_new, Wr.shape[1])
        cell.W_r = nn.Parameter(torch.cat([Wr, extra_W], 0), requires_grad=False)
        A = cell.A.data
        cell.A = nn.Parameter(torch.cat([A, torch.zeros(A.shape[0], n_new)], 1))
        up = cell.G.up
        new_up = nn.Linear(up.in_features, E_new, bias=True)
        with torch.no_grad():
            new_up.weight.zero_(); new_up.bias.zero_()
            new_up.weight[:E_old] = up.weight
            new_up.bias[:E_old] = up.bias
        cell.G.up = new_up
        cell.b = nn.Parameter(torch.cat([cell.b.data, torch.zeros(n_new)]))
        cell.E = E_new
    model.n_host = N_EXPERTS
    return model


def adapter_arrays(model):
    """The trainable adapter as plain float32 numpy arrays, one set per cell (layer index i)."""
    out = {}
    for i, cell in enumerate(model.cells):
        out["cell%02d_A" % i] = cell.A.detach().cpu().numpy().astype(np.float32)          # [M', E]
        out["cell%02d_down" % i] = cell.G.down.weight.detach().cpu().numpy().astype(np.float32)   # [rank, d + M']
        out["cell%02d_up_w" % i] = cell.G.up.weight.detach().cpu().numpy().astype(np.float32)     # [E, rank]
        out["cell%02d_up_b" % i] = cell.G.up.bias.detach().cpu().numpy().astype(np.float32)       # [E]
        out["cell%02d_b" % i] = cell.b.detach().cpu().numpy().astype(np.float32)                   # [E]
    return out


def save_adapter(prefix, model, layers, meta):
    """Writes <prefix>.npz (float32 arrays, see adapter_arrays) and <prefix>.json (shapes, layer ids, M, rank, init and data
    description).  The model's own router W_r is NOT in the file: the engine keeps its own, and the adapter is added to it."""
    arrays = adapter_arrays(model)
    np.savez(prefix + ".npz", **arrays)
    desc = {"format": "adapter-window-chooser-v1", "layers": list(layers), "n_layers": len(layers),
            "M": model.M, "M_prime": model.cells[0].Mp, "use_dft": True, "rank": model.cells[0].G.down.out_features,
            "H": model.H, "n_host_experts": N_EXPERTS, "n_experts_total": model.cells[0].E,
            "donor_columns": model.cells[0].E - N_EXPERTS, "use_attn": model.use_attn,
            "frozen_router_copy_not_saved": True,
            "arrays": {k: list(v.shape) for k, v in arrays.items()},
            "combine": "g = (1 - alpha) * (W_r h) + alpha * (phi(w) A) + b, alpha = sigmoid(up(down([h || phi(w)])) + up_b)"}
    desc.update(meta)
    with open(prefix + ".json", "w") as f:
        json.dump(desc, f, indent=1, sort_keys=True)
    return desc


def load_adapter(prefix, W):
    """Rebuilds the window chooser from an adapter file and the model's own router matrices W [L, E_host, H]."""
    with open(prefix + ".json") as f:
        desc = json.load(f)
    model = WindowChooser(W, use_attn=desc["use_attn"], rank=desc["rank"])
    z = np.load(prefix + ".npz")
    for i, cell in enumerate(model.cells):
        cell.A.data.copy_(torch.from_numpy(z["cell%02d_A" % i]))
        cell.G.down.weight.data.copy_(torch.from_numpy(z["cell%02d_down" % i]))
        cell.G.up.weight.data.copy_(torch.from_numpy(z["cell%02d_up_w" % i]))
        cell.G.up.bias.data.copy_(torch.from_numpy(z["cell%02d_up_b" % i]))
        cell.b.data.copy_(torch.from_numpy(z["cell%02d_b" % i]))
    return model, desc
