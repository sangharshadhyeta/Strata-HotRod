"""Attention-aware router (the AAR form of arXiv 2609.20974, "Coupling Routing and Attention in MoEs") as a torch module.

The router of one MoE layer gets, beside its hidden state h, the current token's attention over its last M positions, averaged
over the query heads: w in R^M (zero-padded on the left).  With phi(w) = w (or [w || log(1 + |DFT(w)|)], the first floor(M/2)+1 bins,
M' = M + floor(M/2) + 1):

    g_std  = W_r h                         the original router (its copy here, trainable)
    g_attn = A^T phi(w)                    A in R^{M' x E}
    alpha  = sigmoid(G [h || phi(w)])      G in R^{E x (d + M')}, per expert
    g      = (1 - alpha) * g_std + alpha * g_attn

alpha = 0 gives the standard router.  The module is applied at attention layers only (the caller chooses which).

Initialisation and what it means (measured in test_aar_router.py):
  * EXACT: alpha == 0 in float32 (gate bias below about -104, fp32 sigmoid underflows to 0).  Then g == W_r h bit for bit, whatever
    A is (0 * finite = 0).  But every gradient to A and G is proportional to alpha, so both get exactly zero gradient and the
    module cannot learn from this start.  A zero A alone does NOT give equality: with alpha = 0.5 the logits are 0.5 * W_r h.
  * DEFAULT (gate_bias = -14): alpha about 8e-7, A = 0.  The logits differ from W_r h by the factor (1 - alpha) only, so the
    difference is near-zero but not zero, and A, G still get small nonzero gradients (Adam normalises their size).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

GATE_BIAS_EXACT = -120.0     # fp32 sigmoid(z) == 0.0 for z below about -104
GATE_BIAS_DEFAULT = -14.0    # alpha about 8.3e-7: trainable start, logits within a factor (1 - alpha) of W_r h


def phi_dim(M, use_dft):
    """Length of phi(w): M, or M + floor(M/2) + 1 with the DFT magnitudes (rfft of a real length-M window has floor(M/2)+1 bins)."""
    return M + (M // 2 + 1) if use_dft else M


def phi(w, use_dft):
    """w [..., M] -> phi(w) [..., M'].  DFT part: log(1 + |rfft(w)|) over the floor(M/2)+1 non-negative-frequency bins."""
    if not use_dft:
        return w
    mag = torch.fft.rfft(w, dim=-1).abs()
    return torch.cat([w, torch.log1p(mag)], dim=-1)


def count_params(E, d, M, use_dft, n_layers=1):
    """Parameters the module adds per attention layer (A, G weight, G bias), and the W_r copy, for n_layers layers."""
    Mp = phi_dim(M, use_dft)
    per_layer_new = Mp * E + E * (d + Mp) + E
    per_layer_router = E * d
    return {
        "M_prime": Mp,
        "new_per_layer": per_layer_new,
        "router_copy_per_layer": per_layer_router,
        "total_new": n_layers * per_layer_new,
        "total_with_router_copy": n_layers * (per_layer_new + per_layer_router),
    }


class AarRouter(nn.Module):
    """AAR router for one layer.

    W_r:       the original router weight, [E, d]; copied (not aliased), trainable unless train_router=False.
    M:         attention window length (positions, the current one included).
    use_dft:   phi(w) = [w || log(1+|DFT(w)|)] when True, w alone when False.
    gate_bias: the gate's bias; see the module docstring for GATE_BIAS_EXACT and GATE_BIAS_DEFAULT.
    """

    def __init__(self, W_r, M=20, use_dft=True, n_experts=None, gate_bias=GATE_BIAS_DEFAULT, train_router=True):
        super().__init__()
        W = torch.as_tensor(W_r, dtype=torch.float32).detach().clone()
        if W.dim() != 2:
            raise ValueError("W_r must be [E, d]")
        E, d = W.shape
        if n_experts is not None and n_experts != E:
            raise ValueError("W_r has %d experts, n_experts=%d" % (E, n_experts))
        if M < 1:
            raise ValueError("M must be >= 1")
        self.E, self.d, self.M, self.use_dft = E, d, M, use_dft
        self.Mp = phi_dim(M, use_dft)
        self.W_r = nn.Parameter(W, requires_grad=train_router)
        self.A = nn.Parameter(torch.zeros(self.Mp, E))
        self.G = nn.Linear(d + self.Mp, E, bias=True)
        nn.init.zeros_(self.G.weight)
        nn.init.constant_(self.G.bias, float(gate_bias))

    def forward(self, h, w):
        """h [..., d] (the router input), w [..., M] (the window, already zero-padded).  Returns (logits g [..., E], alpha [..., E])."""
        if h.shape[-1] != self.d or w.shape[-1] != self.M:
            raise ValueError("expected h [..., %d] and w [..., %d]" % (self.d, self.M))
        p = phi(w, self.use_dft)
        g_std = F.linear(h, self.W_r)
        g_attn = p @ self.A
        alpha = torch.sigmoid(self.G(torch.cat([h, p], dim=-1)))
        g = (1.0 - alpha) * g_std + alpha * g_attn
        return g, alpha


def left_pad(w_partial, M):
    """A window of fewer than M probabilities (the first tokens of a sequence) -> [M], zero-padded on the left."""
    w_partial = torch.as_tensor(w_partial, dtype=torch.float32)
    k = w_partial.shape[-1]
    if k > M:
        raise ValueError("window longer than M")
    pad = torch.zeros(w_partial.shape[:-1] + (M - k,), dtype=torch.float32)
    return torch.cat([pad, w_partial], dim=-1)


def read_attnw_records(path, hidden=None):
    """The ATTNW windows of an RTR2 router trace written by STRATA_ROUTER_TRACE_ATTNW (format: tools/predictor/trace_reader.py).

    Yields one dict per prefill record that has an attnw record: request, layer, pos [n] int32, tok [n] int32, w [n, M] float32.
    Uses trace_reader.iter_records with want_x=True, which also loads each prefill record's router input (the memmap is paged on
    demand; the copy is per record).  The attnw key is absent with want_x=False, so this reader cannot skip the input.
    `hidden` is the model's width (n_embd); None takes the reader's default (Qwen3.8's, trace_reader.H)."""
    import trace_reader
    for rec in trace_reader.iter_records(path, want_x=True, hidden=hidden if hidden is not None else trace_reader.H):
        if rec.get("kind") != "prefill" or "attnw" not in rec:
            continue
        yield {"request": rec["request"], "layer": rec["layer"], "pos": rec["pos"], "tok": rec["tok"], "w": rec["attnw"]}
