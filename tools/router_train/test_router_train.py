"""Tests of the window chooser on SYNTHETIC data (no trace, no GGUF).  Run: /usr/bin/python3 tools/router_train/test_router_train.py
(or pytest on this file).  The planted rule: the window experts are the top-8 of a fixed linear function of the attention window
phi(w) (the history), with x independent of the target, so a model without the attention input cannot learn it."""
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "predictor"))
import model as M  # noqa: E402
import train as T  # noqa: E402
from aar_router import phi  # noqa: E402

E, H, MW, L = 256, 64, 40, 3          # small synthetic sizes (the real ones: 256, 2048, 40, 10)


def make_world(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    W = (rng.standard_normal((L, E, H)) / np.sqrt(H)).astype(np.float32)           # the "model's own routers"
    x = rng.standard_normal((n, H)).astype(np.float32)
    w = rng.dirichlet(np.ones(MW) * 0.3, size=n).astype(np.float32)               # attention windows (rows sum to 1)
    Z = rng.standard_normal((M.phi_dim(MW, True), E)).astype(np.float32)
    p = phi(torch.from_numpy(w), True).numpy()
    rule = p @ Z
    rule = rule - rule.mean(0, keepdims=True)     # centred per expert: no expert is in the window more often than another (no marginal shortcut)
    top = np.argsort(-rule, axis=1)[:, :8]
    Y = np.zeros((n, E), np.float32)
    Y[np.arange(n)[:, None], top] = 1.0
    return W, x, w, Y


def blocks_from(x, w, Y, layers=L):
    """Blocks in the train.py layout (one dict per layer index), the same rows for each layer (distinct by a layer offset)."""
    out = []
    for l in range(layers):
        out.append(dict(x=x.astype(np.float16), w=w.astype(np.float16), Y=Y.astype(np.uint8), req=np.zeros(len(x), np.int32)))
    return out


def train_short(model, blocks, steps, seed=0, batch=128, lr=1e-2):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    sched = T.Schedule([len(d["x"]) for d in blocks], batch, seed)
    for s in range(steps):
        k, idx = sched.batch_at(s)
        T.train_step(model, opt, blocks, k, idx)
    return opt


def test_shapes_and_param_budget():
    W, x, w, Y = make_world()
    m = M.WindowChooser(W, use_attn=True)
    logits, alpha = m(1, torch.from_numpy(x[:7]), torch.from_numpy(w[:7]))
    assert tuple(logits.shape) == (7, E) and tuple(alpha.shape) == (7, E)
    pc = m.param_counts()
    assert pc["phi_dim"] == M.M_WINDOW + M.M_WINDOW // 2 + 1
    # the real size: ten attention layers of the 35B (E 256, H 2048, M 40, rank 32): trainable must stay under 5M
    big = M.WindowChooser(np.zeros((10, E, 2048), np.float32), use_attn=True)
    assert big.param_counts()["trainable"] < 5_000_000, big.param_counts()
    assert big.param_counts()["frozen_router_copies"] == 10 * E * 2048


def test_frozen_router_and_near_identity_start():
    W, x, w, Y = make_world()
    m = M.WindowChooser(W, use_attn=True)
    cell = m.cells[0]
    assert not cell.W_r.requires_grad, "the model's own router must be frozen"
    h, ww = torch.from_numpy(x[:50]), torch.from_numpy(w[:50])
    logits, alpha = m(0, h, ww)
    assert torch.allclose(alpha, torch.full_like(alpha, 0.5)), "alpha must start at 0.5 (not exact 0)"
    own = h @ torch.from_numpy(W[0]).T
    for n in (8, 16, 32):   # the start ranks experts as the model's own router does
        a = torch.topk(logits, n, dim=1).indices
        b = torch.topk(own, n, dim=1).indices
        assert torch.equal(a, b), "top-%d at the start must equal the own router's" % n


def test_every_trainable_part_gets_gradient():
    W, x, w, Y = make_world()
    m = M.WindowChooser(W, use_attn=True)
    h, ww, y = torch.from_numpy(x[:64]), torch.from_numpy(w[:64]), torch.from_numpy(Y[:64])
    logits, _ = m(0, h, ww)
    F.binary_cross_entropy_with_logits(logits, y).backward()
    c = m.cells[0]
    assert c.A.grad is not None and float(c.A.grad.abs().sum()) > 0, "A must learn from the start"
    assert float(c.G.up.weight.grad.abs().sum()) > 0, "the gate's output layer must learn from the start"
    assert float(c.b.grad.abs().sum()) > 0
    assert c.W_r.grad is None, "frozen router gets no gradient"
    # after one step the first gate layer is reached too (its gradient flows through up.weight, nonzero after a step)
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad and p.grad is not None:
                p -= 0.1 * p.grad
    m.zero_grad()
    logits, _ = m(0, h, ww)
    F.binary_cross_entropy_with_logits(logits, y).backward()
    assert float(c.G.down.weight.grad.abs().sum()) > 0, "the gate's bottleneck learns after the first step"


def test_window_targets_union_and_tail():
    ids = np.array([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]], np.int16)
    valid, Y = M.window_targets(ids, np.full(5, 4), 2)
    assert valid.tolist() == [True, True, True, False, False]
    assert set(np.nonzero(Y[0])[0].tolist()) == {2, 3, 4, 5}        # rows 1 and 2 of the same block
    assert set(np.nonzero(Y[2])[0].tolist()) == {6, 7, 8, 9}


def test_learns_planted_rule_attention_beats_x_only():
    W, x, w, Y = make_world(n=3000)
    tr = slice(0, 2400)
    va = slice(2400, 3000)
    blocks = [dict(x=x[tr].astype(np.float16), w=w[tr].astype(np.float16), Y=Y[tr].astype(np.uint8), req=np.zeros(2400, np.int32))
              for _ in range(L)]
    val = [dict(x=x[va].astype(np.float16), w=w[va].astype(np.float16), Y=Y[va].astype(np.uint8), req=np.zeros(600, np.int32))
           for _ in range(L)]
    torch.manual_seed(0)
    att = M.WindowChooser(W, use_attn=True, rank=16)
    xo = M.WindowChooser(W, use_attn=False, rank=16)
    base = T.evaluate(M.WindowChooser(W, use_attn=True, rank=16), val)["R@16"]
    train_short(att, blocks, 600, seed=1)
    train_short(xo, blocks, 600, seed=1)
    ra = T.evaluate(att, val)["R@16"]
    rx = T.evaluate(xo, val)["R@16"]
    print("planted rule: R@16 start %.3f, attention %.3f, x-only %.3f" % (base, ra, rx))
    assert ra > base + 0.1, (base, ra)
    assert ra > rx + 0.1, (ra, rx)


def test_resume_gives_the_same_loss_curve():
    W, x, w, Y = make_world(n=800)
    blocks = [dict(x=x.astype(np.float16), w=w.astype(np.float16), Y=Y.astype(np.uint8), req=np.zeros(800, np.int32)) for _ in range(L)]
    sched = T.Schedule([len(d["x"]) for d in blocks], 64, 7)

    def run(model, opt, start, stop, losses):
        for s in range(start, stop):
            k, idx = sched.batch_at(s)
            losses.append(T.train_step(model, opt, blocks, k, idx))

    torch.manual_seed(3)
    m1 = M.WindowChooser(W, use_attn=True, rank=8)
    o1 = torch.optim.Adam([p for p in m1.parameters() if p.requires_grad], lr=1e-2)
    full = []
    run(m1, o1, 0, 6, full)
    torch.manual_seed(3)
    m2 = M.WindowChooser(W, use_attn=True, rank=8)
    o2 = torch.optim.Adam([p for p in m2.parameters() if p.requires_grad], lr=1e-2)
    part = []
    run(m2, o2, 0, 3, part)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "last.pt")
        T.save_ckpt(p, m2, o2, 3, {"score": 0.0, "step": 0})
        torch.manual_seed(999)              # a different init: the checkpoint must overwrite it
        m3 = M.WindowChooser(W, use_attn=True, rank=8)
        o3 = torch.optim.Adam([p_ for p_ in m3.parameters() if p_.requires_grad], lr=1e-2)
        step, _ = T.load_ckpt(p, m3, o3)
        assert step == 3
        run(m3, o3, 3, 6, part)
    assert np.allclose(full, part, rtol=0, atol=1e-6), (full, part)


def test_donor_columns_do_not_change_host_scores():
    W, x, w, Y = make_world()
    m = M.WindowChooser(W, use_attn=True, rank=8)
    with torch.no_grad():
        for c in m.cells:                    # a trained-looking state, so the test is not about zeros
            c.A.add_(0.1 * torch.randn_like(c.A))
            c.G.up.weight.add_(0.1 * torch.randn_like(c.G.up.weight))
            c.b.add_(0.1 * torch.randn_like(c.b))
    h, ww = torch.from_numpy(x[:40]), torch.from_numpy(w[:40])
    before, ab = m(2, h, ww)
    M.append_experts(m, 8)
    after, aa = m(2, h, ww)
    assert after.shape[1] == E + 8
    assert torch.equal(before, after[:, :E]) and torch.equal(ab, aa[:, :E]), "host columns must be bit-identical"


def test_adapter_roundtrip_and_format():
    W, x, w, Y = make_world()
    m = M.WindowChooser(W, use_attn=True, rank=8)
    with torch.no_grad():
        m.cells[1].A.add_(0.05)
    with tempfile.TemporaryDirectory() as d:
        prefix = os.path.join(d, "adapter_Wtest")
        M.save_adapter(prefix, m, [3, 7, 11], {"window": 1})
        m2, desc = M.load_adapter(prefix, W)
        assert desc["n_host_experts"] == E and desc["layers"] == [3, 7, 11] and desc["M"] == MW
        assert desc["frozen_router_copy_not_saved"] is True
        z = np.load(prefix + ".npz")
        assert all(z[k].dtype == np.float32 for k in z.files)
        h, ww = torch.from_numpy(x[:20]), torch.from_numpy(w[:20])
        a, _ = m(1, h, ww)
        b, _ = m2(1, h, ww)
        assert torch.equal(a, b)


def test_split_and_schedule_are_deterministic():
    import build_dataset as B
    s1 = B.split_requests(list(range(1, 21)), 0)
    s2 = B.split_requests(list(range(1, 21)), 0)
    assert s1 == s2 and len(s1["train"]) == 14 and len(s1["val"]) == 3 and len(s1["test"]) == 3
    assert not (set(s1["train"]) & set(s1["val"])) and not (set(s1["train"]) & set(s1["test"]))
    sch = T.Schedule([10, 0, 300], 64, 5)
    assert [sch.batch_at(i)[0] for i in range(20)] == [sch.batch_at(i)[0] for i in range(20)]


TESTS = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
    ok = bad = 0
    for t in TESTS:
        try:
            t()
            ok += 1
            print("PASS", t.__name__)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print("FAIL", t.__name__, repr(e)[:300])
    print("%d passed, %d failed" % (ok, bad))
    sys.exit(1 if bad else 0)
