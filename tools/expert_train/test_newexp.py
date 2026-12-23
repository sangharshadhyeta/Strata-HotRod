"""Tests for newexp.py: zero gate gives the host output exactly; finite-difference check of the gradients (float64, real rows of
the 15 Dec recording, the host head); export format. Run: CUDA_VISIBLE_DEVICES= /usr/bin/python3 tools/expert_train/test_newexp.py
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import newexp as nx  # noqa: E402

torch.set_num_threads(2)

GGUF = os.environ.get("NEWEXP_GGUF") or "/home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"   # any Qwen4-35B-A3B GGUF serves the checks: same shapes
HEAD = os.environ.get("NEWEXP_HEAD") or "/mnt/nvme/strata-data/qdh/expert-train/head_f16.bin"   # newexp.py cachehead builds it
TEXTS = os.environ.get("NEWEXP_TEXTS") or "/home/Projects/serving/keep/qdh/expert-train/texts"


def test_zero_gate_is_exact_host():
    rng = np.random.default_rng(0)
    F, N = 8, 2048
    m = nx.NewExperts(rng.normal(size=(2, F, N)) * 0.02, rng.normal(size=(2, F, N)) * 0.02, rng.normal(size=(2, N, F)) * 0.02)
    X = torch.as_tensor(rng.normal(size=(5, N)), dtype=torch.float32)
    assert torch.equal(m(X), torch.zeros(5, N))


def test_finite_difference_gradients():
    nx.DT = torch.float64
    texts = nx.load_texts(TEXTS, only={"code"})
    T = texts["code"]
    rows = np.nonzero(T["mask"] > 0)[0][:6]
    batch = dict(X=T["X"][rows], R=T["R"][rows], inj=T["inj"][rows], tgt=T["tgt"][rows], mask=T["mask"][rows])
    head = nx.HeadF16(GGUF, HEAD)
    wts = head.tensors(torch.float64)
    rng = np.random.default_rng(1)
    picks = [0, 1]
    wg, wu, wd = nx.make_host_experts(GGUF, nx.LAYER, picks)
    m = nx.NewExperts(wg, wu, wd)
    with torch.no_grad():
        m.U.copy_(torch.as_tensor(rng.normal(size=m.U.shape) * 1e-3))
        m.c.copy_(torch.as_tensor(rng.normal(size=m.c.shape) * 1e-3))
    _, grads = nx.batch_ce_and_grads(m, batch, head, wts)
    names = [n for n, _ in m.named_parameters()]
    params = list(m.parameters())
    probes = [("U", (0, 5)), ("c", (1,)), ("Wd", (0, 3, 7)), ("Wg", (1, 2, 9)), ("Wu", (0, 11, 4)), ("U", (1, 100))]
    h = 1e-4   # 1e-6 is rounding noise on small gradients (the loss is about 24: 1.2e-3 relative on a 1.6e-5 one); 1e-4 agrees to 1.2e-5
    worst = 0.0
    for name, idx in probes:
        p = params[names.index(name)]
        g = grads[names.index(name)]
        with torch.no_grad():
            p[idx] += h
        lp, _ = nx.batch_ce_and_grads(m, batch, head, wts)
        with torch.no_grad():
            p[idx] -= 2 * h
        lm, _ = nx.batch_ce_and_grads(m, batch, head, wts)
        with torch.no_grad():
            p[idx] += h
        fd = (lp - lm) / (2 * h)
        an = float(g[idx])
        rel = abs(fd - an) / max(abs(an), abs(fd), 1e-12)
        worst = max(worst, rel)
        print("%-3s %-12s analytic %.8e fd %.8e rel %.2e" % (name, idx, an, fd, rel))
    nx.DT = torch.float32
    assert worst < 1e-4, worst


def test_export_format():
    texts = nx.load_texts(TEXTS, only={"code"})
    m = nx.NewExperts(np.zeros((2, 8, 2048)), np.zeros((2, 8, 2048)), np.zeros((2, 2048, 8)))
    with tempfile.TemporaryDirectory() as d:
        nx.export_newexp(m, [5, 9], GGUF, d)
        meta = json.load(open(os.path.join(d, "meta.json")))
        assert meta["format"] == "newexp-v1" and meta["layers"] == [39] and meta["n_new"] == 2
        assert meta["model_fingerprint"].startswith("sha256:") and len(meta["gate_bias"]) == 2
        z = np.load(os.path.join(d, "layer_39.npz"))
        assert set(z.files) == {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", "gate_vec"}
        assert z["ffn_gate_exps.weight"].shape == (2, 8, 2048) and z["ffn_down_exps.weight"].shape == (2, 2048, 8)
    assert "code" in texts


if __name__ == "__main__":
    for f in [v for k, v in dict(globals()).items() if k.startswith("test_")]:
        f()
        print("ok", f.__name__, flush=True)
