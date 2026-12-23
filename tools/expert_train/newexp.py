#!/usr/bin/env python3
"""Step 1 of plan 0.4: a few new experts at layer 39 of Qwen4-35B-A3B, trained offline, applied additively beside the router's
top-8 with their own gate. All model weights are frozen; only the new experts' weights and gates (or the control's matrix) train.

Model (per row t, the last layer, n_embd N, HC streams):
  bo_host  = the recorded MoE output (picks + shared expert, GRADL), already inside the recorded residual R (GRADF)
  bo_new   = sum_j a_j(x_t) * f_j(x_t),   f_j = host-shaped SwiGLU expert j (silu(x Wg_j^T) * (x Wu_j^T)) Wd_j^T
             a_j(x)  = x . u_j + c_j      (u_j, c_j start at 0, so bo_new = 0 and the output is exactly the host's)
  R'       = R + scale * bo_new,  scale = 2 sigmoid(inj / HC)   (the write of stage_a.py step 3)
  loss     = next-token cross entropy through the final read and the LM head (stage_a.head_forward / ce_blocks, frozen)
Gradients: the head's backward is stage_a.head_backward (hand-written, checked there); the expert part uses torch autograd with
the head's dL/dbo as the cotangent. A finite-difference check is in test_newexp.py.

Commands
  newexp.py cachehead --gguf G --out F16FILE             dequantise output.weight once to float16 rows (the head used in training)
  newexp.py train --texts DIR --gguf G --head F16FILE --fold TEST --out DIR [options]   one leave-one-text-out fold
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "router_grad"))
sys.path.insert(0, os.path.join(HERE, "..", "router_grad"))
import stage_a as sa  # noqa: E402  (the head, the write, the CE and the head backward; the recording reader)
import jump_real as jr  # noqa: E402  (Experts: host expert weights dequantised from the GGUF, the offline expert path)

LAYER = 39
DT = torch.float32


# ----------------------------------------------------------------------------------------------- head cache
class HeadF16:
    """The LM head's output.weight as float16 rows in a raw file (dequantised once from the GGUF). The HC norm and down/up
    tensors come from the GGUF (small). vocab_blocks yields float32 blocks, read with plain file reads (no mmap)."""

    def __init__(self, gguf: str, path: str):
        self._g = sa.GgufHead(gguf)
        self.path = path
        self.n_vocab, self.n_embd, self.hc, self.lr = self._g.n_vocab, self._g.n_embd, self._g.hc, self._g.lr
        need = self.n_vocab * self.n_embd * 2
        if os.path.getsize(path) != need:
            raise SystemExit("%s holds %d bytes, expected %d" % (path, os.path.getsize(path), need))

    def tensors(self, dtype):
        return self._g.tensors(dtype)

    def vocab_blocks(self, dtype, vb: int = 8192):
        with open(self.path, "rb") as f:
            for v0 in range(0, self.n_vocab, vb):
                v1 = min(self.n_vocab, v0 + vb)
                blk = np.fromfile(f, dtype=np.float16, count=(v1 - v0) * self.n_embd).reshape(v1 - v0, self.n_embd)
                yield v0, torch.as_tensor(blk.astype(np.float32), dtype=dtype)


def cache_head(gguf: str, out: str) -> None:
    g = sa.GgufHead(gguf)
    with open(out, "wb") as f:
        for _, blk in g.vocab_blocks(DT):
            blk.numpy().astype(np.float16).tofile(f)
    print("wrote %s (%d bytes)" % (out, os.path.getsize(out)), flush=True)


# ----------------------------------------------------------------------------------------------- data
def load_texts(texts_dir: str, only=None) -> dict:
    """segment -> dict(X, R, inj, tok, tgt, mask) with the next-token target of each row (the last row is not scored).
    only: optional set of segment names to load (the names are still the split's own)."""
    out = {}
    for p in sorted(glob.glob(os.path.join(texts_dir, "text_*.npz"))):
        seg = os.path.basename(p)[len("text_"):-len(".npz")]
        if only is not None and seg not in only:
            continue
        d = np.load(p)
        tok = d["tok"].astype(np.int64)
        n = tok.shape[0]
        tgt = np.zeros(n, np.int64)
        tgt[:-1] = tok[1:]
        mask = np.zeros(n, np.float32)
        mask[:-1] = 1.0
        out[seg] = dict(X=d["X"].astype(np.float32), R=d["R"].astype(np.float32), inj=d["inj"].astype(np.float32),
                        ids=d["ids"].astype(np.int64), tgt=tgt, mask=mask, rec_loss=float(d["rec_loss"]))
    if not out:
        raise SystemExit("no text_*.npz in %s" % texts_dir)
    return out


# ----------------------------------------------------------------------------------------------- the model
class NewExperts(torch.nn.Module):
    """E host-shaped experts (Wg, Wu [E, F, N]; Wd [E, N, F]) with linear gates (U [E, N], c [E]); all zero-gated at init."""

    def __init__(self, wg, wu, wd):
        super().__init__()
        self.Wg = torch.nn.Parameter(torch.as_tensor(wg, dtype=DT).clone())
        self.Wu = torch.nn.Parameter(torch.as_tensor(wu, dtype=DT).clone())
        self.Wd = torch.nn.Parameter(torch.as_tensor(wd, dtype=DT).clone())
        E, N = self.Wg.shape[0], self.Wg.shape[2]
        self.U = torch.nn.Parameter(torch.zeros(E, N, dtype=DT))
        self.c = torch.nn.Parameter(torch.zeros(E, dtype=DT))

    def forward(self, X):
        a = X @ self.U.T + self.c                                      # [M, E]
        G = torch.einsum("mn,efn->emf", X, self.Wg)                    # [E, M, F]
        Up = torch.einsum("mn,efn->emf", X, self.Wu)
        H = torch.nn.functional.silu(G) * Up
        f = torch.einsum("emf,end->emn", H, self.Wd)                  # [E, M, N]
        return (a.T[:, :, None] * f).sum(0)                           # [M, N]


class ControlAdapter(torch.nn.Module):
    """plain linear residual on the layer output: bo_new = X W^T, zero at init (W is N x N)."""

    def __init__(self, N):
        super().__init__()
        self.W = torch.nn.Parameter(torch.zeros(N, N, dtype=DT))

    def forward(self, X):
        return X @ self.W.T


class HostOnly(torch.nn.Module):
    def forward(self, X):
        return torch.zeros_like(X)


def n_params(m) -> int:
    return sum(p.numel() for p in m.parameters())


def batch_ce_and_grads(model, batch, head, wts):
    """CE sum over the batch rows (mask 1) and the parameter gradients of that sum. batch: X, R, inj (np), tgt, mask."""
    X = torch.as_tensor(batch["X"], dtype=DT)
    R = torch.as_tensor(batch["R"], dtype=DT)
    inj = torch.as_tensor(batch["inj"], dtype=DT)
    tgt = torch.as_tensor(batch["tgt"], dtype=torch.long)
    mask = torch.as_tensor(batch["mask"], dtype=DT)
    scale = 2 * torch.sigmoid(inj / R.shape[1])                       # [M, HC]
    bo = model(X)                                                     # [M, N], depends on the parameters
    R_new = R + bo.detach()[:, None, :] * scale[:, :, None]
    cache = sa.head_forward(R_new, head, False, wts)
    loss, dmq = sa.ce_blocks(cache["mq"], tgt, mask, head, DT)
    dR = sa.head_backward(cache, dmq, wts, head.hc)
    dbo = (dR * scale[:, :, None]).sum(1)                             # adjoint of the write
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(bo, params, grad_outputs=dbo, allow_unused=True)
    return float(loss), [torch.zeros_like(p) if g is None else g for p, g in zip(params, grads)]


def eval_rows(model, text, head, wts, chunk=256):
    """per-row CE (nats) of the scored rows of one text, with the model's additive term (zero for the host)."""
    n = text["tgt"].shape[0]
    rows = np.nonzero(text["mask"] > 0)[0]
    ces = []
    with torch.no_grad():
        for s in range(0, rows.size, chunk):
            r = rows[s:s + chunk]
            b = dict(X=text["X"][r], R=text["R"][r], inj=text["inj"][r], tgt=text["tgt"][r], mask=text["mask"][r])
            X = torch.as_tensor(b["X"], dtype=DT)
            R = torch.as_tensor(b["R"], dtype=DT)
            inj = torch.as_tensor(b["inj"], dtype=DT)
            scale = 2 * torch.sigmoid(inj / R.shape[1])
            bo = model(X)
            cache = sa.head_forward(R + bo[:, None, :] * scale[:, :, None], head, False, wts)
            lse, tl = sa.lse_target(cache["mq"], torch.as_tensor(b["tgt"]), head, DT)
            ces.append((lse - tl).numpy().astype(np.float64))
    return np.concatenate(ces)


def pick_init_experts(model_host_ids_list, n_expert, E):
    """the E most used host experts over the training texts (counts of the router picks)"""
    cnt = np.zeros(n_expert, np.int64)
    for ids in model_host_ids_list:
        np.add.at(cnt, ids.reshape(-1), 1)
    order = np.argsort(-cnt, kind="stable")
    return [int(e) for e in order[:E]], cnt


# ----------------------------------------------------------------------------------------------- commands
def make_host_experts(gguf: str, layer: int, picks):
    ex = jr.Experts(gguf, layer, cache=len(picks) + 1)
    wg = np.stack([ex.weights(e)[0] for e in picks])
    wu = np.stack([ex.weights(e)[1] for e in picks])
    wd = np.stack([ex.weights(e)[2] for e in picks])
    return wg, wu, wd


def fold_split(texts: dict, test: str):
    train = [k for k in sorted(texts) if k != test]
    return train


def train_fold(a) -> dict:
    torch.manual_seed(0)
    rng = np.random.default_rng(a.seed)
    texts = load_texts(a.texts)
    if a.fold not in texts:
        raise SystemExit("fold %s is not a text (%s)" % (a.fold, sorted(texts)))
    train_names = [k for k in sorted(texts) if k != a.fold and (a.val is None or k != a.val)]
    head = HeadF16(a.gguf, a.head)
    wts = head.tensors(DT)
    if a.model == "experts":
        picks, cnt = pick_init_experts([texts[k]["ids"] for k in train_names], 256, a.n_new)
        wg, wu, wd = make_host_experts(a.gguf, LAYER, picks)
        model = NewExperts(wg, wu, wd)
    elif a.model == "control":
        model = ControlAdapter(head.n_embd)
        picks = []
    else:
        model = HostOnly()
        picks = []
    params = [p for p in model.parameters()]
    gate_params = [p for n, p in model.named_parameters() if n in ("U", "c")]
    other = [p for n, p in model.named_parameters() if n not in ("U", "c")]
    groups = [dict(params=other, lr=a.lr_weights)]
    if gate_params:
        groups.append(dict(params=gate_params, lr=a.lr_gate))
    opt = torch.optim.Adam(groups) if params else None
    pool = [(k, i) for k in train_names for i in np.nonzero(texts[k]["mask"] > 0)[0]]
    log = dict(model=a.model, fold=a.fold, val=a.val, train=train_names, n_new=a.n_new, picks=picks, lr_weights=a.lr_weights,
               lr_gate=a.lr_gate, batch=a.batch, n_params=n_params(model), steps=[])
    t0 = time.time()
    val_rows = None
    if a.val is not None:
        val_rows = texts[a.val]
    def evaluate(step):
        rec = dict(step=step, seconds=round(time.time() - t0, 1))
        if val_rows is not None:
            rec["val_ce"] = float(eval_rows(model, val_rows, head, wts).mean())
        log["steps"].append(rec)
        print(json.dumps(rec), flush=True)
    if a.steps and params:
        evaluate(0)
        for step in range(1, a.steps + 1):
            idx = rng.choice(len(pool), size=min(a.batch, len(pool)), replace=False)
            rows = {}
            for j in idx:
                k, i = pool[j]
                rows.setdefault(k, []).append(i)
            parts = []
            for k, ii in rows.items():
                ii = np.array(ii)
                T = texts[k]
                parts.append(dict(X=T["X"][ii], R=T["R"][ii], inj=T["inj"][ii], tgt=T["tgt"][ii], mask=T["mask"][ii]))
            batch = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
            loss, grads = batch_ce_and_grads(model, batch, head, wts)
            n_sc = float(batch["mask"].sum())
            opt.zero_grad()
            for p, g in zip(params, grads):
                p.grad = g / n_sc
            opt.step()
            if step % a.eval_every == 0 or step == a.steps:
                evaluate(step)
    out = dict(log=log, fold=a.fold, val=a.val)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        torch.save({k: v.detach() for k, v in model.state_dict().items()}, os.path.join(a.out, "model.pt"))
    return out, model, texts, head, wts


def model_fingerprint(gguf: str) -> str:
    """sha256 over the GGUF's file name, size, the first 1 MiB, and the bytes of blk.39.ffn_gate_inp.weight (the router): cheap,
    and changes with any change to the file's header or the layer's router."""
    import hashlib
    import gguf as gg
    h = hashlib.sha256()
    h.update(os.path.basename(gguf).encode())
    h.update(str(os.path.getsize(gguf)).encode())
    with open(gguf, "rb") as f:
        h.update(f.read(1 << 20))
    t = {x.name: x for x in gg.GGUFReader(gguf).tensors}
    h.update(np.asarray(t["blk.%d.ffn_gate_inp.weight" % LAYER].data).tobytes())
    return "sha256:" + h.hexdigest()


def export_newexp(model, picks, gguf: str, out: str, extra: dict | None = None) -> None:
    """Write the newexp-v1 directory: meta.json and layer_39.npz (the host's expert tensor names, [n_new, rows, cols] float32, and
    the gate vectors as gate_vec [n_new, n_embd]; the gate bias is in meta.json)."""
    os.makedirs(out, exist_ok=True)
    wg = model.Wg.detach().numpy().astype(np.float32)
    wu = model.Wu.detach().numpy().astype(np.float32)
    wd = model.Wd.detach().numpy().astype(np.float32)
    U = model.U.detach().numpy().astype(np.float32)
    c = model.c.detach().numpy().astype(np.float64)
    np.savez(os.path.join(out, "layer_%d.npz" % LAYER), **{"ffn_gate_exps.weight": wg, "ffn_up_exps.weight": wu,
                                                          "ffn_down_exps.weight": wd, "gate_vec": U})
    meta = dict(format="newexp-v1", layers=[LAYER], n_new=int(wg.shape[0]), model_fingerprint=model_fingerprint(gguf),
                gate_bias=[float(v) for v in c], host_init_experts=[int(p) for p in picks],
                array_shapes=dict(**{"ffn_gate_exps.weight": list(wg.shape), "ffn_up_exps.weight": list(wu.shape),
                                     "ffn_down_exps.weight": list(wd.shape)}, gate_vec=list(U.shape)),
                extra_arrays=dict(gate_vec="new experts' gate vectors u_j: a_j(x) = x . gate_vec[j] + gate_bias[j]; x is the "
                                  "router input (the expert input) of the layer, n_embd floats"),
                combine="out = host_output + sum_j a_j(x) * expert_j(x); the host's top-8 and shared expert are unchanged; "
                        "expert_j(x) = (silu(x @ gate_j^T) * (x @ up_j^T)) @ down_j^T with the host's shapes",
                precision="float32 (dequantised from the GGUF; the engine's own quantised kernels are not used)")
    if extra:
        meta.update(extra)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


def cmd_train(a):
    out, model, texts, head, wts = train_fold(a)
    test = texts[a.fold]
    ce_new = eval_rows(model, test, head, wts)
    host = HostOnly()
    ce_host = eval_rows(host, test, head, wts)
    res = dict(out["log"])
    res["test_ce_model"] = float(ce_new.mean())
    res["test_ce_host"] = float(ce_host.mean())
    d = ce_new - ce_host
    res["test_diff_mean"] = float(d.mean())
    res["test_diff_se"] = float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else float("nan")
    res["test_rows"] = int(d.size)
    print(json.dumps({k: v for k, v in res.items() if k != "steps"}, indent=1))
    if a.out:
        with open(os.path.join(a.out, "result_%s_%s.json" % (a.model, a.fold)), "w") as f:
            json.dump(res, f, indent=1)
        if a.model == "experts":
            export_newexp(model, out["log"]["picks"], a.gguf, os.path.join(a.out, "newexp_%s" % a.fold),
                          extra=dict(trained_on=[k for k in sorted(texts) if k != a.fold and k != a.val], held_out=a.fold))
    return 0


def main(argv=None):
    torch.set_num_threads(int(os.environ.get("NEWEXP_THREADS", "2")))   # the machine is shared: 2 cores unless told otherwise
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cachehead")
    c.add_argument("--gguf", required=True)
    c.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--texts", required=True)
    t.add_argument("--gguf", required=True)
    t.add_argument("--head", required=True)
    t.add_argument("--fold", required=True, help="the test text (held out entirely)")
    t.add_argument("--val", default=None, help="validation text (excluded from training, for the step count)")
    t.add_argument("--model", choices=["experts", "control", "host"], default="experts")
    t.add_argument("--n-new", type=int, default=4)
    t.add_argument("--steps", type=int, default=100)
    t.add_argument("--eval-every", type=int, default=25)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--lr-weights", type=float, default=1e-4)
    t.add_argument("--lr-gate", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "cachehead":
        cache_head(a.gguf, a.out)
        return 0
    return cmd_train(a)


if __name__ == "__main__":
    sys.exit(main())
