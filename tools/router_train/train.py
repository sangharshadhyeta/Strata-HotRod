"""Trains the window chooser (model.py) on the shards written by build_dataset.py.

Target and loss: for row t of one attention layer, the window set S = the union of the model's own picks at tokens t+1..t+W of
the same request (multi-hot over the 256 experts). Loss: binary cross entropy with logits, one independent yes/no per expert,
averaged over the batch and the 256 experts. Why BCE: the output is a SET of N experts, not one choice; a softmax would spread
its mass over the 8W experts of the window and rank them against each other, while BCE gives each expert its own probability of
being in the window, and the top-N of these probabilities is the chosen set.

Batches: one layer per step (the layer selects the cell), B rows drawn without replacement inside the layer. The order is a pure
function of the seed and the epoch (numpy default_rng([seed, epoch])), so a resumed run takes the same batches as an uninterrupted
one. Checkpoints (trainable parameters, Adam state, step, best score) are written every --ckpt-every steps and at each new best
validation score; the last one is resumed automatically. Early stop: no improvement of the validation score (mean recall@N over
N in 8, 16, 32, 64, on all validation rows) for --patience evaluations, or the --hours time budget.

Usage (one window, under the resource limits of the task):
  systemd-run --scope -q -p MemoryMax=2500M -p MemorySwapMax=0 nice -n 10 env OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
    /usr/bin/python3 tools/router_train/train.py --window 4 --hours 1.8
"""
import argparse, json, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "predictor"))
from model import WindowChooser, window_targets, N_EXPERTS, save_adapter  # noqa: E402

NS = (8, 16, 32, 64)
DEFAULT_DATA = "/mnt/nvme/strata-data/qdh/router/train"


def load_blocks(data_dir, split, W, layers, use_shards=None):
    """Valid rows of the requests of `split`, per attention layer: list (one entry per layer index) of dicts with x f16 [n, H],
    w f16 [n, M], Y uint8 [n, E] and req (the request id of each row).  Rows are the window-valid rows only."""
    with open(os.path.join(data_dir, "manifest.json")) as f:
        man = json.load(f)
    reqs = sorted(int(q) for q, v in man["requests"].items() if v["split"] == split)
    out = [dict(x=[], w=[], Y=[], req=[]) for _ in layers]
    for q in reqs:
        z = np.load(os.path.join(data_dir, "shards", man["requests"][str(q)]["shard"]))
        lay = z["layer"]
        for li, l in enumerate(layers):
            rows = np.nonzero(lay == l)[0]
            if len(rows) == 0:
                continue
            valid, Y = window_targets(z["ids"][rows], np.full(len(rows), len(rows) - 1), W)
            sel = rows[valid]
            out[li]["x"].append(z["x"][sel]); out[li]["w"].append(z["w"][sel])
            out[li]["Y"].append(Y[valid]); out[li]["req"].append(np.full(int(valid.sum()), q, np.int32))
    for d in out:
        for kk in list(d):
            d[kk] = np.concatenate(d[kk]) if d[kk] else np.zeros((0,), np.float32)
    return out


class Schedule:
    """Deterministic batch order: epoch e takes the layers in a seeded random order and rows in a seeded random order inside each layer."""

    def __init__(self, sizes, batch, seed):
        self.sizes, self.batch, self.seed = list(sizes), batch, seed
        self.per_epoch = sum(-(-n // batch) for n in self.sizes if n > 0)
        self._epoch, self._list = None, None

    def _build(self, e):
        rng = np.random.default_rng([self.seed, e])
        out = []
        for k in rng.permutation(len(self.sizes)):
            n = self.sizes[k]
            if n == 0:
                continue
            idx = rng.permutation(n)
            for s in range(0, n, self.batch):
                out.append((int(k), idx[s:s + self.batch]))
        return out

    def batch_at(self, step):
        e, j = divmod(step, self.per_epoch)
        if e != self._epoch:
            self._epoch, self._list = e, self._build(e)
        return self._list[j]


def recall_at_n(scores, Y, ns=NS):
    """Mean over rows of |true set and top-N| / |true set|.  scores [n, E] (torch), Y [n, E] (0/1 torch).  Returns {N: value}."""
    denom = Y.sum(1).clamp(min=1).float()
    out = {}
    for n in ns:
        top = torch.topk(scores, n, dim=1).indices
        hits = torch.gather(Y, 1, top).sum(1).float()
        out[n] = float((hits / denom).mean())
    return out


@torch.no_grad()
def evaluate(model, blocks, chunk=4096):
    """Validation on all rows of all layers: BCE, recall@N, mean gate alpha.  blocks: the output of load_blocks."""
    model.eval()
    loss_sum, n_el, rec = 0.0, 0, {n: [] for n in NS}
    alpha_sum, alpha_n = 0.0, 0
    for k, d in enumerate(blocks):
        n = len(d["x"])
        for s in range(0, n, chunk):
            h = torch.from_numpy(d["x"][s:s + chunk].astype(np.float32))
            w = torch.from_numpy(d["w"][s:s + chunk].astype(np.float32))
            Y = torch.from_numpy(d["Y"][s:s + chunk].astype(np.float32))
            logits, alpha = model(k, h, w)
            loss_sum += float(F.binary_cross_entropy_with_logits(logits, Y, reduction="sum"))
            n_el += Y.numel()
            alpha_sum += float(alpha.sum()); alpha_n += alpha.numel()
            r = recall_at_n(logits, Y.long())
            for kk in NS:
                rec[kk].append((r[kk], len(h)))
    model.train()
    res = {"loss": loss_sum / max(n_el, 1), "alpha_mean": alpha_sum / max(alpha_n, 1)}
    for kk in NS:
        tot = sum(v * m for v, m in rec[kk]); cnt = sum(m for _, m in rec[kk])
        res["R@%d" % kk] = tot / max(cnt, 1)
    res["score"] = float(np.mean([res["R@%d" % kk] for kk in NS]))
    return res


def train_step(model, opt, blocks, k, idx):
    d = blocks[k]
    h = torch.from_numpy(d["x"][idx].astype(np.float32))
    w = torch.from_numpy(d["w"][idx].astype(np.float32))
    Y = torch.from_numpy(d["Y"][idx].astype(np.float32))
    logits, _ = model(k, h, w)
    loss = F.binary_cross_entropy_with_logits(logits, Y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return float(loss.detach())


def trainable_state(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def save_ckpt(path, model, opt, step, best):
    tmp = path + ".tmp"
    torch.save({"params": trainable_state(model), "opt": opt.state_dict(), "step": step, "best": best}, tmp)
    os.replace(tmp, path)
    return os.path.getsize(path)


def load_ckpt(path, model, opt):
    ck = torch.load(path, weights_only=False)
    with torch.no_grad():
        named = dict(model.named_parameters())
        for n, v in ck["params"].items():
            named[n].copy_(v)
    opt.load_state_dict(ck["opt"])
    return ck["step"], ck["best"]


def adapter_prefix(run_dir, window, no_attn):
    return os.path.join(run_dir, "adapter_W%d%s" % (window, "_noattn" if no_attn else ""))


def write_adapter(run_dir, model, layers, a, best, man):
    """The adapter (plain float32 .npz + .json) that the engine side can load later; returns the bytes written."""
    meta = {"window": a.window, "trained_on": man["trace"], "data_manifest": os.path.join(a.data, "manifest.json"),
            "split": man["split"], "seed": a.seed, "rank": a.rank, "lr": a.lr, "batch": a.batch,
            "init": "W_r frozen (the model's own router); down ~ N(0, 1/d); up = 0 weight, 0 bias (alpha = 0.5); A = 0; b = 0",
            "best_step": best["step"], "best_val_score": best["score"], "x_only_baseline": bool(a.no_attn),
            "loss": "BCE with logits over 256 experts vs the union of the next-W picks"}
    prefix = adapter_prefix(run_dir, a.window, a.no_attn)
    save_adapter(prefix, model, layers, meta)
    return os.path.getsize(prefix + ".npz") + os.path.getsize(prefix + ".json")


def build_model(W, use_attn, rank):
    return WindowChooser(W, use_attn=use_attn, rank=rank)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--window", type=int, required=True, choices=[1, 4, 8])
    ap.add_argument("--no-attn", action="store_true", help="the x-only baseline: the attention window is zeroed")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=10 ** 9)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--min-delta", type=float, default=1e-3, help="an evaluation counts as an improvement for the patience only when the score rises by more")
    ap.add_argument("--run-dir", default=None, help="checkpoint folder (default <data>/ckpt/W<w>[_noattn])")
    ap.add_argument("--smoke", action="store_true", help="a short run with no checkpoints kept (smoke test)")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.manual_seed(a.seed)
    man = json.load(open(os.path.join(a.data, "manifest.json")))
    layers = man["layers"]
    rw = np.load(os.path.join(a.data, "router_w.npz"))
    W = rw["W"]
    run_dir = a.run_dir or os.path.join(a.data, "ckpt", "W%d%s" % (a.window, "_noattn" if a.no_attn else ""))
    os.makedirs(run_dir, exist_ok=True)
    t0 = time.time()
    train = load_blocks(a.data, "train", a.window, layers)
    val = load_blocks(a.data, "val", a.window, layers)
    sizes = [len(d["x"]) for d in train]
    print("data: train rows per layer %s (total %d), val rows %d, window %d" % (sizes, sum(sizes), sum(len(d["x"]) for d in val), a.window), flush=True)
    model = build_model(W, not a.no_attn, a.rank)
    pc = model.param_counts()
    print("model: trainable %d, frozen router copies %d, phi dim %d" % (pc["trainable"], pc["frozen_router_copies"], pc["phi_dim"]), flush=True)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    sched = Schedule(sizes, a.batch, a.seed)
    step, best = 0, {"score": -1.0, "step": 0}
    last = os.path.join(run_dir, "last.pt")
    if os.path.exists(last) and not a.smoke:
        step, best = load_ckpt(last, model, opt)
        print("resumed from %s at step %d (best %.4f at %d)" % (last, step, best["score"], best["step"]), flush=True)
    written = 0
    bad = 0
    loss_acc, n_acc, t_last = 0.0, 0, time.time()
    while step < a.max_steps:
        if (time.time() - t0) / 3600 > a.hours:
            print("time budget of %.2f h reached at step %d" % (a.hours, step), flush=True)
            break
        k, idx = sched.batch_at(step)
        loss_acc += train_step(model, opt, train, k, idx)
        n_acc += 1
        step += 1
        if step % a.log_every == 0:
            now = time.time()
            print("step=%d epoch=%d loss=%.5f s_per_step=%.4f elapsed_min=%.1f" % (step, step // sched.per_epoch, loss_acc / n_acc,
                  (now - t_last) / n_acc, (now - t0) / 60), flush=True)
            loss_acc, n_acc, t_last = 0.0, 0, time.time()
        if step % a.eval_every == 0 or step == a.max_steps:
            ev = evaluate(model, val)
            improved = ev["score"] > best["score"]
            best_before = best["score"]
            if improved:
                best = {"score": ev["score"], "step": step}
                written += write_adapter(run_dir, model, layers, a, best, man)
            print("eval step=%d val_loss=%.5f R@8=%.4f R@16=%.4f R@32=%.4f R@64=%.4f score=%.4f alpha_mean=%.4f best_step=%d%s" % (
                step, ev["loss"], ev["R@8"], ev["R@16"], ev["R@32"], ev["R@64"], ev["score"], ev["alpha_mean"], best["step"],
                " (new best)" if improved else ""), flush=True)
            significant = ev["score"] > best_before + a.min_delta
            bad = 0 if significant else bad + 1
            if bad >= a.patience:
                print("early stop: no validation improvement for %d evaluations" % bad, flush=True)
                break
        if step % a.ckpt_every == 0 and not a.smoke:
            written += save_ckpt(last, model, opt, step, best)
    if not a.smoke:
        written += save_ckpt(last, model, opt, step, best)
        written += write_adapter(run_dir, model, layers, a, best, man)
    print("done step=%d best_step=%d best_score=%.4f checkpoint_bytes_written=%d total_min=%.1f" % (
        step, best["step"], best["score"], written, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
