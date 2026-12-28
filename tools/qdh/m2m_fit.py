"""Many-to-many linear fit: each Qwen layer's routed output from the DeepSeek layers' outputs together.  Each DeepSeek layer is
reduced to its PCA directions (train rows); a group lasso drops whole DeepSeek layers, then ridge is refitted on the kept ones.
Every choice (PCA size, penalties, kept set) is made on the validation requests; R2 is reported on the held-out test requests."""
import json, sys, time, numpy as np, torch

def r2(Y, P):
    return float(1 - ((Y - P) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())

def ridge(G, C, lam):
    d = G.shape[0]
    return torch.linalg.solve(G + lam * (G.diagonal().mean()) * torch.eye(d, device=G.device), C)

def group_lasso(G, C, p, lam, W, L, iters=300):
    """FISTA on 1/2 tr(W'GW) - tr(W'C) + lam*sqrt(p)*sum_g ||W_g||"""
    Z, t = W.clone(), 1.0
    for _ in range(iters):
        V = Z - (G @ Z - C) / L
        V = V.reshape(-1, p, V.shape[1])
        nrm = V.flatten(1).norm(dim=1).clamp_min(1e-30)
        V = (V * (1 - lam * p ** 0.5 / L / nrm).clamp_min(0)[:, None, None]).reshape(W.shape)
        t2 = (1 + (1 + 4 * t * t) ** 0.5) / 2
        Z = V + (t - 1) / t2 * (V - W)
        if (V - W).norm() <= 1e-4 * V.norm().clamp_min(1e-30):
            return V
        W, t = V, t2
    return W

def fit_target(X, Y, tr, va, te, p):
    my = Y[tr].mean(0)
    Yc = Y - my
    n = len(tr)
    G, C = X[tr].T @ X[tr] / n, X[tr].T @ Yc[tr] / n
    L = float(torch.linalg.eigvalsh(G)[-1])
    ng = X.shape[1] // p

    def best_ridge(keep):
        cols = torch.cat([torch.arange(g * p, (g + 1) * p) for g in keep]).to(X.device)
        out = None
        for lam in (1e-3, 1e-2, 1e-1, 1, 10, 100):
            W = ridge(G[cols][:, cols], C[cols], lam)
            s = r2(Y[va], X[va][:, cols] @ W + my)
            if out is None or s > out[0]:
                out = (s, lam, list(keep), cols, W)
        return out
    cands = [best_ridge(range(ng))]
    lmax = float((C.reshape(ng, p, -1).flatten(1).norm(dim=1) / p ** 0.5).max())
    W, seen = torch.zeros_like(C), set()
    for f in (0.6, 0.4, 0.25, 0.15, 0.1, 0.06, 0.035, 0.02):
        W = group_lasso(G, C, p, lmax * f, W, L)
        keep = tuple(int(g) for g in torch.nonzero(W.reshape(ng, -1).norm(dim=1) > 0).flatten())
        if keep and keep not in seen:
            seen.add(keep)
            cands.append(best_ridge(keep))
    singles = [best_ridge([g]) for g in range(ng)]
    one = max(singles, key=lambda c: c[0])
    many = max(cands + [one], key=lambda c: c[0])
    res = {}
    for name, c in (("many", many), ("best_single", one)):
        _, lam, keep, cols, W = c
        res[name] = {"val_r2": c[0], "test_r2": r2(Y[te], X[te][:, cols] @ W + my), "lambda": lam, "donor_layers": keep}
    return res, (many, my)

def selftest():
    torch.manual_seed(0)
    n, p, ng = 900, 8, 6
    X = torch.randn(n, p * ng, dtype=torch.float64)
    T = torch.randn(p, 30, dtype=torch.float64), torch.randn(p, 30, dtype=torch.float64)
    Y = X[:, p:2 * p] @ T[0] + 0.7 * X[:, 4 * p:5 * p] @ T[1] + 0.2 * torch.randn(n, 30, dtype=torch.float64)
    res, _ = fit_target(X, Y, torch.arange(0, 500), torch.arange(500, 700), torch.arange(700, 900), p)
    print(json.dumps(res))
    assert set(res["many"]["donor_layers"]) == {1, 4} and res["many"]["test_r2"] > res["best_single"]["test_r2"] + 0.2
    print("selftest ok")

def main():
    dev = "cuda"
    rep = json.load(open("/mnt/nvme/qdh_hetero/align_loop/report.json"))
    keys = np.load("cache/keys.npy")
    tr, va, te = (torch.tensor(np.flatnonzero(np.isin(keys, rep["splits"][k])), device=dev) for k in ("train", "val", "test"))
    print("rows", len(tr), len(va), len(te), flush=True)
    sizes = (64, 128)
    parts = {p: [] for p in sizes}
    for m in range(28):
        Y = torch.from_numpy(np.load("cache/donor_%02d.npy" % m)).to(dev)
        Yc = Y - Y[tr].mean(0)
        w, V = torch.linalg.eigh(Yc[tr].T @ Yc[tr])
        for p in sizes:
            Z = Yc @ V[:, -p:].flip(1)
            parts[p].append(Z / Z[tr].pow(2).mean().sqrt().clamp_min(1e-12))
        del Y, Yc, w, V
    Xs = {p: torch.cat(parts[p], 1) for p in sizes}
    out = {}
    for l in range(40):
        t0 = time.time()
        Y = torch.from_numpy(np.load("cache/host_%02d.npy" % l)).to(dev)
        fits = {p: fit_target(Xs[p], Y, tr, va, te, p) for p in sizes}
        p = max(sizes, key=lambda q: fits[q][0]["many"]["val_r2"])
        res, (many, my) = fits[p]
        out[l] = dict(res, pca=p)
        torch.save({"W": many[4].cpu(), "cols": many[3].cpu(), "out_mean": my.cpu(), "pca": p}, "maps/L%02d.pt" % l)
        json.dump(out, open("result.json", "w"))
        print("L%02d many R2 %.3f from donor layers %s | best single R2 %.3f (layer %s) | pca %d, %.0fs" % (
            l, res["many"]["test_r2"], res["many"]["donor_layers"], res["best_single"]["test_r2"],
            res["best_single"]["donor_layers"], p, time.time() - t0), flush=True)

selftest() if "--selftest" in sys.argv else main()
