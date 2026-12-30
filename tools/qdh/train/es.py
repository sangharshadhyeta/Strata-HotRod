"""(mu, lambda) evolution strategy with SPSA-style paired perturbations, on a unit box [0, 1]^d (stdlib only).

Per generation g with mean m_g and step sigma_g = max(sigma_min, sigma0 * decay**g):
  - lam_pairs Rademacher directions delta_j in {-1, +1}^d (one per pair, drawn from Random(seed * 100003 + g));
  - two trials per pair, u = clip01(m_g + s * sigma_g * delta_j) with s = +1 and s = -1 (the paired SPSA design:
    the two members of a pair share delta_j, so their reward difference is a directional measurement);
  - after the trials are scored and the removal rule has run, the parents (rules.select_parents: the top mu_frac of the
    kept trials and the elite) give the next mean by log-rank recombination (rules.rank_weights).

The proposals of a generation depend only on (seed, g, mean, sigma), so a restarted trainer regenerates the same trials.
The pair differences are returned by pair_differences() for the ledger; they are a diagnostic, not an update rule.
"""
import random

from rules import rank_weights


def clip01(x):
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


class ES:
    def __init__(self, mean0, sigma0, lam_pairs, seed=1, decay=0.8, sigma_min=0.05):
        if lam_pairs < 1:
            raise ValueError("lam_pairs must be at least 1")
        self.dim = len(mean0)
        self.mean = [clip01(float(x)) for x in mean0]
        self.sigma0 = float(sigma0)
        self.lam_pairs = int(lam_pairs)
        self.seed = int(seed)
        self.decay = float(decay)
        self.sigma_min = float(sigma_min)

    def sigma_at(self, gen):
        return max(self.sigma_min, self.sigma0 * self.decay ** gen)

    def proposals(self, gen):
        """2 * lam_pairs trials of generation gen: [{'trial', 'u', 'pair', 'sign', 'delta', 'sigma'}]."""
        rng = random.Random(self.seed * 100003 + gen)
        sig = self.sigma_at(gen)
        out = []
        for j in range(self.lam_pairs):
            delta = [rng.choice((-1.0, 1.0)) for _ in range(self.dim)]
            for sign in (1.0, -1.0):
                u = [clip01(m + sign * sig * d) for m, d in zip(self.mean, delta)]
                out.append({"trial": "g%03d_p%02d_%s" % (gen, j, "plus" if sign > 0 else "minus"),
                            "u": u, "pair": j, "sign": int(sign), "delta": delta, "sigma": sig})
        return out

    def update(self, parents):
        """parents: best first, [{'u': [...], 'reward': float}].  No parents: the mean is kept (returned unchanged)."""
        if not parents:
            return list(self.mean)
        w = rank_weights(len(parents))
        self.mean = [clip01(sum(wi * p["u"][k] for wi, p in zip(w, parents))) for k in range(self.dim)]
        return list(self.mean)


def pair_differences(trials):
    """For each pair j with both members scored: (r_plus - r_minus) / (2 sigma).  trials: dicts with 'pair', 'sign',
    'reward' (None when not scored), 'sigma'.  Returns {pair: value}; a diagnostic written to the ledger."""
    by = {}
    for t in trials:
        if t.get("reward") is None:
            continue
        by.setdefault(t["pair"], {})[t["sign"]] = t
    out = {}
    for j, both in sorted(by.items()):
        if 1 in both and -1 in both:
            sig = both[1].get("sigma") or 1.0
            out[j] = (both[1]["reward"] - both[-1]["reward"]) / (2.0 * sig)
    return out
