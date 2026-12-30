"""The trained parameter block and the spec interface spec_for(params) -> spec file path.

The policy trained first is the donor DEMAND GATE and POOL: the keys the notes list (docs/qdh-proposals/donor_pool_notes.md,
spec format v3, `pick router` rows): weight, topk, pool_ram_mib, min_prob, scale, and which of the five fitted pairs
(row_specs.POOL_PAIRS) are active.  The gate signal keys (T_on, T_off, ema A, dwell W, warm N) are NOT in the notes yet:
and the demand gate (spec key `gate entropy on T off T2 ema A dwell W warm N`, committed in row_specs.py and
donor_pool_notes.md section "Demand gate").  The gate keys are trained as: gate_enabled (bool), gate_on (log-scale
threshold T_on), gate_gap_frac f (T_off = T_on - gap with gap = f * T_on, f in [0.1, 0.9], so 0 < T_off < T_on always),
gate_ema A in [0.05, 1], gate_dwell W and gate_warm N (small integers).

Parameters live in a unit box u in [0, 1]^d (the ES works there):
  float    lo + u (hi - lo)
  logfloat exp(log lo + u (log hi - log lo))                  (gate_on)
  int      round(lo + u (hi - lo))                            (dwell, warm)
  logint   round(exp(log lo + u (log hi - log lo)))          (pool_ram_mib)
  bool     u >= 0.5                                          (scale, the gate switch, each pair's on/off mask)
Defaults are the values the spec writer uses today (weight 0.1, topk 1, pool_ram_mib 512, min_prob 0, scale off, all
five pairs on).  The router adapter's own weights will be a further block of the same ES (ROUTER_BLOCK, not built).
"""
import math
import os
import sys

GATE_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gate"))
PENDING_KEYS = []   # the gate keys are live now (row_specs.gate_value); a key listed here is refused by SpecWriter
ROUTER_BLOCK = "router adapter weights: not implemented (a further parameter block of the same ES; see the notes)"


class UnknownKey(ValueError):
    pass


class PendingKey(ValueError):
    pass


class InvalidSpec(ValueError):
    pass


class Param:
    def __init__(self, name, kind, lo, hi, default, group="pool"):
        self.name, self.kind, self.lo, self.hi, self.default, self.group = name, kind, lo, hi, default, group

    def to_unit(self, value):
        if self.kind == "bool":
            return 0.75 if value else 0.25
        if self.kind in ("logint", "logfloat"):
            a, b = math.log(self.lo), math.log(self.hi)
            return (math.log(float(value)) - a) / (b - a)
        return (float(value) - self.lo) / (self.hi - self.lo)

    def from_unit(self, u):
        u = min(1.0, max(0.0, float(u)))
        if self.kind == "bool":
            return u >= 0.5
        if self.kind == "int":
            return int(round(self.lo + u * (self.hi - self.lo)))
        if self.kind == "logint":
            a, b = math.log(self.lo), math.log(self.hi)
            return int(round(math.exp(a + u * (b - a))))
        if self.kind == "logfloat":
            a, b = math.log(self.lo), math.log(self.hi)
            return round(math.exp(a + u * (b - a)), 4)
        return round(self.lo + u * (self.hi - self.lo), 4)


def pair_key(tag):
    return "pair_" + tag


def pool_pairs():
    """row_specs.POOL_PAIRS: [(host_layer, donor_layer, map_tag)] (imported from the gate's writer, not copied)."""
    if GATE_DIR not in sys.path:
        sys.path.insert(0, GATE_DIR)
    from row_specs import POOL_PAIRS
    return list(POOL_PAIRS)


def live_params():
    """The live keys in a fixed order: this order is the unit vector's."""
    ps = [
        Param("weight", "float", 0.0, 1.0, 0.1),
        Param("topk", "int", 1, 8, 1),
        Param("pool_ram_mib", "logint", 64, 4096, 512),
        Param("min_prob", "float", 0.0, 0.5, 0.0),
        Param("scale", "bool", 0, 1, False),
    ]
    for _h, _d, tag in pool_pairs():
        ps.append(Param(pair_key(tag), "bool", 0, 1, True, group="pairs"))
    # the demand gate (defaults of row_specs.GATE_DEFAULTS: on 2.5, off 1.5 -> gap fraction 0.4, ema 0.5, dwell 4, warm 8)
    ps += [
        Param("gate_enabled", "bool", 0, 1, True, group="gate"),
        Param("gate_on", "logfloat", 0.5, 6.0, 2.5, group="gate"),
        Param("gate_gap_frac", "float", 0.1, 0.9, 0.4, group="gate"),
        Param("gate_ema", "float", 0.05, 1.0, 0.5, group="gate"),
        Param("gate_dwell", "int", 0, 16, 4, group="gate"),
        Param("gate_warm", "int", 0, 32, 8, group="gate"),
    ]
    return ps


def gate_thresholds(phys):
    """(on, off, ema, dwell, warm) of the gate in the phys dict: off = on - gap, gap = gap_frac * on (so 0 < off < on)."""
    on = float(phys["gate_on"])
    off = on * (1.0 - float(phys["gate_gap_frac"]))
    return on, off, float(phys["gate_ema"]), int(phys["gate_dwell"]), int(phys["gate_warm"])


class SpecWriter:
    """spec_for(phys, name) -> path.  Writes the v3 pool spec through row_specs.pool_spec_v3 and reads it back with
    row_specs.parse_spec_v3 (the reference reader) before the path is returned."""

    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.params = live_params()
        self.by_name = {p.name: p for p in self.params}
        if GATE_DIR not in sys.path:
            sys.path.insert(0, GATE_DIR)
        import row_specs
        self.rs = row_specs

    def defaults_unit(self):
        return [p.to_unit(p.default) for p in self.params]

    def check_keys(self, phys):
        for k in phys:
            if k in PENDING_KEYS:
                raise PendingKey("%s: not listed in docs/qdh-proposals/donor_pool_notes.md yet; refused" % k)
            if k not in self.by_name:
                raise UnknownKey("%s: unknown key; refused" % k)
        missing = [k for k in self.by_name if k not in phys]
        if missing:
            raise InvalidSpec("missing keys: %s" % ", ".join(missing))

    def phys_from_unit(self, u):
        if len(u) != len(self.params):
            raise ValueError("unit vector has %d entries, the block has %d" % (len(u), len(self.params)))
        return {p.name: p.from_unit(x) for p, x in zip(self.params, u)}

    def unit_from_phys(self, phys):
        return [p.to_unit(phys[p.name]) for p in self.params]

    def active_pairs(self, phys):
        return [pr for pr in pool_pairs() if phys[pair_key(pr[2])]]

    def gate_value(self, phys):
        """The `gate` value of every pool row, or None when the gate is off (the row is always on)."""
        if not phys["gate_enabled"]:
            return None
        on, off, ema, dwell, warm = gate_thresholds(phys)
        try:
            return self.rs.gate_value("entropy", on=round(on, 4), off=round(off, 4), ema=ema, dwell=dwell, warm=warm)
        except ValueError as e:
            raise InvalidSpec("gate: %s" % e)

    def spec_text(self, phys):
        self.check_keys(phys)
        pairs = self.active_pairs(phys)
        if not pairs:
            raise InvalidSpec("no pair is active (a pool row needs a donor)")
        return self.rs.pool_spec_v3("outcome trainer trial", weight=round(float(phys["weight"]), 4),
                                    topk=int(phys["topk"]), pool_ram_mib=int(phys["pool_ram_mib"]),
                                    min_prob=round(float(phys["min_prob"]), 4), scale=bool(phys["scale"]), pairs=pairs,
                                    gate=self.gate_value(phys))

    def spec_for(self, phys, name):
        """Writes <out_dir>/<name>.spec and returns its path.  Raises PendingKey / UnknownKey / InvalidSpec."""
        text = self.spec_text(phys)
        n_active = len(self.active_pairs(phys))
        rows = self.rs.parse_spec_v3(text)
        if len(rows) != n_active:
            raise InvalidSpec("the spec has %d rows, %d pairs are active" % (len(rows), n_active))
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, name + ".spec")
        with open(path, "w") as f:
            f.write(text)
        return path
