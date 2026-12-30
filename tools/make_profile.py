"""tools/make_profile.py - the expert-cache profile (`data/expert-profile.bin`): every (layer, expert) pair, ranked.

`--expert-cache auto` fills the VRAM slots it can afford with the profile's pairs in order, so the ranking decides
which experts start resident (the adaptive tier then swaps in what a conversation routes most).  A profile that
ranks fewer pairs than a card can hold caps the cache (issue #46: a 32 GB card stopped at 8,000 slots); this tool
writes one that ranks all 24,576.

The order: the base profile's ranking (default: the shipped data/expert-profile.bin), then the pairs your routing
traces used, most frequent first, then every pair still missing, interleaved across the layers.  The base is only
*appended to*, never reordered - and the shipped profile already ranks all 24,576 pairs, so with it a trace is a
no-op.  `--reorder` ranks the traces first and lets the base fill the rest, which is how a workload's trace decides
the top; `--no-base` drops the base entirely.

WATCH THE BASE: `take()` skips a pair it has already ranked, and the shipped base ranks all 24,576, so a plain
`--base` run cannot be moved by any trace - the output is the base again.  `--reorder` (traces first) or
`--no-base` is what makes a trace decide the top.  Which ordering is in use is not cosmetic: the layer-split cost
model reads this RANKING as if it were a frequency curve, and the coverage curve in src/program/generate.cpp
carries the measured hit rates that say how far off that goes (94.9% claimed against 69.2% measured at 5,805 pairs
held, on the IQ3_S 4-way rig).

    python tools/make_profile.py [TRACE ...] [--base data/expert-profile.bin | --no-base] [--reorder] [--out PATH]
                                 [--gguf MODEL.gguf] [--n-layer N] [--n-expert 256]
                                 (a pruned model: GSQ-RCO Coder keeps 256 of 512)

The model's shape (layers, experts per layer) is not in a routing trace: it comes from `--gguf` (any shard of the model;
its metadata), else from the header of `--base`; `--n-layer` / `--n-expert` override either.  A base of another shape
is refused.

A routing trace comes from a one-shot engine run with `--dump-routing FILE` (a prompt typical of your use; the
routed experts of every layer and position are written).  Point the model config's `--expert-profile` at the result.
"""
import argparse
import struct
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_reader import GGUFFile  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# Library defaults for callers that pass no shape (the shipped QFN profile's shape).  The entry points below never use them:
# they take the shape from --gguf, the base profile's header or the flags.
N_LAYER, N_EXPERT = 48, 512
MAGIC, VERSION = b"STRP", 1


def model_shape(gguf):
    """The MoE shape of a model from its GGUF metadata (the header only; any shard of the model's files).  The keys are read
    under the file's own architecture name (general.architecture), so nothing here depends on what the model is called.
    n_layer is block_count without the draft heads (nextn_predict_layers: those blocks are not model layers)."""
    md = GGUFFile(Path(gguf)).metadata
    if "general.architecture" not in md:
        raise SystemExit(f"{gguf}: no general.architecture in the metadata")
    arch = md["general.architecture"]

    def get(key, default=None):
        if default is None and f"{arch}.{key}" not in md:
            raise SystemExit(f"{gguf}: no {arch}.{key} in the metadata")
        return int(md.get(f"{arch}.{key}", default))

    return dict(n_layer=get("block_count") - get("nextn_predict_layers", 0), n_expert=get("expert_count"),
                n_used=get("expert_used_count"), n_embd=get("embedding_length"), expert_ff=get("expert_feed_forward_length"))


def profile_shape(path):
    """(n_layer, n_expert) from a profile's header."""
    blob = Path(path).read_bytes()
    if blob[:4] != MAGIC:
        raise SystemExit(f"{path}: not a Strata profile")
    _, nl, ne = struct.unpack_from("<3I", blob, 4)
    return nl, ne


def resolve_shape(gguf=None, base=None, n_layer=None, n_expert=None):
    """(n_layer, n_expert): from the GGUF's metadata, else from the header of `base` (None when there is no base); the explicit
    numbers, when given, override."""
    nl = ne = None
    if gguf:
        s = model_shape(gguf)
        nl, ne = s["n_layer"], s["n_expert"]
    elif base:
        nl, ne = profile_shape(base)
    if n_layer is not None:
        nl = n_layer
    if n_expert is not None:
        ne = n_expert
    if nl is None or ne is None:
        raise SystemExit("the model's shape is not known: give --gguf (or a --base profile, or --n-layer and --n-expert)")
    return nl, ne


def read_profile(path, n_expert=N_EXPERT, n_layer=N_LAYER):
    blob = Path(path).read_bytes()
    if blob[:4] != MAGIC:
        raise SystemExit(f"{path}: not a Strata profile")
    ver, nl, ne, slots, n = struct.unpack_from("<5I", blob, 4)
    if (nl, ne) != (n_layer, n_expert):
        raise SystemExit(f"{path}: {nl}x{ne}, not {n_layer}x{n_expert}")
    return [struct.unpack_from("<HH", blob, 24 + 4 * i) for i in range(n)]


def read_trace(path, n_expert=N_EXPERT, n_layer=N_LAYER):
    """(layer, k, k expert ids, k weights) records, as `--dump-routing` writes them."""
    blob = Path(path).read_bytes()
    off, freq = 0, defaultdict(int)
    while off + 8 <= len(blob):
        layer, k = struct.unpack_from("<ii", blob, off)
        off += 8
        for e in struct.unpack_from("<%di" % k, blob, off):
            if 0 <= layer < n_layer and 0 <= e < n_expert:
                freq[(layer, e)] += 1
        off += 8 * k                                    # the ids and the weights
    return freq


def write_profile(path, ranked, n_expert=N_EXPERT, n_layer=N_LAYER):
    if n_layer is None or n_expert is None:
        raise ValueError("write_profile: the layer and expert counts are needed (read them from the model with --gguf)")
    for layer, e in ranked:
        if not (0 <= layer < n_layer and 0 <= e < n_expert):
            raise ValueError(f"write_profile: pair ({layer}, {e}) is outside the model's {n_layer}x{n_expert}")
    table = [[-1] * n_expert for _ in range(n_layer)]
    for slot, (layer, e) in enumerate(ranked):
        table[layer][e] = slot
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<5I", VERSION, n_layer, n_expert, len(ranked), len(ranked)))
        for layer, e in ranked:
            f.write(struct.pack("<HH", layer, e))
        for layer in range(n_layer):
            f.write(struct.pack("<%di" % n_expert, *table[layer]))


def rank_profile(base_pairs, trace_freq, n_expert=N_EXPERT, no_base=False, reorder=False, n_layer=N_LAYER):
    """The ranked (layer, expert) list and the counts it was built from (`base`, `trace`, `fill`).

    Default: the base's order, then the traces' pairs most frequent first, then the fill.  With `reorder` (or
    `no_base`) the traces' pairs come first, so a base that already ranks every pair no longer hides them; the base
    (unless `no_base`) and then the fill follow.  A base is never reordered against itself - it only ever fills."""
    ranked, seen, counts = [], set(), defaultdict(int)

    def take(pairs, key):
        for p in pairs:
            p = (int(p[0]), int(p[1]))
            if p not in seen:
                seen.add(p)
                ranked.append(p)
                counts[key] += 1

    trace_pairs = [p for p, _ in sorted(trace_freq.items(), key=lambda kv: (-kv[1], kv[0]))]
    if no_base or reorder:
        take(trace_pairs, "trace")
    if not no_base:
        take(base_pairs, "base")
    if not (no_base or reorder):
        take(trace_pairs, "trace")
    take(((layer, e) for e in range(n_expert) for layer in range(n_layer)), "fill")
    return ranked, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traces", nargs="*", help="routing traces from --dump-routing")
    ap.add_argument("--base", default=str(ROOT / "data" / "expert-profile.bin"), help="ranking to keep first")
    ap.add_argument("--no-base", action="store_true", help="rank by the traces only")
    ap.add_argument("--reorder", action="store_true",
                    help="rank the traces' pairs before the base's (the base, then the fill, follow); needed with a "
                         "base that already ranks every pair, where --base alone cannot change the order")
    ap.add_argument("--out", default=str(ROOT / "data" / "expert-profile.bin"))
    ap.add_argument("--gguf", help="the model's GGUF (any shard): its metadata gives the layer and expert counts")
    ap.add_argument("--n-layer", type=int, help="MoE layers (default: from --gguf, else from the base profile's header)")
    ap.add_argument("--n-expert", type=int, help="experts per layer (default: from --gguf, else from the base profile's header)")
    a = ap.parse_args()

    nl, ne = resolve_shape(a.gguf, None if a.no_base else a.base, a.n_layer, a.n_expert)
    freq = defaultdict(int)
    for t in a.traces:
        for p, c in read_trace(t, ne, nl).items():
            freq[p] += c
    base_pairs = [] if a.no_base else read_profile(a.base, ne, nl)
    ranked, counts = rank_profile(base_pairs, freq, ne, no_base=a.no_base, reorder=a.reorder, n_layer=nl)
    write_profile(a.out, ranked, ne, nl)
    assert read_profile(a.out, ne, nl) == ranked, "the profile did not survive the round trip"
    print(f"wrote {a.out}: {len(ranked)} ranked pairs ({counts['base']} from the base, {counts['trace']} from the "
          f"traces, {counts['fill']} filled in)")


if __name__ == "__main__":
    main()
