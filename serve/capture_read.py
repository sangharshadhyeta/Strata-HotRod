"""capture_read.py - reads the capture ring (serve/capture.py) for the idle trainer.

    from capture_read import iter_records, preference_pairs
    for rec in iter_records("/mnt/nvme/strata-data/capture", kinds={"A"}, fingerprint=fp):
        rec["meta"], rec["arrays"]["prompt"], rec["arrays"]["answer"]      # arrays: array('i') of token ids

A segment whose header is not ours (or another format version) raises ValueError, unless it is skipped with skip_bad=True.
A segment ends at its last whole record: a torn tail (a crash mid-write) is simply not read.  Read-only: nothing is changed.
"""
from __future__ import annotations

import os

try:
    from .capture_format import is_segment_name, read_header, read_records
except ImportError:          # run as a script or imported with serve/ on sys.path
    from capture_format import is_segment_name, read_header, read_records


def segment_paths(directory: str) -> list[str]:
    """The closed segment files of the ring (the server's seg- and the engine's eng-), oldest first by mtime."""
    found = []
    for name in os.listdir(directory):
        if is_segment_name(name):
            path = os.path.join(directory, name)
            try:
                found.append((os.stat(path).st_mtime, path))
            except OSError:
                continue
    return [p for _, p in sorted(found)]


def read_segment_header(path: str) -> dict:
    with open(path, "rb") as f:
        return read_header(f)


def iter_records(directory: str, kinds=None, fingerprint: str | None = None, skip_bad: bool = False):
    """Yields {"kind", "meta", "arrays", "segment"} for every whole record, oldest first.  `kinds`: e.g. {"A", "B"} (None: all);
    `fingerprint`: only segments written by that engine build and setting (the prompt cache's fingerprint)."""
    for path in segment_paths(directory):
        try:
            with open(path, "rb") as f:
                header = read_header(f)
                if fingerprint is not None and header.get("fingerprint") != fingerprint:
                    continue
                for kind, meta, arrays in read_records(f):
                    if kinds is not None and kind not in kinds:
                        continue
                    yield {"kind": kind, "meta": meta, "arrays": arrays, "segment": path}
        except ValueError:
            if not skip_bad:
                raise


def preference_pairs(directory: str, fingerprint: str | None = None) -> list[dict]:
    """B joined into preference pairs: {"chosen": id, "rejected": id, "conv", "t"} for each regenerate pair (a "kept" event names the
    answer kept and the one it replaced), and {"request": id, "chosen": bool, "t"} for each explicit preference as given."""
    pairs = []
    for rec in iter_records(directory, kinds={"B"}, fingerprint=fingerprint, skip_bad=True):
        meta = rec["meta"]
        if meta.get("type") == "kept":
            pairs.append({"chosen": meta["req"], "rejected": meta["over"], "conv": meta.get("conv"), "t": meta.get("t")})
        elif meta.get("type") == "explicit":
            pairs.append({"request": meta["req"], "chosen": meta["chosen"], "t": meta.get("t")})
    return pairs


def activation_summaries(directory: str, fingerprint: str | None = None, skip_bad: bool = False) -> list[dict]:
    """C records (SPEC-capture section C): the activation summaries, one per answer, oldest first.  Each is
    {"req", "t", "n" (the rows accumulated), "produced" (the answer's token count), "reply" (the per-reply id the answer's
     D records carry, None on records written before it), "every", "hidden", "layers": [ids],
     "sums": {layer: array('f') of hidden}, "counts": {layer: int}, "segment"}.  The anti-loop nudge's data path:
     activations on looping turns minus activations on normal turns (DESIGN-living-model 7.2)."""
    out = []
    for rec in iter_records(directory, kinds={"C"}, fingerprint=fingerprint, skip_bad=skip_bad):
        meta = rec["meta"]
        layers = meta.get("layers", [])
        hidden = meta.get("hidden", 0)
        sums, counts = rec["arrays"].get("sums"), rec["arrays"].get("counts")
        per = {layer: (sums[i * hidden:(i + 1) * hidden] if sums is not None and hidden else array.array("f"))
               for i, layer in enumerate(layers)}
        cnt = {layer: (int(counts[i]) if counts is not None and i < len(counts) else 0) for i, layer in enumerate(layers)}
        out.append({"req": meta.get("req"), "t": meta.get("t"), "n": meta.get("n", 0), "produced": meta.get("produced", 0),
                    "reply": meta.get("reply"),
                    "every": meta.get("every", 0), "hidden": hidden, "layers": layers, "sums": per, "counts": cnt,
                    "segment": rec["segment"]})
    return out


def donor_selections(directory: str, fingerprint: str | None = None, skip_bad: bool = False) -> list[dict]:
    """D2 records (QDH baby step 17/18): the donor's router picks on the same sampled rows as the D records, oldest first.
    Each is {"req", "t", "ord", "layer" (the donor's), "reply", "donor", "raw_ids", "raw_logits" (the donor's top-k in
    the donor's space), "mapped_ids", "mapped_logits" (the donor's selection in the host's expert space, tools/qdh/
    d2_map.py; None on records written before it), "mapped" (the mapping's meta, or None), "segment"}.  Join a record's
    reply's D records on (reply, ord) for the host's picks beside it (the engage signal's comparison, baby step 19)."""
    out = []
    for rec in iter_records(directory, kinds={"D2"}, fingerprint=fingerprint, skip_bad=skip_bad):
        meta, arrays = rec["meta"], rec["arrays"]
        out.append({"req": meta.get("req"), "t": meta.get("t"), "ord": meta.get("ord"), "layer": meta.get("layer"),
                    "reply": meta.get("reply"), "donor": meta.get("donor"),
                    "raw_ids": arrays.get("ids"), "raw_logits": arrays.get("logits"),
                    "mapped_ids": arrays.get("ids_map"), "mapped_logits": arrays.get("logits_map"),
                    "mapped": meta.get("mapped"), "segment": rec["segment"]})
    return out
