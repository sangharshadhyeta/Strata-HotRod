"""Synthetic test for tools/router_grad/standin_inventory.py: a sample file written with the byte layout of
src/core/subfit_samples.cpp (16-byte header, tag 1 = stand-in, tag 2 = probe, bf16 bodies), read back by the inventory and
compared with the counts from a brute-force loop over the records that were written.

Run (2 GB cap, CPU only):
  CUDA_VISIBLE_DEVICES="" systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 /usr/bin/python3 -I tools/router_grad/test_standin_inventory.py
"""
import os
import random
import struct
import sys
import tempfile
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import standin_inventory as inv  # noqa: E402

N_EMBD, N_LAYERS = 6, 5


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (("  " + detail) if detail else ""))
    return bool(cond)


def write_file(path, events, rng):
    """events: list of ('s', layer, e, s, rank) or ('p', layer, e, rank); bodies are random bf16 words (not decoded here)."""
    with open(path, "wb") as f:
        f.write(struct.pack("<IIII", inv.MAGIC, N_EMBD, N_LAYERS, 1))
        for ev in events:
            if ev[0] == "s":
                _, layer, e, s, rank = ev
                f.write(bytes([1]) + struct.pack("<HHHB", layer, e, s, rank))
                f.write(bytes(rng.getrandbits(8) for _ in range(6 * N_EMBD)))
            else:
                _, layer, e, rank = ev
                f.write(bytes([2]) + struct.pack("<HHB", layer, e, rank) + struct.pack("<f", 0.07))
                f.write(bytes(rng.getrandbits(8) for _ in range(4 * N_EMBD)))


def main():
    rng = random.Random(7)
    events = []
    for _ in range(300):
        if rng.random() < 0.8:
            events.append(("s", rng.choice([0, 1, 2, 4, 14]), rng.randrange(256), rng.randrange(256), rng.randrange(2, 10)))
        else:
            events.append(("p", rng.choice([0, 1, 47]), rng.randrange(256), rng.randrange(0, 12)))
    # brute force reference
    ref_tags = Counter(ev[0] for ev in events)
    ref_layers = Counter(ev[1] for ev in events if ev[0] == "s")
    ref_ranks = Counter(ev[4] for ev in events if ev[0] == "s")
    ref_probe_layers = Counter(ev[1] for ev in events if ev[0] == "p")

    ok = True
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "subfit-samples-test.bin")
        write_file(path, events, rng)
        got = inv.inventory(path)
        ok &= check("header read as written", got.get("n_embd") == N_EMBD and got.get("n_layers") == N_LAYERS and got.get("magic_ok"))
        ok &= check("not truncated", got.get("truncated") is False)
        ok &= check("record counts by tag", got["records_by_tag"] == {"1": ref_tags["s"], "2": ref_tags["p"]},
                    str(got["records_by_tag"]))
        ok &= check("stand-in layers", got["stand_in_layers"] == {str(k): v for k, v in sorted(ref_layers.items())})
        ok &= check("stand-in ranks", got["stand_in_ranks"] == {str(k): v for k, v in sorted(ref_ranks.items())})
        ok &= check("probe layers", got["probe_layers"] == {str(k): v for k, v in sorted(ref_probe_layers.items())})
        ok &= check("sha1 matches hashlib", got["sha1"] == inv.sha1_of(path))

        # a cut file must be reported as truncated, not counted as complete
        cut = os.path.join(d, "cut.bin")
        with open(path, "rb") as f:
            data = f.read()
        with open(cut, "wb") as f:
            f.write(data[: len(data) - 5])
        got_cut = inv.inventory(cut)
        ok &= check("cut file flagged truncated", got_cut.get("truncated") is True)

        # a file of another format is refused
        bad = os.path.join(d, "bad.bin")
        with open(bad, "wb") as f:
            f.write(struct.pack("<IIII", 12345, N_EMBD, N_LAYERS, 1))
        ok &= check("foreign magic refused", "error" in inv.inventory(bad))

    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
