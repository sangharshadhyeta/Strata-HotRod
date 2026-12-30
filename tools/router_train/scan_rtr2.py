"""Header-only scan of an RTR2 router trace: skips record bodies by their sizes (reads only headers and the token-id column of
prefill records).  Reports requests (n_prompt), prefill rows per request, which layers carry an ATTNW window, the token ids of each
request's prompt (for the text grouping), and counts of record kinds.  Mirrors trace_reader.iter_records for the kinds used here;
GRAD records (0xFFFA/0xFFFB) stop the scan with an error (not expected in these files)."""
import argparse, json, struct, sys
import numpy as np

MARK_TOK, MARK_REQ, MARK_PRE, MARK_MIX, MARK_ATT, MARK_GF, MARK_GL = 0xFFFF, 0xFFFE, 0xFFFD, 0xFFFC, 0xFFF9, 0xFFFA, 0xFFFB


def scan(path, H, want_tokens=True):
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    size = len(buf)
    assert bytes(buf[:4]) == b"RTR2", "not an RTR2 trace"
    off = 4
    kinds = {"decode": 0, "tokens": 0, "request": 0, "prefill": 0, "attnw": 0, "mixpart": 0}
    requests, cur = {}, None
    prefill_rows = {}          # request -> rows (sum of prefill n over layers / number of layers = prompt tokens)
    attn_layers = set()
    tokens = {}                # request -> int32 token ids of its first prefill block (layer with the lowest index)
    while off + 8 <= size:
        step, layer, nt, k = struct.unpack_from("<IHBB", buf, off)
        if layer == MARK_TOK:
            n = nt
            off += 8 + 4 * n; kinds["tokens"] += 1
        elif layer == MARK_REQ:
            n_prompt = struct.unpack_from("<I", buf, off + 8)[0]
            cur = step
            requests[cur] = n_prompt
            off += 12; kinds["request"] += 1
        elif layer == MARK_PRE:
            req, _, lay, n, kk, _ = struct.unpack_from("<IHHHBB", buf, off)
            rowdt = np.dtype([("pos", "<i4"), ("tok", "<i4"), ("x", "<u2", (H,)), ("ids", "<i2", (kk,))])
            body = off + 12
            if want_tokens:
                tk = np.frombuffer(buf, dtype=np.dtype([("pos", "<i4"), ("tok", "<i4")]), count=n, offset=body,
                                   ) if False else None
                rows = np.ndarray((n,), dtype=np.dtype([("pos", "<i4"), ("tok", "<i4"), ("skip", "V%d" % (rowdt.itemsize - 8))]),
                                  buffer=buf, offset=body)
                toks = rows["tok"].copy(); poss = rows["pos"].copy()
                if np.any(np.diff(poss) != 1):
                    raise ValueError("positions not consecutive: request %d layer %d" % (req, lay))
                if req not in tokens or lay < tokens[req][0]:
                    tokens[req] = (lay, toks)
            prefill_rows[req] = prefill_rows.get(req, 0) + n
            kinds["prefill"] += 1
            off = body + n * rowdt.itemsize
            # optional MIXPART and ATTNW right after
            if off + 12 <= size and struct.unpack_from("<H", buf, off + 4)[0] == MARK_MIX:
                nm = struct.unpack_from("<H", buf, off + 8)[0]
                off += 12 + nm * (8 + 2 * H); kinds["mixpart"] += 1
            if off + 12 <= size and struct.unpack_from("<H", buf, off + 4)[0] == MARK_ATT:
                na, mw = struct.unpack_from("<HH", buf, off + 8)
                off += 12 + na * (8 + 4 * mw); kinds["attnw"] += 1
                attn_layers.add(int(lay))
        elif layer in (MARK_GF, MARK_GL):
            raise ValueError("GRAD record at %d: not handled by this scanner" % off)
        else:
            off += 8 + nt * (2 * H + 2 * k); kinds["decode"] += 1
    return dict(kinds=kinds, requests=requests, prefill_rows=prefill_rows, attn_layers=sorted(attn_layers),
                tokens={int(r): (int(l), t) for r, (l, t) in tokens.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path"); ap.add_argument("--hidden", type=int, default=2048)
    a = ap.parse_args()
    r = scan(a.path, a.hidden)
    print("kinds", r["kinds"])
    print("requests", len(r["requests"]), "n_prompt sum", sum(r["requests"].values()))
    print("attention layers with ATTNW", r["attn_layers"])
    print("prefill rows (all layers) per request", dict(sorted(r["prefill_rows"].items())))
    print("prompt lengths (prefill rows / 40 layers):", sorted(set(v // 40 for v in r["prefill_rows"].values())))
    print("tokens recorded for", len(r["tokens"]), "requests")


if __name__ == "__main__":
    main()
