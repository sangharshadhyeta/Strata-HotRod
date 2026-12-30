"""Reader for the STRATA_ROUTER_TRACE file.  Two formats, one reader:

RTR1 (decode only): u32 'RTR1', then decode records  u32 step | u16 layer | u8 n_tok | u8 k | per token: u16[2560] bf16 input, i16[k] ids.
Token records (both formats): u32 0 | u16 0xFFFF | u8 n_tok | u8 0 | i32[n_tok] token ids, written as each decode window is launched; they are
paired with the windows in order (a pair whose row counts differ is left without tokens: `tok` -1).

RTR2 (engine with STRATA_ROUTER_TRACE_PREFILL=1): u32 'RTR2', then the same records and two more kinds, all with a 12-byte header:
  request  u32 request | u16 0xFFFE | u16 0 | u32 n_prompt          (written at the start of each prompt; decode windows after it belong to it)
  prefill  u32 request | u16 0xFFFD | u16 layer | u16 n_tok | u8 k | u8 0, then per sampled prompt token:
           i32 pos (absolute position in the conversation) | i32 token id | u16[2560] bf16 router input | i16[k] ids (the router's own top-k)
  mixpart  (STRATA_ROUTER_TRACE_MIXPART=1) u32 request | u16 0xFFFC | u16 layer | u16 n_tok | u8 0 | u8 0, then per token:
           i32 pos | i32 token id | u16[2560] bf16: the mixing half's part of that router input.  Written right after its prefill record;
           iter_records attaches it to that record as the key "xmix" (absent when there is none, and in every file written without the switch).
           A mixpart record that does not follow its prefill record is skipped by size.
  attnw    (STRATA_ROUTER_TRACE_ATTNW=M, measurement) marker 0xFFF9: u32 request | u16 0xFFF9 | u16 layer | u16 n_tok | u16 M (the window),
           then per token: i32 pos | i32 token id | f32[M]: the head-mean attention probability of that token over the positions
           pos - M + 1 .. pos, oldest first (the window includes pos; zero before position 0 and where the position is not in the attended
           set; the probabilities are normalised over the attended set).  Written right after its prefill record (and its mixpart record);
           iter_records attaches it as the key "attnw" (float32 [n_tok, M]) when it follows that record with the same rows.  Otherwise it is
           skipped by size (12 + n_tok * (8 + 4 M) bytes).  Files written without the switch have none.
  STRATA_ROUTER_TRACE_GRAD=1 (the last layer only; the GRAD records have their own sizes, read from their headers, not H):
  grad header (both kinds, 20 bytes): u32 request | u16 marker | u16 layer | u16 n_tok | u8 k | u8 0 | u16 n_expert | u16 n_embd | u16 hc | u16 0
           (gradf: n_expert 0, k 0).  Sections follow, each whole, n = n_tok, all f32 little-endian unless said:
  gradl    marker 0xFFFB, all n rows of the chunk: i32 pos | i32 tok per row, then logits[n][n_expert] (the router GEMM's output, before any
           loop or stand-in change) | ids i32[n][k] (the route's picks) | w[n][k] (the route's weights, as the combine reads them) |
           y[n][k][n_embd] (the Dm row each (t, j) slot reads, times its row scale when the path has one) | sh[n][n_embd] (the shared
           expert's output, before its gate) | sg[n] (the shared gate's pre-sigmoid scalar) | inj[n][hc] (the inject the write read).
           Written after the layer's prefill record (and its mixpart record).  When the record directly follows a prefill record of the same
           request and layer, and that record's rows are among its rows, it is attached as the key "grad" (a dict: n_tok, k, n_expert, n_embd,
           hc, pos, tok, logits, ids, w, y, sh, sg, inj); otherwise it is yielded as kind "gradl".
  gradf    marker 0xFFFA, after the last layer's write of the chunk: i32 pos | i32 tok per row, then R[n][hc][n_embd]: the residual after the
           last layer (the input of the final read; a control vector is included).  Yielded as kind "gradf".
           The target of row t is the token of row t + 1; the last row's target is the first token of the next chunk (the next gradf).
           With want_x False the GRAD records are skipped by size, as the mixpart ones are not.
"""
import struct, sys
from pathlib import Path
import numpy as np

H = 2560     # Qwen3.8's width: the old default of the callers written before the width became an argument; they pass hidden=H
MARK_TOKENS, MARK_REQUEST, MARK_PREFILL, MARK_MIXPART = 0xFFFF, 0xFFFE, 0xFFFD, 0xFFFC
MARK_GRADF, MARK_GRADL = 0xFFFA, 0xFFFB
MARK_ATTNW = 0xFFF9
GRAD_HDR = 20                                   # 12 bytes (request, marker, layer, n_tok, k, 0) + 8 bytes (n_expert, n_embd, hc, 0)
F32, I32 = np.dtype("<f4"), np.dtype("<i4")


def _is_rtr2(buf):
    magic = bytes(buf[:4])
    if magic not in (b"RTR1", b"RTR2"):
        raise ValueError("bad magic %r: not a router trace" % magic)
    return magic == b"RTR2"


def _mixpart_at(buf, off, size, req, lay, n, hidden, want_x):
    """The MIXPART record at `off`, when it is the one of this prefill record (same request, layer and row count).  Returns
    (end offset, xmix uint16 [n, hidden] or None, pos, tok), or None when there is none (or it is cut off)."""
    if off + 12 > size:
        return None
    mreq, mark, mlay, mn, _, _ = struct.unpack_from("<IHHHBB", buf, off)
    if mark != MARK_MIXPART or mreq != req or mlay != lay or mn != n:
        return None
    dt = np.dtype([("pos", "<i4"), ("tok", "<i4"), ("x", "<u2", (hidden,))])
    end = off + 12 + n * dt.itemsize
    if end > size:
        return None
    rows = np.frombuffer(buf[off + 12:end].tobytes(), dtype=dt)
    return end, (rows["x"].copy() if want_x else None), rows["pos"].copy(), rows["tok"].copy()


def _attnw_at(buf, off, size, req, lay, n, want_x):
    """The ATTNW record at `off`, when it is the one of this prefill record (same request, layer and row count).  Returns
    (end offset, attnw float32 [n, M] or None, pos, tok), or None when there is none (or it is cut off)."""
    if off + 12 > size:
        return None
    mreq, mark, mlay, mn, mw = struct.unpack_from("<IHHHH", buf, off)
    if mark != MARK_ATTNW or mreq != req or mlay != lay or mn != n or mw < 1:
        return None
    dt = np.dtype([("pos", "<i4"), ("tok", "<i4"), ("w", "<f4", (mw,))])
    end = off + 12 + n * dt.itemsize
    if end > size:
        return None
    rows = np.frombuffer(buf[off + 12:end].tobytes(), dtype=dt)
    return end, (rows["w"].copy() if want_x else None), rows["pos"].copy(), rows["tok"].copy()


def _grad_spec(mark, n, k, ne, nd, hc):
    """The sections of a GRAD record after its header, as (name, dtype, shape)."""
    pt = np.dtype([("pos", I32), ("tok", I32)])
    if mark == MARK_GRADL:
        return [("pt", pt, (n,)), ("logits", F32, (n, ne)), ("ids", I32, (n, k)), ("w", F32, (n, k)),
                ("y", F32, (n, k, nd)), ("sh", F32, (n, nd)), ("sg", F32, (n,)), ("inj", F32, (n, hc))]
    return [("pt", pt, (n,)), ("R", F32, (n, hc, nd))]


def _grad_at(buf, off, size, want):
    """The GRAD record (gradl or gradf, by its marker) at `off`: (end offset, (request, layer), body) where body is a dict of its sections
    (None when not wanted), or None when the record is cut off by the end of the file."""
    if off + GRAD_HDR > size:
        return None
    req, mark, lay, n, k, _ = struct.unpack_from("<IHHHBB", buf, off)
    ne, nd, hc, _ = struct.unpack_from("<HHHH", buf, off + 12)
    spec = _grad_spec(mark, n, k, ne, nd, hc)
    total = GRAD_HDR + sum(dt.itemsize * int(np.prod(shape)) for _, dt, shape in spec)
    if off + total > size:
        return None
    if not want:
        return off + total, (req, lay), None
    p, body = off + GRAD_HDR, {}
    for name, dt, shape in spec:
        cnt = dt.itemsize * int(np.prod(shape))
        body[name] = np.frombuffer(buf[p:p + cnt].tobytes(), dtype=dt).reshape(shape).copy()
        p += cnt
    pt = body.pop("pt")
    body.update(n_tok=n, k=k, n_expert=ne, n_embd=nd, hc=hc, pos=pt["pos"].copy(), tok=pt["tok"].copy())
    return off + total, (req, lay), body


def _grad_rows_match(pos, tok, gpos, gtok):
    """True when every row of a prefill record (pos, tok) is a row of the gradl record (gpos, gtok) with the same token."""
    where = {int(p): i for i, p in enumerate(gpos.tolist())}
    return all(int(p) in where and int(gtok[where[int(p)]]) == int(t) for p, t in zip(pos.tolist(), tok.tolist()))


def _need_width(path, hidden):
    """The trace records no width, so every reader needs the model's hidden size (n_embd, <arch>.embedding_length in its GGUF)."""
    if hidden is None:
        raise ValueError("%s: the trace does not record the model's hidden width; pass hidden= (n_embd, <arch>.embedding_length "
                         "from the model's GGUF header)" % path)
    if not (isinstance(hidden, int) and hidden > 0):
        raise ValueError("%s: hidden= must be a positive integer, not %r" % (path, hidden))


def iter_records(path, want_x=True, hidden=None):
    """Yields one dict per record, in file order.  kind is 'decode', 'tokens', 'request' or 'prefill'; `request` is the number of the request the
    record belongs to (0 before the first request record, and always 0 in an RTR1 file).  `hidden` is the model's hidden size (n_embd),
    required: the trace does not record it, and a call without it is refused.
      decode:  step, layer, n_tok, k, ids int16 [n_tok, k], x uint16 [n_tok, H] (None when want_x is False)
      tokens:  tok int32 [n_tok]
      request: n_prompt
      prefill: layer, n_tok, k, pos int32 [n_tok], tok int32 [n_tok], ids int16 [n_tok, k], x uint16 [n_tok, H] (None when want_x is False)
              plus xmix uint16 [n_tok, H] when a MIXPART record follows it, and attnw float32 [n_tok, M] when an ATTNW record follows
              it (with want_x; the keys are absent otherwise)
    A record cut off by the end of a still-growing file ends the iteration."""
    _need_width(path, hidden)
    return _iter_records(path, want_x, hidden)


def _iter_records(path, want_x, hidden):
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    rtr2 = _is_rtr2(buf)
    size, off, request = len(buf), 4, 0
    while off + 8 <= size:
        step, layer, nt, k = struct.unpack_from("<IHBB", buf, off)
        if layer == MARK_TOKENS:
            if off + 8 + nt * 4 > size:
                return
            tok = np.frombuffer(buf[off + 8:off + 8 + nt * 4].tobytes(), dtype=np.int32).copy()
            yield dict(kind="tokens", request=request, tok=tok)
            off += 8 + nt * 4
        elif layer == MARK_REQUEST and rtr2:
            if off + 12 > size:
                return
            request = step
            yield dict(kind="request", request=request, n_prompt=struct.unpack_from("<I", buf, off + 8)[0])
            off += 12
        elif layer == MARK_PREFILL and rtr2:
            req, _, lay, n, kk, _ = struct.unpack_from("<IHHHBB", buf, off)
            dt = np.dtype([("pos", "<i4"), ("tok", "<i4"), ("x", "<u2", (hidden,)), ("ids", "<i2", (kk,))])
            if off + 12 + n * dt.itemsize > size:
                return
            rows = np.frombuffer(buf[off + 12:off + 12 + n * dt.itemsize].tobytes(), dtype=dt)
            rec = dict(kind="prefill", request=req, layer=lay, n_tok=n, k=kk, pos=rows["pos"].copy(), tok=rows["tok"].copy(),
                       ids=rows["ids"].copy(), x=rows["x"].copy() if want_x else None)
            off += 12 + n * dt.itemsize
            mp = _mixpart_at(buf, off, size, req, lay, n, hidden, want_x)
            if mp is not None:
                off, xmix, mpos, mtok = mp
                if want_x and np.array_equal(mpos, rec["pos"]) and np.array_equal(mtok, rec["tok"]):
                    rec["xmix"] = xmix
            at = _attnw_at(buf, off, size, req, lay, n, want_x)   # an ATTNW record right after (and after its mixpart record, if any)
            if at is not None:
                off, attnw, apos, atok = at
                if want_x and np.array_equal(apos, rec["pos"]) and np.array_equal(atok, rec["tok"]):
                    rec["attnw"] = attnw
            if want_x and rtr2 and off + 12 <= size and struct.unpack_from("<H", buf, off + 4)[0] == MARK_GRADL:
                got = _grad_at(buf, off, size, True)     # a gradl record of this layer and request, right after the prefill (and mixpart) record
                if got is not None and got[1] == (req, lay) and _grad_rows_match(rec["pos"], rec["tok"], got[2]["pos"], got[2]["tok"]):
                    off, _, rec["grad"] = got
            yield rec
        elif layer == MARK_MIXPART and rtr2:            # not directly after its prefill record: skipped by size
            if off + 12 > size:
                return
            n = struct.unpack_from("<H", buf, off + 8)[0]
            if off + 12 + n * (8 + 2 * hidden) > size:
                return
            off += 12 + n * (8 + 2 * hidden)
        elif layer == MARK_ATTNW and rtr2:              # not directly after its prefill record: skipped by size
            if off + 12 > size:
                return
            n, mw = struct.unpack_from("<HH", buf, off + 8)
            if off + 12 + n * (8 + 4 * mw) > size:
                return
            off += 12 + n * (8 + 4 * mw)
        elif layer in (MARK_GRADL, MARK_GRADF) and rtr2:   # a gradl or gradf record not attached to a prefill record: a record of its own
            got = _grad_at(buf, off, size, want_x)
            if got is None:
                return                                   # cut by the end of a still-growing file
            off, (req, lay), body = got
            if body is not None:
                yield dict(kind="gradl" if layer == MARK_GRADL else "gradf", request=req, layer=lay, **body)
        else:
            dt = np.dtype([("x", "<u2", (hidden,)), ("ids", "<i2", (k,))])
            if off + 8 + nt * dt.itemsize > size:
                return                                  # a record cut by the end of a still-growing file
            rows = np.frombuffer(buf[off + 8:off + 8 + nt * dt.itemsize].tobytes(), dtype=dt)
            yield dict(kind="decode", request=request, step=step, layer=layer, n_tok=nt, k=k, ids=rows["ids"].copy(),
                       x=rows["x"].copy() if want_x else None)
            off += 8 + nt * dt.itemsize


def read_trace(path, max_records=None, step_mod=1, want_x=True, hidden=None):
    """Returns dict of arrays over TOKEN ROWS of the decode records: step, layer, pos (token index in its window), nt (window size), x (bf16 as uint16
    [n, hidden]), ids int16 [n, k], tok int32 (the row's token id, -1 when the trace has no token records or the pairing failed); also tok_paired /
    tok_mismatch (windows).  Prefill and request records are skipped (see iter_records).  `hidden` is required (see iter_records).
    want_x=False leaves x empty (the inputs are most of the file; tools that need only the routing skip them)."""
    _need_width(path, hidden)
    steps, layers, pos, nts, xs, ids = [], [], [], [], [], []
    pending, step_tok = [], {}                      # token records not yet paired; step -> that window's token ids
    paired = mismatch = 0
    n_rec = 0
    for r in iter_records(path, want_x=want_x, hidden=hidden):
        if r["kind"] == "tokens":
            pending.append(r["tok"])
            continue
        if r["kind"] != "decode":
            continue
        step, layer, nt = r["step"], r["layer"], r["n_tok"]
        if layer == 0 and pending:                  # a new window: the oldest launch not yet paired is this one
            toks = pending.pop(0)
            if len(toks) == nt:
                step_tok[step] = toks
                paired += 1
            else:
                mismatch += 1
        if step % step_mod != 0:                    # keep one decode window in step_mod: all 48 layers of a kept step stay together
            continue
        ids.append(r["ids"])
        if want_x:
            xs.append(r["x"])
        steps.extend([step] * nt); layers.extend([layer] * nt); pos.extend(range(nt)); nts.extend([nt] * nt)
        n_rec += 1
        if max_records and n_rec >= max_records:
            break
    tok = np.array([int(step_tok[s][p]) if s in step_tok else -1 for s, p in zip(steps, pos)], np.int32)
    return dict(step=np.array(steps, np.uint32), layer=np.array(layers, np.uint16), pos=np.array(pos, np.uint8), nt=np.array(nts, np.uint8),
                x=np.concatenate(xs) if xs else np.zeros((0, hidden), np.uint16), ids=np.concatenate(ids) if ids else np.zeros((0, 10), np.int16),
                records=n_rec, tok=tok, tok_paired=paired, tok_mismatch=mismatch)


def bf16_to_f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


if __name__ == "__main__":
    # usage: trace_reader.py TRACE [MODEL.gguf]: with the GGUF the width, layer count and k come from its metadata; without it, QFN's
    shape = None
    if len(sys.argv) > 2:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import make_profile
        shape = make_profile.model_shape(sys.argv[2])
    hidden = shape["n_embd"] if shape else H
    n_layer = shape["n_layer"] if shape else 48
    n_used = shape["n_used"] if shape else 10
    d = read_trace(sys.argv[1], hidden=hidden)
    print("records", d["records"], "token rows", len(d["layer"]), "| steps", len(set(d["step"].tolist())))
    ls = np.bincount(d["layer"], minlength=n_layer)
    print("layers seen:", int((ls > 0).sum()), "of %d; rows per layer min/max" % n_layer, int(ls.min()), int(ls.max()))
    print("token records: %d windows paired, %d with a different row count" % (d["tok_paired"], d["tok_mismatch"]))
    print("window sizes:", {int(k): int(v) for k, v in zip(*np.unique(d["nt"], return_counts=True))})
    ids = d["ids"]
    print("ids range", int(ids.min()), int(ids.max()), "| distinct per row (%d expected):" % n_used, int(np.mean([len(set(r.tolist())) for r in ids[:2000]])))
    x = bf16_to_f32(d["x"][:2000])
    print("x finite:", bool(np.isfinite(x).all()), "| mean |x| %.3f, max |x| %.1f" % (np.abs(x).mean(), np.abs(x).max()))
    kinds = {}
    prefill_rows = {}
    for r in iter_records(sys.argv[1], want_x=False, hidden=hidden):
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        if r["kind"] == "prefill":
            prefill_rows[r["request"]] = prefill_rows.get(r["request"], 0) + r["n_tok"]
    print("records by kind:", kinds)
    if prefill_rows:
        print("prefill token rows (layer records) per request:", prefill_rows)
