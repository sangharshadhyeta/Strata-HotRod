"""Equality test for the device path of handoff_map.make_hybrid.

Runs the original numpy path (device=None) and the torch device path (--device, default cpu) on one recorded
session, then compares every intermediate tensor (F, X, Y per source layer, FP4 bytes per layer) and the final
.bin / .meta bytes.  Also checks the quant and unrope kernels alone on random data.

  python3 test_handoff_device.py                 # CPU torch path: must be byte-identical
  python3 test_handoff_device.py --device cuda   # GPU run (not done by the agent): prints the differences, no pass/fail
"""
import argparse, json, os, sys, tempfile, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import handoff_map as HM, strsess, ds4slot, build_hybrid as BH

REC = os.environ.get("HANDOFF_REC", "/mnt/nvme/strata-data/transfer")
QS = os.path.join(REC, "relay_slots_q", "qs_938164_1.bin")          # recorded Qwen session (4921 tokens)
HEAD = os.path.join(REC, "relay_slots_d", "head_d083.bin")          # recorded DeepSeek head slot
HYB = os.path.join(REC, "relay_slots_d", "hyb_938164_1.meta")       # earlier hand-off: its token list gives the prefix ids and text

def fixture():
    head_ids, _ = HM.read_meta_tokens(HEAD[:-4] + ".meta")
    toks, _ = HM.read_meta_tokens(HYB)
    H = len(head_ids); assert np.array_equal(toks[:H], head_ids), "head ids of the recorded hand-off differ"
    prefix_ids = toks[H:].tolist()
    dpz = HM.DV.bytes_of(toks.tolist()); allb = b"".join(dpz); text = allb[len(b"".join(dpz[:H])):].decode("utf-8", errors="ignore")
    return text, prefix_ids

def run(device, outdir, tag, reps=1):
    tr = {}; cache = {}; res = None
    for i in range(reps):
        tr = {}; cache = {}
        res = HM.make_hybrid(TEXT, QS, HEAD, os.path.join(outdir, "%s.bin" % tag), PREFIX, tail=256, cache=cache, write=True, safety=0, device=device, trace=tr)
    return res, tr

def cmp(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return {"shape_equal": a.shape == b.shape, "bitwise_equal": bool(a.shape == b.shape and np.array_equal(a.view(np.uint32) if a.dtype == np.float32 else a, b.view(np.uint32) if b.dtype == np.float32 else b)),
            "max_abs_diff": float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0, "n": int(a.size)}

def kernel_checks(device):
    rng = np.random.default_rng(1)
    dev = HM.resolve_device(device); out = {}
    x = rng.standard_normal((300, 512)).astype(np.float32) * np.float32(3.0)
    x[0] = 0; x[1, :16] = 1e-9; x[2] = 448.0 * 1.3; x[3, :] = np.float32(0.25); x[4, :] = np.float32(0.75)
    x[5] = np.linspace(-7, 7, 512).astype(np.float32)
    ref = ds4slot.quant_fp4_rows(x)
    tab = torch.from_numpy(ds4slot._e4m3_pos_table().copy()).to(dev)
    got = HM.quant_fp4_dev(torch.from_numpy(x).to(dev), tab).cpu().numpy()
    out["quant_fp4_bytes_equal"] = bool(np.array_equal(ref, got)); out["quant_fp4_mismatch_bytes"] = int((ref != got).sum())
    K = rng.standard_normal((50, 2, 256)).astype(np.float32); pos = rng.integers(0, 5000, 50).astype(np.int64)
    refk = strsess.unrope_keys(K, pos)
    c, s = strsess.rope_tables(pos)
    gotk = HM.unrope_dev(torch.from_numpy(K).to(dev), torch.from_numpy(c).to(dev), torch.from_numpy(s).to(dev)).cpu().numpy()
    out["unrope_bitwise_equal"] = bool(np.array_equal(refk.view(np.uint32), gotk.view(np.uint32))); out["unrope_max_abs"] = float(np.max(np.abs(refk - gotk)))
    return out

def main():
    global TEXT, PREFIX
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cpu"); ap.add_argument("--out", default=os.path.join(HERE, "out")); ap.add_argument("--reps", type=int, default=2)
    args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    TEXT, PREFIX = fixture()
    report = {"device": args.device, "torch": torch.__version__, "cuda_available": torch.cuda.is_available(), "prefix_tokens": len(PREFIX), "text_chars": len(TEXT)}
    report["kernels"] = kernel_checks(args.device)
    res_a, tr_a = run(None, args.out, "numpy")
    res_b, tr_b = run(args.device, args.out, "device", reps=args.reps)
    report["secs_numpy_path"] = res_a["secs"]; report["secs_device_path_last_rep"] = res_b["secs"]
    report["P0"] = res_a["P0"]; report["mapped_rows"] = res_a["mapped_rows"]
    cmp_out = {"out_bin": None, "out_meta": None}
    ba = open(os.path.join(args.out, "numpy.bin"), "rb").read(); bb = open(os.path.join(args.out, "device.bin"), "rb").read()
    cmp_out["out_bin"] = {"bytes_equal": ba == bb, "size": len(ba)}
    ma = open(os.path.join(args.out, "numpy.meta"), "rb").read(); mb = open(os.path.join(args.out, "device.meta"), "rb").read()
    cmp_out["out_meta"] = {"bytes_equal": ma == mb, "size": len(ma)}
    report["final"] = cmp_out
    per = {}
    for k in ("F", "X", "Y"):
        for l in tr_a.get(k, {}):
            per["%s[%s]" % (k, l)] = cmp(tr_a[k][l], tr_b[k][l])
    for l in tr_a.get("fp4", {}):
        ea, eb = tr_a["fp4"][l], tr_b["fp4"][l]
        per["fp4[%s]" % l] = {"bytes_equal": ea == eb, "n_bytes": len(ea), "differing_bytes": int(sum(x != y for x, y in zip(ea, eb)))}
    report["per_tensor"] = per
    exact = report["final"]["out_bin"]["bytes_equal"] and report["final"]["out_meta"]["bytes_equal"] and all(v.get("bitwise_equal", v.get("bytes_equal", False)) for v in per.values()) and all(v for k, v in report["kernels"].items() if k.endswith("equal"))
    report["all_exact"] = bool(exact)
    print(json.dumps(report, indent=1, default=str))
    if args.device == "cpu": sys.exit(0 if exact else 1)
    sys.exit(0)

if __name__ == "__main__":
    main()
