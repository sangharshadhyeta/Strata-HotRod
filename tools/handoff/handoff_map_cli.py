"""handoff_map_cli.py - the map conversion that strata-duo runs as a subprocess at a Qwen -> DeepSeek switch (include/strata/core/duo_handoff.hpp).

  python3 handoff_map_cli.py --qwen-slot QS.bin --ds-head HEAD.bin --head-len N --session-ids IDS.txt --out HYB.bin [--device auto] [--tail 256]
  python3 handoff_map_cli.py --print-ids --qwen-slot QS.bin --ids-out IDS.txt
  python3 handoff_map_cli.py --print-text --qwen-slot QS.bin --text-out TXT.txt

  --print-text: the Qwen session's own text (its token bytes, decoded), written to TXT.txt; the hand-off has the donor encode it.

  --print-ids: the Qwen session's own token ids (strsess.read_session, the slot's token list), comma separated, written to IDS.txt.
  The hand-back reads them to decide whether the forwarded Qwen request continues the saved session (duo_handoff.hpp handback_plan).

  QS.bin    the Qwen session file (its SAVE of the session slot).
  HEAD.bin  DeepSeek's kept head (SAVEKEPT; HEAD.meta beside it); its token count must be N (--head-len).
  IDS.txt   the DeepSeek token ids of the host session's text (the donor's encode of --print-text), comma separated.
  HYB.bin   written with HYB.meta: the slot DeepSeek ADOPTs.

Wraps handoff_map.make_hybrid (device: auto / cpu / cuda, or none for the original numpy arithmetic).  Prints one JSON line with the
conversion's stats.  Exit 0 on success; 1 on any failure (the message goes to stderr).
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import handoff_map as HM


def read_ids(path):
    with open(path) as f:
        txt = f.read()
    return [int(p) for p in txt.replace("\n", ",").replace(" ", ",").split(",") if p != ""]


def main(argv=None):
    ap = argparse.ArgumentParser(description="DeepSeek hybrid slot from a Qwen session (the hand-off map)")
    ap.add_argument("--print-ids", action="store_true")
    ap.add_argument("--print-text", action="store_true")
    ap.add_argument("--text-out")
    ap.add_argument("--qwen-slot", required=True)
    ap.add_argument("--ids-out")
    ap.add_argument("--ds-head")
    ap.add_argument("--head-len", type=int)
    ap.add_argument("--session-ids")
    ap.add_argument("--out")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tail", type=int, default=256)   # the tokens DeepSeek reads natively after the hybrid (relay_live.py's tail)
    a = ap.parse_args(argv)
    if a.print_ids:
        try:
            if not a.ids_out:
                raise ValueError("--print-ids needs --ids-out")
            ids = [int(x) for x in HM.strsess.read_session(a.qwen_slot, verify=False)["token_ids"].tolist()]
            if not ids:
                raise ValueError("the session %s holds no token ids" % a.qwen_slot)
            with open(a.ids_out, "w") as f:
                f.write(",".join(str(x) for x in ids) + "\n")
        except Exception as e:
            print("handoff_map_cli: %s: %s" % (type(e).__name__, e), file=sys.stderr)
            return 1
        print(json.dumps({"tokens": len(ids)}))
        return 0
    if a.print_text:
        try:
            if not a.text_out:
                raise ValueError("--print-text needs --text-out")
            ids = [int(x) for x in HM.strsess.read_session(a.qwen_slot, verify=False)["token_ids"].tolist()]
            if not ids:
                raise ValueError("the session %s holds no token ids" % a.qwen_slot)
            text = b"".join(HM.QV.bytes_of(ids)).decode("utf-8", errors="ignore")
            with open(a.text_out, "w", encoding="utf-8") as f:
                f.write(text)
        except Exception as e:
            print("handoff_map_cli: %s: %s" % (type(e).__name__, e), file=sys.stderr)
            return 1
        print(json.dumps({"chars": len(text)}))
        return 0
    if not (a.ds_head and a.head_len is not None and a.session_ids and a.out):
        print("handoff_map_cli: the map needs --ds-head, --head-len, --session-ids and --out", file=sys.stderr)
        return 1
    try:
        if not a.out.endswith(".bin"):
            raise ValueError("--out must end in .bin (its .meta goes beside it)")
        head_ids, _ = HM.read_meta_tokens(a.ds_head[:-4] + ".meta")
        if len(head_ids) != a.head_len:
            raise ValueError("the head slot holds %d tokens, the hand-off says %d" % (len(head_ids), a.head_len))
        session = read_ids(a.session_ids)
        if not session:
            raise ValueError("no session ids in %s" % a.session_ids)
        text = b"".join(HM.DV.bytes_of(session)).decode("utf-8", errors="ignore")
        device = None if a.device == "none" else a.device
        st = HM.make_hybrid(text, a.qwen_slot, a.ds_head, a.out, session, tail=a.tail, cache={}, write=True, safety=0, device=device)
    except Exception as e:   # any failure is the hand-off's failure: one line, exit 1
        print("handoff_map_cli: %s: %s" % (type(e).__name__, e), file=sys.stderr)
        return 1
    print(json.dumps({"P": st["P"], "P0": st["P0"], "head": st["head"], "mapped_rows": st["mapped_rows"], "secs": st["secs"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
