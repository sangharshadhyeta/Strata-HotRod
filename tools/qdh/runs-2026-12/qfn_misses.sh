#!/bin/bash
# QFN (Qwen3.8 Flash-Next, UD-Q4_K_XL, the full serving config of make_qfn_full_cfg.py on the Strata-q4 build) on the questions
# the Qwen4 35B got wrong or did not finish (list: the table in the 16 Dec report; sources read from the 35B runs' own q.jsonl files,
# d001 from the RCO discovery file). Same settings as unbounded_ask.py: temperature 0, thinking recorded, 262144 context,
# 600 s wall clock per question, max_tokens 200000 (no answer-room cut, no thinking budget: checked in cfg_check.txt).
#
# Usage: qfn_misses.sh        (takes the 8095 lock, stops 8095, starts QFN, asks, stops QFN, restores 8095 as l0_select.sh does)
# Output: /mnt/nvme/strata-data/qdh/qfn_misses/  (refused when res_qfn.json exists: nothing is overwritten)
#   q.jsonl (the 9 questions with their keys), res_qfn.json (reader format), res_qfn_<id>.reasoning.txt / .content.txt,
#   summary.txt (verdict per question: OK / WRONG / NO ANSWER, with completion tokens and wall time), progress.txt, cfg_check.txt,
#   ask_qfn.log, engine_qfn.txt, stop_8095.txt, restore.txt, live_hashes_before.txt / live_hashes_after.txt, learned_qfn/ (copy of
#   the QFN expert profile; the config points at this copy), prompt_cache_qfn/ (empty at start; the test cache, not the live one).
#
# Worst case after the lock is taken: server start up to 1500 s, 9 questions x (600 s limit + 120 s engine end wait) = 6480 s,
# restore start up to 900 s, two server stops up to 60 s each: 9000 s = 2.5 h. The 35B answers took 1 to 12 min each, so the
# real time depends on QFN's speed (not measured).
#
# Not deleted: the restore uses a copy of start_8095_q4model.sh with its two 'rm -f' lines removed (old strata_q4model_* binaries
# and the server's stdout are kept; the server stdout is moved aside, not removed). The QFN binary and libstrata_kq.so are copied
# into tmp (new file / overwrite of libstrata_kq.so, as the start scripts do).

set -u
T=/root/.claude/jobs/743230e4/tmp
OUT=/mnt/nvme/strata-data/qdh/qfn_misses
GATE=/home/Projects/hotrod/Strata-donor-gate/tools/qdh/gate
ASK=$GATE/unbounded_ask.py
PY=/usr/bin/python3
QFN_TREE=/home/Projects/hotrod/Strata-q4
MAXTOK=200000
PER_Q_S=600
ARM_S=10800
CLIENT_TIMEOUT=14400
PACK_FILES="/mnt/nvme/qwen4-pack/ud-q4_k_xl/online-tune.txt /mnt/nvme/strata-data/packs/q4kxl/online-tune.txt /mnt/nvme/strata-data/packs/q4kxl/prefill-chunk.txt"
TEST_PROFILE=/mnt/nvme/strata-data/test-profile
SRC_DISC=$T/qdh_panel/discovery.jsonl
SRC_HARD12=/mnt/nvme/strata-data/qdh/gate/small/hard12/q.jsonl
SRC_D089=/mnt/nvme/strata-data/qdh/gate/small/d089_rep10/q.jsonl
SRC_HARD5=/mnt/nvme/strata-data/qdh/gate/small/hard5_unbounded/q.jsonl

# checks that touch nothing (before the lock, before any server is stopped)
if [ -e "$OUT/res_qfn.json" ]; then echo "refused: $OUT/res_qfn.json exists (nothing is overwritten)"; exit 1; fi
for f in "$GATE/common.sh" "$ASK" "$T/stop_8095.sh" "$T/start_8095_q4model.sh" "$T/make_qfn_full_cfg.py" "$T/lan_server2.py" \
         "$SRC_DISC" "$SRC_HARD12" "$SRC_D089" "$SRC_HARD5" "$QFN_TREE/build-cuda/strata" "$QFN_TREE/build-cuda/libstrata_kq.so"; do
  [ -f "$f" ] || { echo "refused: missing $f"; exit 1; }
done
[ -d "$TEST_PROFILE" ] || { echo "refused: no $TEST_PROFILE"; exit 1; }

mkdir -p "$OUT/learned_qfn" "$OUT/prompt_cache_qfn" "$OUT/pack_state_before"
LOG=$OUT/progress.txt
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }

# 0. the question file: each row is the 35B run's own row (same prompt text, same key); d001 from the discovery file it ran on
python3 -I - "$OUT/q.jsonl" "$SRC_DISC" "$SRC_HARD12" "$SRC_D089" "$SRC_HARD5" <<'EOF'
import json, sys
dst, disc, hard12, d089, hard5 = sys.argv[1:6]
plan = [("d001", disc), ("d018", hard12), ("d089", d089), ("d110", hard12),
        ("d081", hard5), ("d082", hard5), ("d083", hard5), ("d091", hard5), ("d133", hard5)]
def rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
out = []
for qid, src in plan:
    hit = [r for r in rows(src) if r["id"] == qid]
    if not hit:
        raise SystemExit("missing %s in %s" % (qid, src))
    out.append(hit[0])
# the d018 prompt is the same text in the discovery file and in the hard file (checked)
d18 = [r for r in rows(disc) if r["id"] == "d018"][0]["prompt"] == [r for r in rows(hard12) if r["id"] == "d018"][0]["prompt"]
with open(dst, "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("questions:", " ".join(r["id"] for r in out), "| d018 prompt same in both sources:", d18)
EOF
[ $? -eq 0 ] || { echo "question file failed"; exit 1; }

exec 9> "$T/8095.lock"; flock 9          # the 8095 lock, as l0_select.sh (fd 9 is closed for every server start below)
say "lock taken; QFN run for $OUT"

PACK_BEFORE="$OUT/pack_state_before"
for f in $PACK_FILES; do [ -f "$f" ] && cp -p "$f" "$PACK_BEFORE/$(echo "$f" | tr / _)"; done
command cp -f "$T/q4_variant.json" "$OUT/q4_variant.before.json"
command cp -f "$T/q4_extra_env.json" "$OUT/q4_extra_env.before.json"

hash_live() {   # the learned files a QFN run could write: the test profile folder and the two pack files
  for f in "$TEST_PROFILE"/*; do [ -f "$f" ] && sha1sum "$f"; done
  for f in $PACK_FILES; do [ -f "$f" ] && sha1sum "$f"; done
}
hash_live > "$OUT/live_hashes_before.txt"

stopped=0
restored=0
restore() {   # the serving files back and 8095 started as l0_select.sh does (once)
  [ "$restored" = 1 ] && return
  restored=1
  for f in $PACK_FILES; do
    b="$PACK_BEFORE/$(echo "$f" | tr / _)"
    if [ -f "$b" ] && ! cmp -s "$b" "$f"; then cp -p "$b" "$f"; say "put back $f (the run had rewritten it)"; fi
  done
  if [ "$stopped" = 1 ]; then
    command cp -f "$OUT/q4_variant.before.json" "$T/q4_variant.json"
    command cp -f "$OUT/q4_extra_env.before.json" "$T/q4_extra_env.json"
    bash "$T/stop_8095.sh" > /dev/null 2>&1              # the QFN server, if still up
    [ -f "$T/lan_server.out" ] && mv "$T/lan_server.out" "$OUT/lan_server_qfn.out"   # moved, not deleted: the 35B start waits for a fresh ready line
    # the 35B serving start, as l0_select.sh runs it: the same script with its two 'rm -f' lines removed (nothing is deleted)
    Q4_NOFLAG=1 bash <(sed '/rm -f/d' "$T/start_8095_q4model.sh") 9>&- > "$OUT/restore.txt" 2>&1
    say "8095 restored: $(head -1 "$OUT/restore.txt" | cut -c1-60)"
  fi
  hash_live > "$OUT/live_hashes_after_restore.txt"
  flock -u 9
}
trap restore EXIT

# 1. stop 8095 (the server stops cleanly: QUIT to the engine, which saves its state)
stopped=1
say "stopping 8095 (stop_8095.sh)"
bash "$T/stop_8095.sh" > "$OUT/stop_8095.txt" 2>&1
say "stop: $(head -1 "$OUT/stop_8095.txt")"

# 2. the QFN config: make_qfn_full_cfg.py (the config of the earlier QFN serving on this machine: qfn_now.sh, qfn_w099.sh),
#    with an empty q4_extra_env.json, the expert profile copied, and the prompt cache on an empty test folder
printf '{}\n' > "$T/q4_extra_env.json"
cd "$T" || exit 1
python3 -I "$T/make_qfn_full_cfg.py" > "$OUT/cfg_make.txt" 2>&1 || { say "config generator failed (see cfg_make.txt)"; exit 1; }
cp -p "$TEST_PROFILE"/* "$OUT/learned_qfn/" 2>/dev/null
BIN=$T/strata_q4model_qfn_$(date +%H%M%S)
cp -p "$QFN_TREE/build-cuda/strata" "$BIN"
cp -p "$QFN_TREE/build-cuda/libstrata_kq.so" "$T/libstrata_kq.so"
python3 -I - "$T/qfn_cfg.json" "$OUT" "$BIN" <<'EOF'
import json, os, sys
cfg, out, binp = sys.argv[1:4]
c = json.load(open(cfg))
a = c["args"]
i = a.index("--expert-profile")
src = a[i + 1]
a[i + 1] = os.path.join(out, "learned_qfn", os.path.basename(src))
c["args"] = a
c["exe"] = binp
c["prompt_cache_path"] = os.path.join(out, "prompt_cache_qfn")
json.dump(c, open(cfg, "w"), indent=1)
print("expert profile:", src, "-> copy", a[i + 1])
print("prompt cache:", c["prompt_cache_path"], "| exe:", binp)
EOF
[ $? -eq 0 ] || { say "config patch failed"; exit 1; }
say "QFN config written: $T/qfn_cfg.json (binary $BIN)"

# 3. start QFN (the start script's steps, without its 'rm -f'; the old server stdout is moved aside, not removed)
LOGN=$(wc -l < "$T/lan_server.log" 2>/dev/null || echo 0)
[ -f "$T/lan_server.out" ] && mv "$T/lan_server.out" "$OUT/lan_server_before_qfn.out"
(SROOT=/home/Projects/hotrod/Strata-apichat CFG="$T/qfn_cfg.json" EXE="$BIN" MAX_CONTEXT=262144 python3 "$T/lan_server2.py" > "$T/start_qfn.log" 2>&1 9>&- &)
sleep 20
timeout 1500 bash -c 'until grep -qE "^ready|EngineDied|Traceback" "$1" 2>/dev/null; do sleep 5; done' _ "$T/lan_server.out"
if grep -q "^ready" "$T/lan_server.out" 2>/dev/null; then
  say "QFN READY on $(basename "$BIN")"
  KEY=$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['api_key'])" "$T/lan_server.info")
  python3 -I - "$T/lan_cfg.json" "$MAXTOK" > "$OUT/cfg_check.txt" 2>&1 <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
a = c.get("args", [])
ctx = a[a.index("--max-context") + 1] if "--max-context" in a else None
ok = c.get("answer_room") is False and int(c.get("reasoning_budget_tokens") or 0) == 0 and ctx == "262144"
print("model:", c.get("model_name"), " answer_room:", c.get("answer_room"), " reasoning_budget_tokens:",
      c.get("reasoning_budget_tokens"), " max-context:", ctx, " max_tokens cap:", sys.argv[2], " ->", "OK" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
EOF
  CFG_OK=$?
  cat "$OUT/cfg_check.txt"
  if [ "$CFG_OK" = 0 ]; then
    # 4. the questions: unbounded_ask.py, one request at a time, thinking streamed to res_qfn_<id>.reasoning.txt
    "$PY" -I "$ASK" --url http://127.0.0.1:8095 --api-key "$KEY" --questions "$OUT/q.jsonl" --arm qfn --out "$OUT/res_qfn.json" \
      --max-tokens "$MAXTOK" --per-question-s "$PER_Q_S" --arm-s "$ARM_S" --timeout "$CLIENT_TIMEOUT" \
      --progress-s 60 --end-wait-s 120 --engine-out "$T/lan_server.out" --engine-log "$T/lan_server.log" > "$OUT/ask_qfn.log" 2>&1
    say "questions done (unbounded_ask exit $?)"
  else
    say "QFN config check failed (cfg_check.txt): no questions asked"
  fi
  tail -n +$((LOGN + 1)) "$T/lan_server.log" 2>/dev/null | grep -a -E "generated in|strata qdh" > "$OUT/engine_qfn.txt"
else
  say "QFN NOT READY (start_qfn.log, lan_server.out): no questions asked"
fi

# 5. the verdicts (reads the result file only)
python3 -I - "$OUT" > "$OUT/summary.txt" 2>&1 <<'EOF'
import json, os, re, sys
out = sys.argv[1]
if not os.path.exists(os.path.join(out, "res_qfn.json")):
    print("no result file: QFN did not answer any question")
    sys.exit(0)
keys = {r["id"]: r.get("answer") for r in (json.loads(l) for l in open(os.path.join(out, "q.jsonl")))}
rows = json.load(open(os.path.join(out, "res_qfn.json")))["questions"]
def ans(t):
    m = re.findall(r"ANSWER:\s*(.*)", t or "")
    return m[-1].strip().strip("*").strip() if m else None
def norm(s):
    s = (s or "").replace("**", "").replace(",", "").replace("{", "").replace("}", "").strip()
    if "=" in s:
        s = s.split("=")[-1].strip()
    return s.replace(" ", "").lower()
print("%-5s %-14s %-40s %-10s %-9s %-7s %-6s %s" % ("id", "key", "answer", "verdict", "finish", "tokens", "wall", "within 6000 / 12000"))
for r in rows:
    a = ans(r.get("content"))
    k = keys.get(r["id"])
    if r.get("status") != "DONE" or r.get("finish_reason") != "stop" or a is None:
        v = "NO ANSWER"
    else:
        v = "OK" if norm(a) == norm(k) else "WRONG"
    ct = r.get("completion_tokens")
    within = "%s / %s" % ("yes" if (v != "NO ANSWER" and ct is not None and ct <= 6000) else "no",
                          "yes" if (v != "NO ANSWER" and ct is not None and ct <= 12000) else "no")
    print("%-5s %-14s %-40s %-10s %-9s %-7s %-6s %s" % (r["id"], str(k)[:14], str(a)[:40], v, r.get("finish_reason"), ct,
                                                       r.get("wall_s"), within))
print("note: a 'finish' of length or a status other than DONE is NO ANSWER; tokens are the server's completion count")
EOF
cat "$OUT/summary.txt"
say "summary: $OUT/summary.txt"
# restore runs from the EXIT trap (8095 back on the 35B serving, the serving files put back)
