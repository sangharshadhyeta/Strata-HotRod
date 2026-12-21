"""LAN server on the latest build (merge-v0.1.42 835fc5fa + engine 6dfcd226), the install config with --max-context 131072 (kv-grow is in its args),
0.0.0.0:8095, the same API key as before, in a 29 GB memory scope with no swap.  Port 8099 is never used."""
import json, os, subprocess, sys, time

T = "/root/.claude/jobs/743230e4/tmp"
ROOT = os.environ.get("SROOT", "/home/Projects/hotrod/Strata")   # SROOT=<repo> (31 Oct): another repo's server (Strata-ds for DeepSeek)
PY = "/home/Projects/hotrod/Strata/.venv/bin/python"   # the one venv (Strata-ds has none of its own)
key = json.load(open(f"{T}/lan_server.info"))["api_key"]
cfg = json.load(open(os.environ.get("CFG", f"{ROOT}/strata-iq3_s.json")))   # 29 Oct: the normal model again (the abliterated one deleted)   # CFG=<config> (24 Oct): another model's config
a = cfg["args"]
a[a.index("--max-context") + 1] = os.environ.get("MAX_CONTEXT", "262144")   # MAX_CONTEXT=131072 (21 Oct): a 131K leg
# EXE=<binary> (24 Oct): a branch build for a test leg; unset = the config engine
if os.environ.get("EXE"): cfg["exe"] = os.environ["EXE"]
# TIMELINE=0 (29 Oct): the Monitor's decode timeline off for a test leg (the config's "timeline": false)
if os.environ.get("TIMELINE") in ("0", "1"): cfg["timeline"] = os.environ["TIMELINE"] == "1"   # TIMELINE=1 (31 Oct): on for a leg
cfg.update({"host": "0.0.0.0", "port": 8102, "api_key": key, "log": f"/root/.claude/jobs/743230e4/tmp/seq_real/donor_server.log"})
# CFG_EXTRA='{"slot_save_path": "/dir"}' (18 Dec): extra server config keys merged in for a collection run
if os.environ.get("CFG_EXTRA"): cfg.update(json.loads(os.environ["CFG_EXTRA"]))
# EXTRA_ENV=K=V,K2=V2 (20 Oct): engine settings for a benchmark leg run on 8095 itself; unset = the install config as is
# EXTRA_ARGS="--lookup-chain 2" (21 Oct): engine arguments appended for an A/B leg on 8095
a += os.environ.get("EXTRA_ARGS", "").split()
# DROP_ARG=--prefill (24 Oct): remove an argument and its value (the DFlash 2 draft trace needs the prompt through the verify windows)
for d in filter(None, os.environ.get("DROP_ARG", "").split(",")):
    if d in a:
        i = a.index(d)
        del a[i:i + 2]
for kv in filter(None, os.environ.get("EXTRA_ENV", "").split(",")):
    k, _, v = kv.partition("=")
    cfg.setdefault("env", {})[k] = v
# the donor's saved settings (30 Dec, the About page's "Donor engine" group): the host run config's "sequential".donor_env is put into the
# donor's environment at each start, after the values above (serve/donor_switches.launch_env; HOST_CFG = the host's run config)
HOST_ROOT = os.environ.get("HOST_ROOT", "/root/.claude/jobs/743230e4/tmp/duo/wt_dma")
HOST_CFG = os.environ.get("HOST_CFG", f"{T}/qwen4_cfg.json")
sys.path.insert(0, HOST_ROOT)
from serve import donor_switches
cfg["env"] = donor_switches.launch_env(json.load(open(HOST_CFG)), cfg.get("env") or {})
json.dump(cfg, open(f"/root/.claude/jobs/743230e4/tmp/seq_real/donor_cfg.json", "w"), indent=1)
os.chmod(f"/root/.claude/jobs/743230e4/tmp/seq_real/donor_cfg.json", 0o600)
unit = f"strata-lanb-{int(time.time())}"
# the cap is computed from the machine: MemTotal less the 8% headroom the build guard (safe_build.sh) also keeps for the OS (29G on this 31.7 GiB box)
tot_mib = next(int(l.split()[1]) // 1024 for l in open("/proc/meminfo") if l.startswith("MemTotal"))
cap_mib = int(os.environ.get("MEM_CAP_MIB") or int(tot_mib * 0.92))   # MEM_CAP_MIB: a test that simulates a smaller PC
print("memory cap", cap_mib, "MiB of", tot_mib, flush=True)
p = subprocess.Popen(["systemd-run", "--scope", "--quiet", f"--unit={unit}", "-p", f"MemoryMax={cap_mib}M", "-p", "MemorySwapMax=0",
                      PY, f"{ROOT}/serve/server.py", "--engine", "strata", "--port", "8102", "--config", f"/root/.claude/jobs/743230e4/tmp/seq_real/donor_cfg.json"],
                     cwd=ROOT, stdout=open(f"/root/.claude/jobs/743230e4/tmp/seq_real/donor_server.out", "w"), stderr=subprocess.STDOUT, start_new_session=True)
open(f"/root/.claude/jobs/743230e4/tmp/seq_real/donor_server.info", "w").write(json.dumps({"pid": p.pid, "unit": unit, "url": "http://192.168.29.37:8102", "api_key": key}, indent=1))
print("started", p.pid, unit, flush=True)
