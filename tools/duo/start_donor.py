#!/usr/bin/env python3
"""The donor launcher the host runs at each hand-off (config "sequential".donor_launch.command). It is called by serve/donor_start.py with
MEM_CAP_MIB, EXTRA_ARGS and EXTRA_ENV in its environment (the profile's arguments and env plus the store computed from free RAM); it
writes the DeepSeek server's pid to the info file and returns. It holds no value of its own: everything comes from the host.

  required environment (set by the example block): DUO_DS_CFG (the DeepSeek server config: pack, tokenizer, engine binary, base env),
  DUO_DS_ENGINE (the DeepSeek engine binary to run), DUO_STATE (where the pid file and log go).
"""
import json, os, subprocess, sys, time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def need(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        sys.exit(f"{name} is not set (see tools/duo/README-run.md)")
    return v


def main() -> None:
    cfg = json.load(open(need("DUO_DS_CFG")))
    state = need("DUO_STATE")
    port = int(os.environ.get("DUO_DONOR_PORT", "8102"))
    key = need("DUO_KEY")
    cfg["exe"] = need("DUO_DS_ENGINE")
    a = cfg["args"]
    if "--max-context" in a and os.environ.get("DUO_DONOR_CONTEXT"):
        a[a.index("--max-context") + 1] = os.environ["DUO_DONOR_CONTEXT"]
    a += os.environ.get("EXTRA_ARGS", "").split()
    for kv in filter(None, os.environ.get("EXTRA_ENV", "").split(",")):
        k, _, v = kv.partition("=")
        cfg.setdefault("env", {})[k] = v
    cfg.update({"host": "127.0.0.1", "port": port, "api_key": key, "log": os.path.join(state, "donor_server.log")})
    cfg.setdefault("kv_grow", True)
    donor_cfg = os.path.join(state, "donor_cfg.json")
    with open(donor_cfg, "w") as f:
        json.dump(cfg, f, indent=1)
    os.chmod(donor_cfg, 0o600)
    cap = int(need("MEM_CAP_MIB"))
    scope = ["systemd-run", "--scope", "--quiet", f"--unit=duo-donor-{int(time.time())}", "-p", f"MemoryMax={cap}M", "-p", "MemorySwapMax=0"]
    cmd = [sys.executable, os.path.join(REPO, "serve", "server.py"), "--engine", "strata", "--port", str(port), "--config", donor_cfg]
    p = subprocess.Popen(scope + cmd, cwd=os.environ.get("DUO_DS_ROOT", REPO), stdout=open(os.path.join(state, "donor_server.out"), "w"),
                         stderr=subprocess.STDOUT, start_new_session=True)
    with open(os.path.join(state, "donor_server.info"), "w") as f:
        json.dump({"pid": p.pid, "port": port}, f)
    print("started", p.pid, flush=True)


if __name__ == "__main__":
    main()
