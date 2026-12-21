#!/usr/bin/env python3
"""Starts the host page server of hotrod-duo (serve/server.py) on one config: the Qwen engine config you already run, plus the "sequential"
block of tools/duo/sequential.example.json (the donor, its launcher and its profiles), inside a systemd memory scope.

  DUO_HOST_CFG=/path/to/qwen-config.json  DUO_PORT=8095  tools/duo/start_host.py [--dry-run]

Nothing is hard-coded to one machine: every path comes from an environment variable or the example block (see tools/duo/README-run.md).
The memory cap is computed from /proc/meminfo (MemTotal less 8%, the share the build guard keeps for the OS); MEM_CAP_MIB overrides it.
"""
import json, os, subprocess, sys, time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.join(REPO, "tools", "duo")


def need(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        sys.exit(f"{name} is not set (see tools/duo/README-run.md)")
    return v


def mem_total_mib() -> int:
    with open("/proc/meminfo") as f:
        return next(int(l.split()[1]) // 1024 for l in f if l.startswith("MemTotal"))


def main() -> None:
    dry = "--dry-run" in sys.argv
    host_cfg = json.load(open(need("DUO_HOST_CFG")))
    port = int(os.environ.get("DUO_PORT", "8095"))
    key = os.environ.get("DUO_KEY") or host_cfg.get("api_key") or need("DUO_KEY")
    seq = json.load(open(os.environ.get("DUO_SEQUENTIAL", os.path.join(HERE, "sequential.example.json"))))
    # the placeholders of the example block: {HERE} is this folder, {STATE} the folder the donor's pid file and log go to, {PYTHON} this
    # interpreter, {KEY} the API key; DUO_SUB_NAME=value fills {NAME} (DUO_SUB_DS_CFG, DUO_SUB_DS_ENGINE: the DeepSeek config and binary)
    state = os.environ.get("DUO_STATE", os.path.join(REPO, ".duo-state"))
    os.makedirs(state, exist_ok=True)
    text = json.dumps(seq)
    subs = {"HERE": HERE, "STATE": state, "PYTHON": sys.executable, "KEY": key}
    subs.update({k[8:]: v for k, v in os.environ.items() if k.startswith("DUO_SUB_")})
    for name, value in subs.items():
        text = text.replace("{" + name + "}", value)
    left = [w for w in ("{DS_CFG}", "{DS_ENGINE}") if w in text]
    if left:
        sys.exit("set DUO_SUB_DS_CFG and DUO_SUB_DS_ENGINE (the DeepSeek server config and engine binary): " + ", ".join(left))
    seq = json.loads(text)
    cfg = dict(host_cfg)
    cfg.update({"host": os.environ.get("DUO_BIND", "127.0.0.1"), "port": port, "api_key": key, "sequential": seq,
                "donor_model": seq.get("model", "DeepSeek-V4.1-Flash")})
    seq["donor_key"], seq["host_key"] = key, key
    seq["donor_url"] = f"http://127.0.0.1:{seq.get('donor_port', 8102)}"
    seq["host_url"] = f"http://127.0.0.1:{port}"
    cfg_path = os.path.join(state, "host-config.json")
    cap = int(os.environ.get("MEM_CAP_MIB") or int(mem_total_mib() * 0.92))
    cmd = [sys.executable, os.path.join(REPO, "serve", "server.py"), "--engine", "strata", "--port", str(port), "--config", cfg_path]
    scope = ["systemd-run", "--scope", "--quiet", f"--unit=duo-host-{int(time.time())}", "-p", f"MemoryMax={cap}M", "-p", "MemorySwapMax=0"]
    print("config:", cfg_path, "| memory cap", cap, "MiB of", mem_total_mib(), "MiB")
    print("command:", " ".join(scope + cmd))
    if dry:
        return
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=1)
    os.chmod(cfg_path, 0o600)
    p = subprocess.Popen(scope + cmd, cwd=REPO, stdout=open(os.path.join(state, "host.out"), "w"), stderr=subprocess.STDOUT, start_new_session=True)
    print("started pid", p.pid, "| log", os.path.join(state, "host.out"))


if __name__ == "__main__":
    main()
