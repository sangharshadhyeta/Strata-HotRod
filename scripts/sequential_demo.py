"""sequential_demo.py - a test harness for the sequential donor mode (serve/sequential.py) on two running servers.

It starts nothing: the host server (config "sequential" set, its engine up) and the donor server (its own process, its own
args) must already run.  Each leg is one HTTP request, in order:

  1. host  : a normal chat request (the host answers; its session is what the hand-off saves)
  2. donor : a chat request naming the donor model (the hand-off, then the donor's answer, streamed)
  3. host  : the next chat request (the hand-back, then the host's answer)
  4. host  : GET /metrics, the donor pins and the engine's figures

    python3 scripts/sequential_demo.py --host http://127.0.0.1:8095 --donor-model deepseek-donor \
        --prefix "text the donor continues" --prompt "question" [--max-tokens 200]

Exit 0 when every leg answered; a 502 from the host is printed with its reason and ends the run with exit 1.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request


def post_chat(base: str, model: str, prompt: str, prefix: str | None, max_tokens: int, key: str | None, stream: bool):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "stream": stream}
    if prefix:
        body["strata_assistant_prefix"] = prefix
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=3600) as resp:
            text = []
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or "[DONE]" in line:
                    continue
                try:
                    d = json.loads(line[5:]).get("choices", [{}])[0].get("delta", {})
                except (ValueError, IndexError):
                    continue
                text.append(d.get("content") or d.get("reasoning_content") or "")
            return resp.status, "".join(text), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read(2000).decode("utf-8", "replace"), time.perf_counter() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="sequential donor mode: the legs over the two servers' HTTP APIs")
    ap.add_argument("--host", required=True, help="the host server, e.g. http://127.0.0.1:8095")
    ap.add_argument("--host-model", default="host", help="the model name the host answers to (any name the host accepts)")
    ap.add_argument("--donor-model", required=True, help='the config "sequential".model name')
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--prefix", default="", help="the assistant prefix the donor continues (the map converts the host's text to it)")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--key-env", default="STRATA_API_KEY", help="environment variable with the API key, if the server needs one")
    a = ap.parse_args(argv)
    key = os.environ.get(a.key_env) or None
    legs = [("host", a.host_model, None), ("donor", a.donor_model, a.prefix or None), ("host-again", a.host_model, None)]
    report = []
    for name, model, prefix in legs:
        status, text, secs = post_chat(a.host, model, a.prompt, prefix, a.max_tokens, key, stream=True)
        report.append({"leg": name, "status": status, "seconds": round(secs, 2), "chars": len(text)})
        print(f"[{name}] HTTP {status} in {secs:.1f} s, {len(text)} chars")
        if status != 200:
            print(f"[{name}] refused: {text[:400]}")
            print(json.dumps(report, indent=1))
            return 1
        print(text[:400].replace("\n", " "))
    try:
        req = urllib.request.Request(a.host + "/metrics", headers={"Authorization": "Bearer " + key} if key else {})
        m = json.load(urllib.request.urlopen(req, timeout=30))
        print("[metrics] donor:", json.dumps((m.get("engine") or {}).get("donor", {}), default=str)[:400])
    except (OSError, ValueError) as e:
        print(f"[metrics] not read: {e}")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
