"""tools/nemo_serve.py - one-command chat / web / OpenAI-API setup for NemoChonk-Nano-95B in Strata.

    python3 tools/nemo_serve.py --gguf "$MODEL" --show-template   # extract the tokenizer, print the chat template
    python3 tools/nemo_serve.py --gguf "$MODEL" --smoke           # setup, start the server, run two chat completions
    python3 tools/nemo_serve.py --gguf "$MODEL" --run             # setup, then start the server (Ctrl+C stops it)

Steps: extract the tokenizer and the model's own chat template from the GGUF (tools/strata_tokenizer.py);
render a sample conversation through serve.frontend.ChatTemplate (the server's renderer) and print what the model
would see, so a template the server cannot handle is caught before the model is loaded; write strata-nemochonk.json;
--smoke starts `python -m serve.server --engine strata --config ...`, waits for /health and runs a non-streaming
and a streaming chat completion; --run replaces this process with the server.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

MODEL_NAME = "nemochonk-nano-95b-a7b-iq3_s"
ARCH = "nemochonk"
MARKERS = ("[INST]", "[/INST]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[THINK]", "[/THINK]", "[TOOL_CALLS]",
           "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "<tool_call>",
           "</tool_call>", " thinking", "</think>", "<|im_start|>", "<|im_end|>")


def read_tokenizer(tdir: Path):
    vocab = json.loads((tdir / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    types = json.loads((tdir / "token_type.json").read_text())
    meta = json.loads((tdir / "tokenizer.json").read_text(encoding="utf-8"))
    return tokens, types, meta


def setup(args):
    import strata_tokenizer as ST

    data_dir = Path(args.data_dir).expanduser()
    data_dir.mkdir(parents=True, exist_ok=True)
    tdir = data_dir / "tokenizer"
    if args.no_extract and (tdir / "vocab.json").exists():
        print("tokenizer: using the existing", tdir)
    else:
        tcfg = ST.extract(args.gguf, data_dir)
        print("tokenizer: vocab %d, merges %d, pre %s, specials %s" % (
            tcfg["vocab_size"], tcfg["n_merges"], tcfg["pre"], tcfg["special_ids"]))
    if not (tdir / "vocab.json").exists():
        raise SystemExit("the tokenizer was not written to %s" % tdir)
    tokens, types, meta = read_tokenizer(tdir)
    names = []
    for i, t in enumerate(tokens):
        if types[i] in (3, 4):
            names.append("%s=%d" % (t, i))
    print("special tokens:", ", ".join(names[:48]))
    tpl_path = tdir / "chat_template.jinja"
    if not tpl_path.exists():
        raise SystemExit("the GGUF has no tokenizer.chat_template (expected %s)" % tpl_path)
    tpl = tpl_path.read_text(encoding="utf-8")
    found = []
    for m in MARKERS:
        if m in tpl:
            found.append(m)
    print("chat template: %d chars, %d lines; markers: %s" % (
        len(tpl), len(tpl.splitlines()), ", ".join(found) or "(none)"))
    from serve.frontend import ChatTemplate
    special = {}
    for key in ("bos", "eos", "unk"):
        idx = (meta.get("special_ids") or {}).get(key)
        if isinstance(idx, int) and 0 <= idx < len(tokens):
            special[key + "_token"] = tokens[idx]
    try:
        ct = ChatTemplate(tpl_path, special)
    except Exception as e:
        raise SystemExit("the server cannot load the chat template: %s" % e) from None
    print("template caps:", json.dumps(ct.caps, sort_keys=True))
    print("template efforts:", sorted(ct.efforts) or "(none)")
    conv = [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say hello in one sentence."}]
    try:
        rendered = ct.render(conv, add_generation_prompt=True)
    except Exception as e:
        print("template render FAILED:", e)
        print("---- chat_template.jinja ----")
        print(tpl)
        raise SystemExit(1) from None
    print("sample render (%d chars): %r" % (len(rendered), rendered))
    tools = [{"name": "get_weather", "description": "Weather for a city",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                             "required": ["city"]}}]
    try:
        rt = ct.render(conv, tools=tools, add_generation_prompt=True)
        print("sample render with a tool (%d chars): %r" % (len(rt), rt[:300]))
    except Exception as e:
        print("template render with tools failed:", e)
    if args.show_template:
        print("---- chat_template.jinja ----")
        print(tpl)
        print("---- end ----")
    return write_config(args, tdir, data_dir)


def write_config(args, tdir, data_dir):
    exe = Path(args.exe)
    if not exe.is_absolute():
        exe = (ROOT / exe).resolve()
    if not exe.exists():
        print("warning: the engine binary %s does not exist yet" % exe)
    log = data_dir / "strata-nemochonk.log"
    cfg = {"exe": str(exe),
           "args": ["--native", str(Path(args.gguf).expanduser()), "--max-context", str(args.context),
                    "--prefill", "auto", "--pool-workers", str(args.threads)],
           "cwd": str(ROOT), "tokenizer": str(tdir), "model_name": MODEL_NAME, "arch": ARCH,
           "log": str(log), "port": int(args.port)}
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print("config:", cfg_path)
    return cfg_path, cfg


def get_json(url, timeout=300.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(url, body, timeout=300.0):
    data = json.dumps(body).encode("utf-8")
    hdr = {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=data, headers=hdr)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_stream(url, body, timeout=300.0):
    data = json.dumps(body).encode("utf-8")
    hdr = {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=data, headers=hdr)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", errors="replace")
    out = []
    for line in raw.splitlines():
        if line.startswith("data:"):
            part = line[5:].strip()
            if part[:1] == "{":
                try:
                    out.append(json.loads(part))
                except ValueError:
                    pass
    return out


def smoke(args, cfg_path, cfg):
    base = "http://127.0.0.1:" + str(cfg["port"])
    cmd = [sys.executable, "-m", "serve.server", "--engine", "strata", "--config", str(cfg_path),
           "--port", str(cfg["port"])]
    print("starting:", " ".join(cmd))
    log_path = Path(cfg["log"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "ab")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    ok = False
    t0 = time.time()
    try:
        while time.time() - t0 < args.smoke_wait:
            if proc.poll() is not None:
                print("the server exited with", proc.returncode)
                break
            try:
                h = get_json(base + "/health", timeout=5)
                if h.get("status") == "ok" and h.get("loaded", True):
                    ok = True
                    print("health:", json.dumps(h))
                    break
            except Exception:
                pass
            time.sleep(1.0)
        if not ok:
            print("the server was not ready within %.0f s" % args.smoke_wait)
        else:
            print("models:", json.dumps(get_json(base + "/v1/models"))[:400])
            body = {"model": cfg["model_name"], "max_tokens": 24, "temperature": 0.0,
                    "messages": [{"role": "user", "content": "Reply with the single word: ready"}]}
            t1 = time.time()
            r = post_json(base + "/v1/chat/completions", body)
            dt = time.time() - t1
            choice = (r.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            print("non-stream (%.1f s): finish=%r content=%r reasoning=%r" % (
                dt, choice.get("finish_reason"), msg.get("content"), msg.get("reasoning_content")))
            print("usage:", json.dumps(r.get("usage")))
            body["stream"] = True
            chunks = post_stream(base + "/v1/chat/completions", body)
            text, reason = [], []
            for c in chunks:
                delta = ((c.get("choices") or [{}])[0].get("delta") or {})
                if delta.get("content"):
                    text.append(delta["content"])
                if delta.get("reasoning_content"):
                    reason.append(delta["reasoning_content"])
            print("stream: %d chunks, content=%r reasoning=%r" % (len(chunks), "".join(text), "".join(reason)))
    finally:
        try:
            os.killpg(proc.pid, signal.SIGINT)
            proc.wait(timeout=20)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        log.close()
        print("server log:", log_path, "(last lines)")
        try:
            for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]:
                print("  " + line)
        except OSError:
            pass
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--data-dir", default="~/Strata-data/nemo")
    ap.add_argument("--exe", default="build-hotrod-nano/strata")
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--threads", type=int, default=9)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--config", default="strata-nemochonk.json")
    ap.add_argument("--no-extract", action="store_true")
    ap.add_argument("--show-template", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-wait", type=float, default=600.0)
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    cfg_path, cfg = setup(args)
    if args.smoke:
        return smoke(args, cfg_path, cfg)
    if args.run:
        cmd = [sys.executable, "-m", "serve.server", "--engine", "strata", "--config", str(cfg_path),
               "--port", str(cfg["port"])]
        print("starting:", " ".join(cmd))
        os.execv(sys.executable, cmd)
    print("\nnext:")
    print("  python3 -m serve.server --engine strata --config %s --port %d --open" % (cfg_path, cfg["port"]))
    print("  # web chat: http://127.0.0.1:%d/   OpenAI API: http://127.0.0.1:%d/v1   model: %s" % (
        cfg["port"], cfg["port"], cfg["model_name"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


