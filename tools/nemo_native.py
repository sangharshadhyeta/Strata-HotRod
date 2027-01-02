"""Single-turn greedy CLI for the in-process HotRod Nano decoder."""
import argparse
import codecs
import json
from pathlib import Path
import subprocess
import sys

import regex
from strata_tokenizer import Tokenizer

# Tekken pre-tokenizer, matching the Nano release. Numbers group from the right.
PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def tokenizer(folder):
    def load(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    vocab = load("vocab.json")
    if load("tokenizer.json").get("pre") != "nemochonk" or len(vocab) != 262144:
        raise ValueError("expected Nano Tekken tokenizer")
    tokens = sorted(vocab, key=vocab.get)
    if any(vocab[s] != i for i, s in enumerate(tokens)) or tokens[1:5] != ["<s>", "</s>", "[INST]", "[/INST]"] or tokens[36:38] != ["[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]:
        raise ValueError("unexpected token IDs")
    merges = (folder / "merges.txt").read_text(encoding="utf-8").splitlines()
    tok = Tokenizer(tokens, merges, load("token_type.json"), "nemochonk")
    tok._re = regex.compile(PATTERN)
    return tok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("prompt")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--exe", default="build/strata")
    p.add_argument("--predict", type=int, default=32)
    p.add_argument("--pool-workers", type=int, default=8)
    p.add_argument("--gpu-mib", type=int, default=0)
    p.add_argument("--reasoning-effort", choices=["low", "high", "max"], default="low")
    p.add_argument("--kv", choices=["int8", "f32"], default="f32")
    p.add_argument("--max-context", type=int, default=4096)
    p.add_argument("--expert-profile")
    p.add_argument("--expert-profile-save")
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    tok = tokenizer(args.tokenizer)
    settings = json.dumps({"reasoning_effort": args.reasoning_effort})
    ids = [1, 36, *tok.encode(settings), 37, 3, *tok.encode(args.prompt), 4]
    if args.trace:
        print("prompt IDs", ids, file=sys.stderr)
    cmd = [args.exe, "nemo", str(args.model), "--tokens", ",".join(map(str, ids)),
           "--predict", str(args.predict), "--pool-workers", str(args.pool_workers),
           "--gpu-mib", str(args.gpu_mib)]
    cmd += ["--kv", args.kv, "--max-context", str(args.max_context)]
    if args.expert_profile:
        cmd += ["--expert-profile", args.expert_profile]
    if args.expert_profile_save:
        cmd += ["--expert-profile-save", args.expert_profile_save]
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            if args.trace or not line.startswith("token "):
                print(line, end="", file=sys.stderr)
            if line.startswith("token "):
                tid = int(line.split()[1])
                if tid != 2:
                    print(decoder.decode(tok.token_bytes(tid)), end="", flush=True)
        print(decoder.decode(b"", final=True))
        return proc.wait()


if __name__ == "__main__":
    sys.exit(main())
