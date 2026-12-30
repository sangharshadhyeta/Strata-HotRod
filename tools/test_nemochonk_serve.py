"""GPU regression smoke test for the native Nano engine. Run after building locally.

Uses deterministic greedy requests and zero GPU expert slots to isolate recurrent-prefix correctness.
"""
import argparse
from pathlib import Path
import subprocess


def request(proc, ids):
    proc.stdin.write("GEN 1 " + ",".join(map(str, ids)) + "\n")
    proc.stdin.flush()
    tokens = []
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("engine exited before DONE")
        if line.startswith("ERR "):
            raise RuntimeError(line.rstrip())
        if line.startswith("T "):
            tokens.append(int(line.split()[1]))
        if line.startswith("DONE "):
            fields = line.split()
            if len(tokens) != 1 or int(fields[1]) != 1 or int(fields[2]) != len(ids):
                raise AssertionError((tokens, fields))
            return tokens, int(fields[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", type=Path, default=Path("build-hotrod-nano/strata"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--kv", default="int8", choices=["f32", "fp16", "int8", "q4_0", "k8v4"])
    args = ap.parse_args()
    cmd = [str(args.exe.resolve()), "--serve", "--native", args.model, "--max-context", "128",
           "--kv", args.kv, "--expert-cache", "0", "--pool-workers", "auto"]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1) as proc:
        try:
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("engine exited before READY")
                if line.startswith("READY "):
                    break
            a = [1, 36, 3745]
            b = [1, 36, 1322]
            extended = b + [3]
            first, reuse = request(proc, a)
            assert reuse == 0, reuse
            _, reuse = request(proc, b)
            assert reuse == 0, reuse
            cached, reuse = request(proc, extended)
            assert reuse == len(b), reuse
            repeat, reuse = request(proc, a)
            assert reuse == 0 and first == repeat, (first, repeat, reuse)
            fresh, reuse = request(proc, extended)
            assert reuse == 0 and fresh == cached, (fresh, cached, reuse)
            print("PASS: divergent state reset, exact-extension reuse, greedy cold/warm parity")
        finally:
            if proc.poll() is None:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=30)


if __name__ == "__main__":
    main()
