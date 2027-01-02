"""Migrate an existing NemoChonk run config to its freshly built native executable.

Does not build or download anything. Only the specified NemoChonk config is modified.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=root / "strata-nemochonk-iq3_s.json")
    ap.add_argument("--exe", type=Path, default=root / "build" / "strata")
    ap.add_argument("--kv", choices=["f32", "fp16", "int8", "q4_0", "k8v4"])
    ap.add_argument("--reserve", type=int)
    ap.add_argument("--profile", type=Path, help="Persistent expert profile; existing file is warmed on launch")
    ap.add_argument("--prefill", choices=["auto", "16", "32", "64", "128"])
    ap.add_argument("--fast-exact", choices=["on", "off"])
    ap.add_argument("--expert-host", choices=["mmap", "ram"], help="Explicit placement of routed expert weights")
    ap.add_argument("--profile-save-every", type=float, help="Save the live profile every N minutes (0 on shutdown)")
    args = ap.parse_args()
    if args.reserve is not None and args.reserve < 0:
        ap.error("--reserve must be non-negative MiB")
    if args.profile_save_every is not None and (not 0 <= args.profile_save_every < float("inf")):
        ap.error("--profile-save-every must be finite and non-negative")
    path = args.config.resolve()
    exe = args.exe.resolve()
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    if cfg.get("arch") != "nemochonk":
        ap.error("refusing to modify a config whose arch is not nemochonk")
    flags = cfg.get("args")
    if not isinstance(flags, list) or "--native" not in flags:
        ap.error("expected a native NemoChonk run config")
    env = os.environ.copy()
    dirs = cfg.get("lib_dirs") or []
    if dirs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join([*dirs, env.get("LD_LIBRARY_PATH", "")])
    families = subprocess.run([str(exe), "--families"], check=True, capture_output=True,
                              text=True, env=env, timeout=30).stdout.split()
    if "nemochonk" not in families:
        ap.error("the selected executable does not support NemoChonk")
    def setarg(key, value):
        if key in flags:
            i = flags.index(key)
            if i + 1 >= len(flags):
                ap.error("missing config value for " + key)
            flags[i + 1] = str(value)
        else:
            flags.extend([key, str(value)])
    cfg["exe"] = str(exe)
    cfg["nemo_exe_override"] = str(exe)  # setup must not silently rebind to an old installed engine
    cfg["lib_dirs"] = [str(exe.parent)] + [d for d in (cfg.get("lib_dirs") or []) if d != str(exe.parent)]
    if args.kv is not None:
        setarg("--kv", args.kv)
    if args.reserve is not None:
        setarg("--vram-reserve-mib", args.reserve)
    if args.prefill is not None:
        setarg("--prefill", args.prefill)
        if "--chunk" in flags:
            i = flags.index("--chunk")
            del flags[i:i+2]
    if args.fast_exact is not None:
        setarg("--nemo-fast-exact", args.fast_exact)
    if args.expert_host is not None:
        setarg("--expert-host", args.expert_host)
    if args.profile_save_every is not None:
        setarg("--expert-profile-save-every", args.profile_save_every)
    if args.profile is not None:
        # Explicitly replacing a previous path, including a deleted /tmp profile.
        if "--expert-profile" in flags:
            i = flags.index("--expert-profile")
            if i + 1 >= len(flags):
                ap.error("missing config value for --expert-profile")
            del flags[i:i+2]
        setarg("--expert-profile-save", args.profile.resolve())
    if "--expert-cache" not in flags and "--expert-slots" not in flags:
        setarg("--expert-cache", "auto")
    backup = path.with_name(path.name + ".pre-nemo-rebind")
    if not backup.exists():
        shutil.copy2(path, backup)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as out:
        tmp = Path(out.name)
        json.dump(cfg, out, ensure_ascii=False, indent=2)
        out.write("\n")
    try:
        os.chmod(tmp, path.stat().st_mode & 0o777)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    print(f"{path.name}: {exe}")
    print(f"Backup: {backup}")


if __name__ == "__main__":
    main()
