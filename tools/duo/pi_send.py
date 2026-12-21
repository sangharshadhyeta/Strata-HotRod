#!/usr/bin/env python3
"""Types a line into a running Pi (or any terminal program) session, e.g. "continue" after the server came back.  Linux, TIOCSTI on the
session's tty; only when it is safe: the program is alive, the duo server answers and is idle, and the program has no open connection to it
(it is waiting for input, not generating).
  DUO_KEY=<api key> [DUO_PORT=8095] tools/duo/pi_send.py "continue" [--force] [--process pi]"""
import fcntl, json, os, subprocess, sys, termios, time, urllib.request

args = [a for a in sys.argv[1:] if not a.startswith("--")]
text = args[0] if args else "continue"
force = "--force" in sys.argv
proc = sys.argv[sys.argv.index("--process") + 1] if "--process" in sys.argv else "pi"
port = os.environ.get("DUO_PORT", "8095")


def find_pid():
    for p in subprocess.run(["pgrep", "-x", proc], capture_output=True, text=True).stdout.split():
        try:
            if os.readlink(f"/proc/{p}/fd/0").startswith("/dev/pts/"):
                return int(p)
        except OSError:
            pass
    return None


def connected(pid):
    ss = subprocess.run(["ss", "-tnp"], capture_output=True, text=True).stdout
    return any(f"pid={pid}," in l and f":{port}" in l for l in ss.splitlines())


def server_state():
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/metrics", headers={"Authorization": "Bearer " + os.environ.get("DUO_KEY", "")})
        live = json.load(urllib.request.urlopen(req, timeout=5))["live"]
        return live.get("state"), live.get("queued") or 0
    except Exception:
        return None, 0


pid = find_pid()
if pid is None:
    sys.exit(f"no '{proc}' session with a terminal found")
tty = os.readlink(f"/proc/{pid}/fd/0")
if not force:
    state, queued = server_state()
    if state != "idle" or queued:
        sys.exit(f"not sending: the server is {state!r} (queued {queued})")
    if connected(pid):
        sys.exit(f"not sending: {proc} has an open request to the server (it is working)")
fd = os.open(tty, os.O_RDWR)
for ch in text + "\r":
    fcntl.ioctl(fd, termios.TIOCSTI, ch.encode())
    time.sleep(0.01)
os.close(fd)
print(f"typed {text!r} + Enter into {proc} (pid {pid}, {tty}) at {time.strftime('%H:%M:%S')}")
