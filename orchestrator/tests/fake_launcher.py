"""Test double for donor_launch.py: writes the info file with its own pid, then becomes the fake donor (same pid)."""
import json, os, sys

info = os.environ["FAKE_INFO"]
with open(info, "w", encoding="utf-8") as f:
    json.dump({"pid": os.getpid(), "unit": "", "url": "http://127.0.0.1:8142", "api_key": "k"}, f)
if os.environ.get("FAKE_LAUNCH_FAIL"):
    sys.exit(3)
os.execv(sys.executable, [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_donor.py"),
                          os.environ["FAKE_DONOR_PORT"], os.environ["FAKE_LOG"]])
