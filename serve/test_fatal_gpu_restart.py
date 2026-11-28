"""serve/test_fatal_gpu_restart.py: #4350.  After a fatal GPU error the DeepSeek engine ends itself (ERR fatal GPU error: ...) and the
server starts it again on the next request; three such deaths within ten minutes stop the restarts with a plain 503 text.
The bookkeeping tests are CPU only, on stand-ins; the last test runs a fake engine process over a real pipe (no GPU)."""
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server as S  # noqa: E402
from serve.test_server import ByteTokenizer  # noqa: E402

FATAL = "fatal GPU error: cudaStreamSynchronize(s): an illegal memory access was encountered"

# a fake engine: its first GEN dies with the engine's own fatal ERR line and exits with code 3; the next start answers
FAKE = r'''
import sys
from pathlib import Path
state = Path(sys.argv[sys.argv.index('--state') + 1])
print('READY 4096 stop', flush=True)
for line in sys.stdin:
    if line.startswith('QUIT'):
        break
    if line.startswith(('GEN', 'BGEN')):
        if not state.exists():
            state.write_text('the first GEN died')
            print('ERR ' + "''' + FATAL + r'''", flush=True)
            sys.exit(3)
        print('T 90\nDONE 1 1 0 1 stop', flush=True)
'''


def stand_in(pid, last_err):
    return types.SimpleNamespace(engine=types.SimpleNamespace(last_err=last_err, proc=types.SimpleNamespace(pid=pid)))


class FatalGpuRestart(unittest.TestCase):
    def note(self, svc, code=3):
        S.Service._note_fatal_gpu_exit.__get__(svc)(code)

    def make(self, pid, err=FATAL):
        svc = stand_in(pid, err)
        svc.FATAL_GPU_MAX = S.Service.FATAL_GPU_MAX
        svc.FATAL_GPU_WINDOW_S = S.Service.FATAL_GPU_WINDOW_S
        return svc

    def test_one_fatal_death_is_restarted_with_one_plain_line(self):
        svc = self.make(100)
        self.note(svc)                      # no exception: the caller goes on to restart the engine
        self.assertEqual(len(svc._fatal_gpu_times), 1)

    def test_an_ordinary_death_is_not_counted(self):
        svc = self.make(100, err="the engine ran out of memory")
        for pid in range(10):
            svc.engine.proc.pid = pid
            self.note(svc)
        self.assertFalse(svc.__dict__.get("_fatal_gpu_times"))

    def test_the_same_death_seen_by_many_requests_counts_once(self):
        svc = self.make(100)
        for _ in range(8):
            self.note(svc)
        self.assertEqual(len(svc._fatal_gpu_times), 1)

    def test_three_fatal_deaths_in_ten_minutes_stop_the_restarts_and_say_so(self):
        svc = self.make(1)
        self.note(svc)
        svc.engine.proc.pid = 2
        self.note(svc)
        svc.engine.proc.pid = 3
        with self.assertRaises(S.EngineDied) as cm:
            self.note(svc)
        self.assertIn("3 times in 10 minutes", str(cm.exception))
        self.assertIn("not started again", str(cm.exception))
        with self.assertRaises(S.EngineDied):          # the same dead engine asked again: still refused
            self.note(svc)

    def test_after_the_window_it_tries_again(self):
        svc = self.make(1)
        self.note(svc)
        svc.engine.proc.pid = 2
        self.note(svc)
        svc._fatal_gpu_times[:] = [t - S.Service.FATAL_GPU_WINDOW_S - 1 for t in svc._fatal_gpu_times]
        svc.engine.proc.pid = 3
        self.note(svc)                      # the two old ones aged out: only this one counts

    def test_the_request_in_flight_fails_as_an_engine_death_not_a_bad_request(self):
        eng = types.SimpleNamespace(last_err=None, ended=False)
        with self.assertRaises(S.EngineDied) as cm:
            S.StrataEngine._raise_if_fatal_gpu(eng, "ERR " + FATAL)
        self.assertIn("illegal memory access", str(cm.exception))
        self.assertTrue(eng.ended)                                  # the next request starts the engine at once
        self.assertTrue(eng.last_err.startswith("fatal GPU error"))

    def test_an_ordinary_engine_error_stays_a_bad_request(self):
        eng = types.SimpleNamespace(last_err=None, ended=False)
        S.StrataEngine._raise_if_fatal_gpu(eng, "ERR the prompt (9 tokens) and max_new 5 are more than the context 8")   # no exception
        self.assertFalse(eng.ended)

    def test_the_death_note_names_the_fatal_error(self):
        eng = S.StrataEngine.__new__(S.StrataEngine)
        eng.silent_note = None
        eng.last_err = FATAL
        eng.log_path = None
        eng.proc = None
        self.assertIn("graphics card reported a fatal error", eng.death_note())


class FatalGpuRestartOverPipe(unittest.TestCase):
    """The real path: the engine's ERR line is read by a request (400 would be wrong), the engine is ended, the next request
    starts it again and the guard counts the death once."""

    def setUp(self):
        if os.name == "nt":
            self.skipTest("the fake engine is a POSIX script here")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.script = self.root / "fake_engine.py"
        self.script.write_text("#!" + sys.executable + "\n" + FAKE)
        self.script.chmod(0o700)

    def test_fatal_gpu_error_is_an_engine_death_and_the_next_request_restarts_it(self):
        e = S.StrataEngine(str(self.script), ["--state", str(self.root / "state")])
        self.addCleanup(e.close)
        svc = S.Service(e, ByteTokenizer(), S.ChatTemplate(Path(S.__file__).parent / "chat_template.jinja"))
        with self.assertRaises(S.EngineDied):
            list(svc.run([1], False, [], 8, {}, threading.Event()))
        end = time.monotonic() + 2
        while e.alive() and time.monotonic() < end:
            time.sleep(0.01)
        self.assertFalse(e.alive())
        self.assertTrue(e.last_err.startswith("fatal GPU error"))
        result = list(svc.run([1], False, [], 8, {}, threading.Event()))   # starts the engine again
        self.assertEqual(result[-1][1]["completion_tokens"], 1)
        self.assertTrue(e.alive())
        self.assertEqual(len(svc.__dict__.get("_fatal_gpu_times", [])), 1)   # counted once


if __name__ == "__main__":
    unittest.main()
