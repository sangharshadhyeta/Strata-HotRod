#!/usr/bin/env python3
"""Outcome trainer for the donor demand gate and pool (the first policy: the spec's parameter vector, see params.py).

The loop is a (mu, lambda) evolution strategy with SPSA-style paired perturbations (es.py); every trial is one serving
run of the 35B host with one spec, scored on verifiable questions by the reward rules in rules.py.  Everything is written
to the LEDGER (jsonl); a restarted trainer replays the ledger and continues.

Subcommands
  make-sets   writes TRAIN, TEST and the first validation blocks as jsonl, checks the splits are disjoint.
  run         the loop.  Needs --runner gate (the real 8095 engine; takes the 8095 lock for the whole run, see
              trial_arm.sh) or --runner fake (the stub engine: no GPU, no lock, the ledger must not be the real one).
  status      prints the ledger's summary (generations, verdicts, elite, test).

Run order inside 'run': baseline on TRAIN (host alone; the calibration check and the reference lengths), then per
generation: 2*lam_pairs trials on TRAIN, removal, parents, recombination; a candidate that beats the elite on TRAIN is
re-checked on a FRESH validation block against the incumbent (host alone, or the elite) with a paired test; the elite
changes only when the candidate wins that check.  At the end (not after a stop file) the TEST split is run once for host
alone and for the elite.  The stop file <run dir>/STOP ends the run cleanly (the server is restored).
"""
import argparse
import fcntl
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import budget as BG        # noqa: E402
import es as ESM            # noqa: E402
import ledger as LG        # noqa: E402
import params as PR        # noqa: E402
import problems as PB      # noqa: E402
import results as RS       # noqa: E402
import rules as RU         # noqa: E402

DEFAULT_LEDGER = "/mnt/nvme/strata-data/qdh/train/ledger.jsonl"
LOCK_FILE = "/root/.claude/jobs/743230e4/tmp/8095.lock"          # the same lock file the gate scripts flock (common.sh)
STOP_SCRIPT = "/root/.claude/jobs/743230e4/tmp/stop_8095.sh"
TRIAL_ARM = os.path.join(HERE, "trial_arm.sh")
FAKE_SERVER = os.path.join(HERE, "fake_server.py")
UNBOUNDED = os.path.normpath(os.path.join(HERE, "..", "gate", "unbounded_ask.py"))
OVERHEAD_S = 900           # per trial beyond the questions: two server starts and the checks (the hard cap adds it)
SPENT_KINDS = ("baseline", "trial", "check", "test")
TEST_CAP_S = 600.0         # TEST is the panel's protocol: the 10-minute limit, always
CAP_MIN_S, CAP_MAX_S = 120.0, 600.0   # the question cap range (the reward does not change with it: see the notes)


def log(msg):
    print("[%s] %s" % (time.strftime("%F %T"), msg), flush=True)


# ---------------------------------------------------------------------------------------------------- runners
class GateRunner:
    """The real engine: trial_arm.sh on 8095 (the gate machinery).  The run holds the 8095 lock (flock) from acquire to
    release; trial_arm.sh does not take it."""
    kind = "gate"

    def __init__(self, run_dir, tree, max_tokens):
        self.run_dir, self.tree, self.max_tokens = run_dir, tree, max_tokens
        self.fd = None

    def acquire(self, wait):
        self.fd = os.open(LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            os.close(self.fd)
            self.fd = None
            raise SystemExit("8095 lock is held by another job: not waiting (pass --wait-lock to wait)")
        log("8095 lock held for the run (flock %s)" % LOCK_FILE)

    def release(self):
        if self.fd is not None:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None
            log("8095 lock released")

    def command(self, tag, spec, qfile, n, cap_s):
        """(argv, hard cap in s) of one session: the questions at cap_s each, the arm total n * cap_s."""
        arm_s = n * cap_s
        cmd = ["bash", TRIAL_ARM, "trial", tag, spec or "none", qfile, self.run_dir, self.tree,
               str(self.max_tokens), str(cap_s), str(arm_s)]
        return cmd, arm_s + OVERHEAD_S

    def run(self, tag, spec, qfile, n, out_dir, cap_s):
        cmd, cap = self.command(tag, spec, qfile, n, cap_s)
        os.makedirs(out_dir, exist_ok=True)
        t0 = time.time()
        with open(os.path.join(out_dir, "runner.log"), "a") as lf:
            p = subprocess.Popen(cmd, start_new_session=True, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)
            try:
                p.wait(timeout=cap)
            except subprocess.TimeoutExpired:
                log("trial %s exceeded its hard cap (%d s): stopping 8095 cleanly, then the group" % (tag, cap))
                subprocess.run(["bash", STOP_SCRIPT], stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                               timeout=300)
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                    p.wait(timeout=60)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    p.wait()
        return time.time() - t0

    def end(self):
        subprocess.run(["bash", TRIAL_ARM, "end", self.run_dir], stdin=subprocess.DEVNULL, timeout=3600)


class FakeRunner:
    """The stub engine (fake_server.py) with the same client (unbounded_ask.py).  No GPU, no lock, no 8095."""
    kind = "fake"

    def __init__(self, run_dir, max_tokens, seed, time_scale):
        self.run_dir, self.max_tokens = run_dir, max_tokens
        self.seed, self.time_scale = seed, time_scale

    def acquire(self, wait):
        log("fake engine: no GPU, no lock")

    def release(self):
        pass

    def end(self):
        pass

    def run(self, tag, spec, qfile, n, out_dir, cap_s):
        os.makedirs(out_dir, exist_ok=True)
        port = _free_port()
        log_path = os.path.join(out_dir, "fake_log.txt")
        eng_out = os.path.join(out_dir, "fake_out.txt")
        open(eng_out, "a").close()
        t0 = time.time()
        srv = subprocess.Popen([sys.executable, FAKE_SERVER, "--port", str(port), "--questions", qfile,
                                "--spec", spec or "none", "--seed", str(self.seed), "--tag", tag, "--log", log_path,
                                "--time-scale", str(self.time_scale)], stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            _wait_port(port, 30.0)
            cmd = [sys.executable, "-I", UNBOUNDED, "--url", "http://127.0.0.1:%d" % port, "--questions", qfile,
                   "--arm", tag, "--out", os.path.join(out_dir, "res.json"), "--max-tokens", str(self.max_tokens),
                   "--per-question-s", str(cap_s), "--arm-s", str(n * cap_s), "--timeout", "60",
                   "--progress-s", "60", "--end-wait-s", "5", "--engine-out", eng_out, "--engine-log", log_path]
            subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=open(os.path.join(out_dir, "client.log"), "w"),
                           stderr=subprocess.STDOUT, timeout=n * cap_s + OVERHEAD_S)
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=10)
            except subprocess.TimeoutExpired:
                srv.kill()
        return time.time() - t0


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _wait_port(port, timeout):
    t_end = time.time() + timeout
    while time.time() < t_end:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("fake engine did not listen on %d" % port)


# ---------------------------------------------------------------------------------------------------- state
class State:
    """Everything the loop needs, rebuilt by replaying the ledger (the ledger is the only memory).  recs is the ledger's
    list; emit() appends a record to the ledger and to recs."""

    def __init__(self, es, ledger, recs):
        self.es = es
        self.ledger = ledger
        self.recs = list(recs)
        self.baselines = {}        # set -> [baseline record, ...] (one per repeat)
        self.trials = {}           # gen -> {trial: record}
        self.gens = {}             # gen -> record (closed generations)
        self.checks = []           # every check record
        self.elite = None          # {'trial', 'u', 'spec', 'reward', 'val_reward', 'block'}
        self.test = None

    def replay(self):
        for r in self.recs:
            k = r.get("kind")
            if k == "baseline":
                self.baselines.setdefault(r["set"], []).append(r)
            elif k == "trial":
                self.trials.setdefault(r["gen"], {})[r["trial"]] = r
            elif k == "gen":
                self.gens[r["gen"]] = r
                self.es.update(r["parents"])
            elif k == "check":
                self.checks.append(r)
                if r.get("accepted"):
                    self.elite = r["elite"]
            elif k == "test":
                self.test = r

    def emit(self, rec):
        rec = self.ledger.append(rec)
        self.recs.append(rec)
        return rec

    def next_gen(self):
        g = 0
        while g in self.gens:
            g += 1
        return g

    def spent_s(self):
        return sum(float(r.get("wall_s") or 0.0) for r in self.recs if r.get("kind") in SPENT_KINDS)

    def trial_walls(self):
        return [float(r["wall_s"]) for g in self.trials.values() for r in g.values()
                if r.get("verdict") == "kept" or str(r.get("verdict", "")).startswith("removed")]

    def n_trials(self):
        return sum(len(g) for g in self.trials.values())


def rows_from_record(rec):
    """{id: row} from a stored baseline record (the same shape as a result file's rows)."""
    return {q["id"]: {"status": q["status"], "finish_reason": q["finish"], "completion_tokens": q["tokens"],
                      "content": q["content"], "wall_s": q["wall_s"]} for q in rec["per_q"]}


def base_refs(state, set_name):
    return RS.refs_from_baselines([rows_from_record(b) for b in state.baselines.get(set_name, [])])


def base_mean_and_per_q(state, set_name, questions):
    """(mean reward of host alone on these questions, {id: mean reward}, mean solve rate), over the repeats of the set."""
    recs = state.baselines.get(set_name, [])
    if not recs:
        return None, {}, None
    refs = base_refs(state, set_name)
    per_id, solves = {}, []
    for b in recs:
        pq = RS.score(questions, rows_from_record(b), refs)
        solves.append(RS.solve_rate(pq))
        for q in pq:
            if q["reward"] is not None:
                per_id.setdefault(q["id"], []).append(q["reward"])
    per_q_mean = {k: sum(v) / len(v) for k, v in per_id.items()}
    if len(per_q_mean) != len(questions):
        return None, per_q_mean, None
    mean = sum(per_q_mean[q["id"]] for q in questions) / len(questions)
    return mean, per_q_mean, sum(solves) / len(solves)


# ---------------------------------------------------------------------------------------------------- trainer
def resolve_mix(args):
    """The per-question (family, level) list of TRAIN and VALIDATION: --train-mix when given; otherwise the default K=6 mix
    when the cap is 180 s or less, K is 6 and no --level is given; otherwise None (one level for all)."""
    if args.train_mix:
        mix = PB.parse_mix(args.train_mix)
        if len(mix) != args.train_k:
            raise SystemExit("--train-mix has %d entries but --train-k is %d" % (len(mix), args.train_k))
        return mix
    if args.level is None and args.train_k == len(PB.DEFAULT_MIX_K6) and args.question_cap_s <= 180:
        return PB.DEFAULT_MIX_K6
    return None


class Trainer:
    def __init__(self, args, runner, ledger, writer):
        self.a = args
        self.runner = runner
        self.ledger = ledger
        self.writer = writer
        self.run_dir = args.run_dir
        self.qdir = os.path.join(self.run_dir, "questions")
        if not CAP_MIN_S <= args.question_cap_s <= CAP_MAX_S:
            raise SystemExit("question cap %s s is outside [%d, %d]" % (args.question_cap_s, CAP_MIN_S, CAP_MAX_S))
        self.mix = resolve_mix(args)
        self.level = "mix" if self.mix else (args.level or ("cheap" if args.question_cap_s <= 180 else "hard"))
        self.train = PB.make_train(args.train_k, self.level if not self.mix else "hard", self.mix)
        self.test = PB.make_test(args.test_gen_k)          # TEST: hard level, 600 s cap, always
        PB.check_disjoint(self.train, [PB.make_val_block(0, args.val_k, "hard", self.mix)], self.test)
        os.makedirs(self.qdir, exist_ok=True)
        self.val0 = PB.make_val_block(0, args.val_k, "hard" if self.mix else self.level, self.mix)
        self.qfile = {"train": PB.write_jsonl(self.train, os.path.join(self.qdir, "train.jsonl")),
                      "test": PB.write_jsonl(self.test, os.path.join(self.qdir, "test.jsonl")),
                      "val0": PB.write_jsonl(self.val0, os.path.join(self.qdir, "val00.jsonl"))}

    def stop_requested(self):
        if os.path.exists(os.path.join(self.run_dir, "STOP")):
            log("STOP file found: stopping cleanly")
            return True
        return False

    def budget_left_s(self, state):
        return self.a.time_budget_hours * 3600.0 - state.spent_s()

    def expected_trial_s(self, state):
        walls = state.trial_walls()
        return statistics.median(walls) if walls else self.a.train_k * self.a.question_cap_s

    def cap_for(self, set_name):
        return TEST_CAP_S if set_name == "test" else float(self.a.question_cap_s)

    def run_questions(self, tag, spec, items, qfile, cap_s):
        out = os.path.join(self.run_dir, "trials", tag)
        wall = self.runner.run(tag, spec, qfile, len(items), out, cap_s)   # the runner's own wall time (server start included)
        return RS.load_rows(os.path.join(out, "res.json")), float(wall), out

    def run_baseline(self, state, set_name, items, qfile, repeat):
        tag = "base_%s_r%d" % (set_name.replace(":", "_"), repeat)
        rows, wall, out = self.run_questions(tag, None, items, qfile, self.cap_for(set_name))
        per_q = []
        for q in items:
            r = rows.get(q["id"]) or {}
            content = r.get("content") or ""
            per_q.append({"id": q["id"], "status": r.get("status", "NOT_RUN"), "finish": r.get("finish_reason"),
                          "tokens": r.get("completion_tokens"), "content": content, "wall_s": r.get("wall_s"),
                          "answer": RU.extract_answer(content), "expected": q["answer"]})
        rec = state.emit({"kind": "baseline", "set": set_name, "repeat": repeat, "tag": tag,
                          "wall_s": round(wall, 1), "per_q": per_q, "out": out})
        state.baselines.setdefault(set_name, []).append(rec)
        return rec

    def run_spec_on(self, tag, spec, items, qfile, refs, set_name):
        """One set of questions under one spec; a void result is re-run once.  Returns (per_q, wall, retried)."""
        rows, wall, _out = self.run_questions(tag, spec, items, qfile, self.cap_for(set_name))
        per_q = RS.score(items, rows, refs)
        retried = False
        if RS.has_void(per_q):
            retried = True
            rows2, wall2, _o = self.run_questions(tag + "_retry", spec, items, qfile, self.cap_for(set_name))
            wall += wall2
            per_q2 = RS.score(items, rows2, refs)
            if not RS.has_void(per_q2):
                per_q = per_q2
        return per_q, wall, retried

    def eval_trial(self, state, gen, p, base_mean):
        tag = p["trial"]
        phys = self.writer.phys_from_unit(p["u"])
        base = {"kind": "trial", "gen": gen, "trial": tag, "set": "train", "u": p["u"], "phys": phys,
                "pair": p["pair"], "sign": p["sign"], "sigma": p["sigma"], "runner": self.runner.kind}
        try:
            spec = self.writer.spec_for(phys, tag)
        except (PR.InvalidSpec, PR.PendingKey, PR.UnknownKey) as e:
            base.update({"spec": None, "per_q": [], "reward": None, "base_mean": base_mean,
                         "verdict": "invalid:%s" % e, "wall_s": 0.0, "retried": False})
            return state.emit(base)
        per_q, wall, retried = self.run_spec_on(tag, spec, self.train, self.qfile["train"], base_refs(state, "train"), "train")
        verdict, reward = RU.verdict(per_q, base_mean)
        base.update({"spec": spec, "out": os.path.join(self.run_dir, "trials", tag), "per_q": per_q, "reward": reward,
                     "base_mean": base_mean, "verdict": verdict, "wall_s": round(wall, 1), "retried": retried})
        return state.emit(base)

    def check_candidate(self, state, gen, cand):
        """Fresh validation block b.  Host alone (if not yet run on the block), the incumbent (the elite, or host alone
        again) and the candidate, all on the same questions.  Accept when the mean paired difference of the candidate to
        the incumbent is above accept_z times its standard error (and above zero)."""
        b = len(state.checks) + 1              # the next FRESH validation block; block 0 is the start baseline only
        items = PB.make_val_block(b, self.a.val_k, "hard" if self.mix else self.level, self.mix)
        qfile = PB.write_jsonl(items, os.path.join(self.qdir, "val%02d.jsonl" % b))
        set_name = "val:%d" % b
        if not state.baselines.get(set_name):
            self.run_baseline(state, set_name, items, qfile, 0)
        refs = base_refs(state, set_name)
        host_per_q = RS.score(items, rows_from_record(state.baselines[set_name][0]), refs)
        cand_per_q, wall_c, _r = self.run_spec_on("chk_b%02d_cand_%s" % (b, cand["trial"]), cand["spec"], items, qfile, refs,
                                                  set_name)
        if state.elite is None:
            inc_name, inc_per_q, wall_i = "host_alone", host_per_q, 0.0
        else:
            inc_name = state.elite["trial"]
            inc_per_q, wall_i, _r = self.run_spec_on("chk_b%02d_inc" % b, state.elite["spec"], items, qfile, refs, set_name)
        bad = RS.has_void(cand_per_q) or RS.has_void(inc_per_q)
        m, se = (None, None) if bad else RU.paired_se([c["reward"] - i["reward"] for c, i in zip(cand_per_q, inc_per_q)])
        accepted = (not bad) and m is not None and m > max(0.0, self.a.accept_z * (se or 0.0))
        rec = {"kind": "check", "gen": gen, "block": b, "candidate": cand["trial"], "incumbent": inc_name,
               "cand_per_q": cand_per_q, "inc_per_q": inc_per_q, "host_per_q": host_per_q,
               "diff_mean": m, "diff_se": se, "accepted": bool(accepted), "wall_s": round(wall_c + wall_i, 1)}
        if accepted:
            rec["elite"] = {"trial": cand["trial"], "u": cand["u"], "spec": cand["spec"], "reward": cand["reward"],
                            "val_reward": RU.mean_reward(cand_per_q), "block": b}
        rec = state.emit(rec)
        state.checks.append(rec)
        if accepted:
            state.elite = rec["elite"]
        return rec

    def run_test(self, state):
        """The TEST split, once: host alone, and the elite if there is one.  Never read by the optimiser."""
        if not state.baselines.get("test"):
            self.run_baseline(state, "test", self.test, self.qfile["test"], 0)
        refs = base_refs(state, "test")
        host_pq = RS.score(self.test, rows_from_record(state.baselines["test"][0]), refs)
        out = {"kind": "test", "host_alone_per_q": host_pq, "host_alone_mean": RU.mean_reward(host_pq),
               "host_alone_solve": RS.solve_rate(host_pq), "elite": None, "elite_mean": None, "elite_solve": None,
               "wall_s": 0.0}
        if state.elite is not None:
            pq, wall, _r = self.run_spec_on("test_elite", state.elite["spec"], self.test, self.qfile["test"], refs, "test")
            out.update({"elite": state.elite["trial"], "elite_u": state.elite["u"], "elite_per_q": pq,
                        "elite_mean": RU.mean_reward(pq), "elite_solve": RS.solve_rate(pq), "wall_s": round(wall, 1)})
        state.test = state.emit(out)
        return state.test

    def run(self):
        recs = self.ledger.read()
        if self.ledger.skipped:
            log("ledger: %d torn line(s) skipped" % self.ledger.skipped)
        if "test" in {r.get("kind") for r in recs}:
            raise SystemExit("this ledger already has a TEST record for this run: test is used once; start a new run dir")
        es = ESM.ES(self.writer.defaults_unit(), self.a.sigma0, self.a.lam_pairs, seed=self.a.seed,
                    decay=self.a.decay, sigma_min=self.a.sigma_min)
        state = State(es, self.ledger, recs)
        state.replay()
        if not recs:
            state.emit({"kind": "run", "mode": self.runner.kind, "run_dir": self.run_dir,
                        "args": {k: v for k, v in vars(self.a).items() if k != "cmd"}})
        if not state.baselines.get("train"):
            log("baseline on TRAIN (host alone, %d repeat(s))" % self.a.baseline_repeats)
            for r in range(self.a.baseline_repeats):
                self.run_baseline(state, "train", self.train, self.qfile["train"], r)
        if not state.baselines.get("val:0"):
            log("baseline VALIDATION block 0 (host alone: reference lengths for that block; never used for a choice)")
            self.run_baseline(state, "val:0", self.val0, self.qfile["val0"], 0)
        base_mean, _pq, solve = base_mean_and_per_q(state, "train", self.train)
        if base_mean is None:
            raise SystemExit("the TRAIN baseline has no complete scored result (a void run): see trials/base_train_r0/ "
                             "(runner.log, client.log); nothing was trained")
        log("baseline TRAIN: host-alone mean reward %.3f, solve rate (right and in time) %.2f" % (base_mean, solve))
        if not (self.a.calib_lo <= solve <= self.a.calib_hi) and not self.a.allow_off_calibration:
            log("CALIBRATION: solve rate %.2f is outside [%.2f, %.2f]: the question level does not fit the 10-minute limit. "
                "Refusing to train (re-make the sets, or pass --allow-off-calibration)." % (solve, self.a.calib_lo, self.a.calib_hi))
            return state
        trials_left = self.a.max_trials - state.n_trials()
        gen = state.next_gen()
        stopped = False
        while gen < self.a.max_gens and not stopped:
            if self.stop_requested():
                stopped = True
                break
            props = es.proposals(gen)
            base_mean, _pq, _s = base_mean_and_per_q(state, "train", self.train)
            for p in props:
                if p["trial"] in state.trials.get(gen, {}):
                    continue
                if self.stop_requested():
                    stopped = True
                    break
                if trials_left <= 0:
                    log("max trials (%d) reached" % self.a.max_trials)
                    stopped = True
                    break
                if self.budget_left_s(state) < self.expected_trial_s(state):
                    log("time budget: %.0f s left, a trial needs about %.0f s: stopping"
                        % (self.budget_left_s(state), self.expected_trial_s(state)))
                    stopped = True
                    break
                rec = self.eval_trial(state, gen, p, base_mean)
                state.trials.setdefault(gen, {})[p["trial"]] = rec
                trials_left -= 1
                log("gen %d %s: %s, reward %s (host alone %.3f)" % (
                    gen, p["trial"], rec["verdict"],
                    "%.3f" % rec["reward"] if rec["reward"] is not None else "-", base_mean))
            done = state.trials.get(gen, {})
            if any(p["trial"] not in done for p in props):
                break
            kept = [{"trial": r["trial"], "u": r["u"], "reward": r["reward"], "spec": r["spec"]}
                    for r in done.values() if r["verdict"] == "kept"]
            cands = sorted(kept, key=lambda t: -t["reward"])
            if cands and (state.elite is None or cands[0]["reward"] > state.elite["reward"]) \
                    and not any(c["gen"] == gen for c in state.checks):
                if self.stop_requested():
                    break
                chk = self.check_candidate(state, gen, cands[0])
                log("gen %d check of %s on fresh block %d: accepted %s, diff %s se %s" % (
                    gen, cands[0]["trial"], chk["block"], chk["accepted"],
                    _fmt(chk["diff_mean"]), _fmt(chk["diff_se"])))
            parents = RU.select_parents(
                [{"trial": k["trial"], "u": k["u"], "reward": k["reward"]} for k in kept], self.a.mu_frac,
                None if state.elite is None else {"trial": state.elite["trial"], "u": state.elite["u"],
                                                   "reward": state.elite["reward"]})
            mean = es.update(parents)
            pdiff = ESM.pair_differences([{"pair": r["pair"], "sign": r["sign"], "sigma": r["sigma"],
                                           "reward": r["reward"]} for r in done.values()])
            kinds = {}
            for r in done.values():
                key = r["verdict"].split(":")[0]
                kinds[key] = kinds.get(key, 0) + 1
            rec = state.emit({"kind": "gen", "gen": gen, "sigma": es.sigma_at(gen), "mean_u": mean,
                              "n_trials": len(done), "verdicts": kinds,
                              "parents": [{"trial": p["trial"], "u": p["u"], "reward": p["reward"]} for p in parents],
                              "pair_diffs": {str(k): round(v, 4) for k, v in pdiff.items()},
                              "elite": state.elite})
            state.gens[gen] = rec
            log("gen %d closed: %d trials, verdicts %s, %d parent(s), elite %s" % (
                gen, len(done), kinds, len(parents),
                "none" if state.elite is None else "%s (val %s)" % (state.elite["trial"], _fmt(state.elite["val_reward"]))))
            gen += 1
        if not stopped and not self.stop_requested() and not self.a.no_test and state.test is None:
            log("final TEST (host alone and the elite, once)")
            self.run_test(state)
        return state


def _fmt(x):
    return "-" if x is None else "%.3f" % x


def summary(recs):
    out = {"trials": 0, "verdicts": {}, "gens": 0, "elite": None, "test": None, "checks": 0}
    for r in recs:
        if r.get("kind") == "trial":
            out["trials"] += 1
            v = r.get("verdict", "?").split(":")[0]
            out["verdicts"][v] = out["verdicts"].get(v, 0) + 1
        elif r.get("kind") == "gen":
            out["gens"] += 1
        elif r.get("kind") == "check":
            out["checks"] += 1
            if r.get("accepted"):
                out["elite"] = r["elite"]
        elif r.get("kind") == "test":
            out["test"] = {k: r.get(k) for k in ("host_alone_mean", "host_alone_solve", "elite", "elite_mean", "elite_solve")}
    return out


# ---------------------------------------------------------------------------------------------------- main
def build_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("make-sets")
    s.add_argument("--out", required=True)
    s.add_argument("--train-k", type=int, default=6)
    s.add_argument("--val-k", type=int, default=6)
    s.add_argument("--level", choices=PB.LEVEL_CHOICES, default="cheap")
    s.add_argument("--train-mix", default=None, help="family:level,... one per question (default: the K=6 mix at cap <= 180)")
    s.add_argument("--test-gen-k", type=int, default=8)
    s.add_argument("--val-blocks", type=int, default=3)
    r = sub.add_parser("run")
    r.add_argument("--runner", choices=["gate", "fake"], required=True)
    r.add_argument("--run-dir", required=True)
    r.add_argument("--ledger", default=DEFAULT_LEDGER)
    r.add_argument("--tree", default="", help="the binary tree of the trial server (gate runner): the build with the pool")
    r.add_argument("--confirm-8095", action="store_true", help="required for --runner gate: the run uses the 8095 GPU")
    r.add_argument("--wait-lock", action="store_true")
    r.add_argument("--train-k", type=int, default=6)
    r.add_argument("--val-k", type=int, default=6)
    r.add_argument("--test-gen-k", type=int, default=8)
    r.add_argument("--question-cap-s", type=float, default=600.0,
                   help="the per-question limit of TRAIN and VALIDATION (120-600 s); TEST is always 600 s")
    r.add_argument("--level", choices=PB.LEVEL_CHOICES, default=None,
                   help="one size level for all TRAIN and VALIDATION questions (default: the K=6 mix at cap 180 s, else hard)")
    r.add_argument("--train-mix", default=None,
                   help="per-question family:level list, one entry per training question (overrides --level)")
    r.add_argument("--max-tokens", type=int, default=200000)
    r.add_argument("--max-trials", type=int, default=20)
    r.add_argument("--max-gens", type=int, default=100)
    r.add_argument("--time-budget-hours", type=float, default=8.0)
    r.add_argument("--lam-pairs", type=int, default=3)
    r.add_argument("--mu-frac", type=float, default=0.25)
    r.add_argument("--sigma0", type=float, default=0.25)
    r.add_argument("--decay", type=float, default=0.8)
    r.add_argument("--sigma-min", type=float, default=0.05)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--accept-z", type=float, default=1.0)
    r.add_argument("--baseline-repeats", type=int, default=1)
    r.add_argument("--calib-lo", type=float, default=0.25)
    r.add_argument("--calib-hi", type=float, default=0.75)
    r.add_argument("--allow-off-calibration", action="store_true")
    r.add_argument("--no-test", action="store_true")
    r.add_argument("--fake-time-scale", type=float, default=0.0001)
    r.add_argument("--fake-seed", default="0")
    e = sub.add_parser("estimate", help="trials per night for the options (no engine)")
    e.add_argument("--hours", type=float, default=8.0)
    e.add_argument("--train-k", type=int, default=6)
    e.add_argument("--question-cap-s", type=float, default=180.0)
    e.add_argument("--tokens", type=float, default=5000.0, help="median completion tokens per question (a probe measures it)")
    e.add_argument("--tok-s", type=float, default=BG.TOK_S)
    e.add_argument("--start-s", type=float, default=BG.START_S, help="server start (NOT measured: a placeholder)")
    e.add_argument("--lam-pairs", type=int, default=2)
    st = sub.add_parser("status")
    st.add_argument("--ledger", default=DEFAULT_LEDGER)
    return ap.parse_args(argv)


def main(argv):
    a = build_args(argv)
    if a.cmd == "make-sets":
        mix = PB.parse_mix(a.train_mix) if a.train_mix else None
        train = PB.make_train(a.train_k, a.level, mix)
        test = PB.make_test(a.test_gen_k)
        vals = [PB.make_val_block(b, a.val_k, a.level, mix) for b in range(a.val_blocks)]
        PB.check_disjoint(train, vals, test)
        PB.write_jsonl(train, os.path.join(a.out, "train.jsonl"))
        PB.write_jsonl(test, os.path.join(a.out, "test.jsonl"))
        for b, v in enumerate(vals):
            PB.write_jsonl(v, os.path.join(a.out, "val%02d.jsonl" % b))
        log("sets written to %s: train %d, test %d, validation blocks %d x %d; splits disjoint"
            % (a.out, len(train), len(test), len(vals), a.val_k))
        return 0
    if a.cmd == "estimate":
        est = BG.estimate(a.hours, a.train_k, min(a.question_cap_s, CAP_MAX_S), a.tokens, a.tok_s, a.start_s, a.lam_pairs)
        est["tokens_for_30_trials"] = round(BG.max_tokens_for(30, a.hours, a.train_k, min(a.question_cap_s, CAP_MAX_S),
                                                             a.tok_s, a.start_s, a.lam_pairs), 0)
        est["assumptions"] = ("one start per session; one check per generation (2.5 sessions); TRAIN and block 0 host-alone "
                              "sessions; median tokens as given; the start time is a placeholder until measured")
        print(json.dumps(est, indent=1))
        return 0
    if a.cmd == "status":
        recs = LG.Ledger(a.ledger).read()
        print(json.dumps(summary(recs), indent=1, default=str))
        return 0
    # run
    if a.runner == "fake":
        if os.path.abspath(a.ledger) == os.path.abspath(DEFAULT_LEDGER):
            raise SystemExit("refused: the fake runner must not write the real ledger; pass --ledger in a scratch dir")
        runner = FakeRunner(a.run_dir, a.max_tokens, a.fake_seed, a.fake_time_scale)
    else:
        if not a.confirm_8095:
            raise SystemExit("refused: the gate runner uses the 8095 GPU; pass --confirm-8095 when the user says it is free")
        if not a.tree:
            raise SystemExit("refused: --tree (the build with the donor pool) is required")
        runner = GateRunner(a.run_dir, a.tree, a.max_tokens)
    os.makedirs(a.run_dir, exist_ok=True)
    writer = PR.SpecWriter(os.path.join(a.run_dir, "specs"))
    trainer = Trainer(a, runner, LG.Ledger(a.ledger), writer)
    try:
        runner.acquire(a.wait_lock)
        state = trainer.run()
        log("summary: %s" % json.dumps(summary(LG.Ledger(a.ledger).read()), default=str))
        return 0
    finally:
        runner.end()
        runner.release()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
