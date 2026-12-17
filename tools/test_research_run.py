"""Offline test of tools/research_run.py against the server's mock engine (no GPU, no pack)."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import research_run  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402


class Recorder(MockEngine):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.samplings = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.samplings.append(dict(sampling))
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class ResearchRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = Recorder(tok, "an answer", max_context=8192)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.dir = tempfile.TemporaryDirectory()
        d = Path(cls.dir.name)
        (d / "doc.txt").write_text("The document. " * 40, encoding="utf-8")
        (d / "q.txt").write_text("What is it?\nWho wrote it?\n\nWhen?\n", encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.dir.cleanup()

    def go(self, *extra):
        d = Path(self.dir.name)
        out = d / "out.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = research_run.main(["--url", self.url, "--doc", str(d / "doc.txt"), "--questions", str(d / "q.txt"),
                                      "--json", str(out), *extra])
        return code, json.loads(out.read_text(encoding="utf-8")), buf.getvalue()

    def test_split_run_names_the_prefix_and_reports_every_question(self):
        self.engine.samplings.clear()
        code, out, text = self.go("--prefix", "on")
        self.assertEqual(code, 0, text)
        self.assertEqual([q["q"] for q in out["questions"]], [0, 1, 2])          # the blank line is skipped
        self.assertTrue(all(q["text"] for q in out["questions"]))
        self.assertEqual(len(self.engine.samplings), 3)
        for s in self.engine.samplings:
            self.assertEqual(s["strata_prefix"]["tokens"] > 0, True)               # resolved by the server
        self.assertIn("median first token", text)

    def test_prefix_off_and_the_joined_layout(self):
        self.engine.samplings.clear()
        self.go("--prefix", "off")
        self.assertTrue(all("strata_prefix" not in s for s in self.engine.samplings))
        self.engine.samplings.clear()
        code, out, _ = self.go("--prefix", "on", "--layout", "joined", "--parallel", "2")
        self.assertEqual(code, 0)
        self.assertTrue(all(s["strata_prefix"]["tokens"] > 0 for s in self.engine.samplings))

    def test_compare(self):
        d = Path(self.dir.name)
        self.go("--prefix", "off")
        (d / "a.json").write_text((d / "out.json").read_text(encoding="utf-8"), encoding="utf-8")
        self.go("--prefix", "on")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = research_run.main(["--compare", str(d / "a.json"), str(d / "out.json")])
        self.assertEqual(code, 0, buf.getvalue())
        self.assertIn("3 answers identical, 0 differ", buf.getvalue())

    def test_jsonl_questions_keep_id_answer_split_and_metadata(self):
        d = Path(self.dir.name)
        (d / "panel.jsonl").write_text(
            json.dumps({"id": "t1", "category": "a", "difficulty": "easy", "prompt": "What is it?", "answer": "7",
                        "token_need": 300}) + "\n" +
            json.dumps({"id": "t2", "category": "a", "difficulty": "easy", "prompt": "Who wrote it?", "answer": "x"}) + "\n",
            encoding="utf-8")
        buf = io.StringIO()
        out_path = d / "panel-out.json"
        with contextlib.redirect_stdout(buf):
            code = research_run.main(["--url", self.url, "--questions", str(d / "panel.jsonl"),
                                      "--json", str(out_path), "--max-tokens", "64"])
        self.assertEqual(code, 0, buf.getvalue())
        out = json.loads(out_path.read_text(encoding="utf-8"))
        rows = {r["id"]: r for r in out["questions"]}
        self.assertEqual(set(rows), {"t1", "t2"})
        self.assertEqual(rows["t1"]["answer"], "7")
        self.assertEqual(rows["t1"]["max_tokens"], 300)           # token_need raised the cap for that question
        self.assertEqual(rows["t2"]["max_tokens"], 64)
        self.assertIn(rows["t1"]["split"], ("fit", "heldout"))
        for r in rows.values():
            self.assertTrue(r["text"])
            self.assertEqual(r["content"] + r["reasoning_content"], r["text"])   # the mock streams its answer as reasoning
            self.assertIn("reasoning_content", r)
            self.assertEqual(r["reasoning_chars"], len(r["reasoning_content"]))
            self.assertIn("finish_reason", r)
            self.assertIn("completion_tokens", r)
            self.assertIn("timings", r)
        self.assertEqual(out["doc_chars"], 0)                     # no --doc: each question is sent alone
        self.assertTrue(all("strata_prefix" not in s for s in self.engine.samplings[-2:]))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            research_run.main(["--url", self.url, "--questions", str(d / "panel.jsonl"), "--split", "heldout",
                               "--json", str(d / "held.json")])
        held = json.loads((d / "held.json").read_text(encoding="utf-8"))
        self.assertEqual([r["id"] for r in held["questions"]],
                         [r["id"] for r in out["questions"] if r["split"] == "heldout"])


def leg_file(path, rows):
    Path(path).write_text(json.dumps({"questions": rows}), encoding="utf-8")
    return path


def row(qid, q, split, category, content, reasoning, finish="stop", answer=None):
    r = {"q": q, "id": qid, "split": split, "category": category, "difficulty": "easy", "content": content,
         "reasoning_chars": reasoning, "finish_reason": finish, "prompt_head": "Question %s?" % qid,
         "prompt_tail": "", "prompt_chars": 20}
    if answer is not None:
        r["answer"] = answer
    return r


class PanelSplit(unittest.TestCase):
    def test_split_is_stable_balanced_and_order_free(self):
        qs = [{"id": "a%d" % i, "category": "A"} for i in range(7)] + [{"id": "b%d" % i, "category": "B"} for i in range(4)]
        split = research_run.assign_splits(qs)
        self.assertEqual(split, research_run.assign_splits(list(reversed(qs))))     # no dependence on file order
        self.assertEqual(split, research_run.assign_splits(qs))                     # no randomness
        self.assertEqual(sum(1 for i in split if i.startswith("a") and split[i] == "heldout"), 3)   # 7 // 2
        self.assertEqual(sum(1 for i in split if i.startswith("b") and split[i] == "heldout"), 2)   # 4 // 2
        self.assertEqual(set(split.values()), {"fit", "heldout"})

    def test_load_questions_plain_and_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "q.txt"
            p.write_text('What is it?\n\n{"id": "x9", "prompt": "Two?", "answer": "2"}\n', encoding="utf-8")
            qs = research_run.load_questions(str(p))
            self.assertEqual([x["id"] for x in qs], ["q000", "x9"])
            self.assertEqual(qs[1]["answer"], "2")
            self.assertEqual([x["q"] for x in qs], [0, 1])
            p.write_text('{"id": "d", "prompt": "a"}\n{"id": "d", "prompt": "b"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                research_run.load_questions(str(p))


class PanelReviewTable(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.d = Path(self.td.name)

    def tearDown(self):
        self.td.cleanup()

    def test_review_sheet_flags_and_blank_template(self):
        d = self.d
        leg_file(d / "host.json", [row("d1", 0, "fit", "A", "reasoning\nANSWER: 34\n", 100, answer="100"),
                                   row("d2", 1, "heldout", "A", "ANSWER: 5", 100, answer="5")])
        leg_file(d / "donor.json", [row("d1", 0, "fit", "A", "no line here", 100, answer="100"),
                                    row("d2", 1, "heldout", "A", "...", 90, finish="length", answer="5")])
        leg_file(d / "hybrid.json", [row("d1", 0, "fit", "A", "ANSWER: 100", 400, answer="100"),
                                     row("d2", 1, "heldout", "A", "ANSWER: 5", 110, answer="5")])
        code = research_run.main(["review", leg("host", d / "host.json"), leg("donor", d / "donor.json"),
                                  leg("hybrid", d / "hybrid.json"), "--out", str(d / "review.md"),
                                  "--verdicts", str(d / "v.tsv")])
        self.assertEqual(code, 0)
        sheet = (d / "review.md").read_text(encoding="utf-8")
        self.assertIn("### d1  (A, easy, fit)", sheet)
        self.assertIn("**Expected answer (for reading only):** 100", sheet)
        self.assertIn("| host | 34 | stop | 100 |", sheet)                  # display: the text after the last ANSWER:
        self.assertIn("(no ANSWER line)", sheet)
        self.assertIn("THINK >3x median", sheet)                             # hybrid 400 > 3 x median 100 on d1
        self.assertIn("LENGTH", sheet)                                       # donor finished by length on d2
        lines = (d / "v.tsv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], "id\tleg\tverdict\tnote")
        self.assertEqual(len(lines), 1 + 2 * 3)
        self.assertEqual(lines[1], "d1\thost\t\t")
        (d / "v.tsv").write_text("kept\n", encoding="utf-8")
        research_run.main(["review", leg("host", d / "host.json"), "--out", str(d / "review.md"),
                           "--verdicts", str(d / "v.tsv")])
        self.assertEqual((d / "v.tsv").read_text(encoding="utf-8"), "kept\n")  # a reader's file is never overwritten

    def test_table_totals_by_split_and_lists(self):
        d = self.d
        leg_file(d / "host.json", [row("d1", 0, "fit", "A", "ANSWER: 1", 1), row("d2", 1, "heldout", "A", "ANSWER: 2", 1),
                                   row("d3", 2, "fit", "B", "ANSWER: 3", 1), row("d4", 3, "heldout", "B", "ANSWER: 4", 1)])
        leg_file(d / "donor.json", [row("d1", 0, "fit", "A", "ANSWER: 1", 1), row("d2", 1, "heldout", "A", "ANSWER: 2", 1),
                                    row("d3", 2, "fit", "B", "ANSWER: 3", 1), row("d4", 3, "heldout", "B", "ANSWER: 4", 1)])
        leg_file(d / "hybrid.json", [row("d1", 0, "fit", "A", "ANSWER: 1", 1), row("d2", 1, "heldout", "A", "ANSWER: 2", 1),
                                     row("d3", 2, "fit", "B", "ANSWER: 3", 1), row("d4", 3, "heldout", "B", "ANSWER: 4", 1)])
        (d / "v.tsv").write_text(TSV(
            ("d1", "host", "right"), ("d2", "host", "wrong"), ("d3", "host", "right"), ("d4", "host", "right"),
            ("d1", "donor", "wrong"), ("d2", "donor", "right"), ("d3", "donor", "right"), ("d4", "donor", "damaged"),
            ("d1", "hybrid", "right"), ("d2", "hybrid", "right"), ("d3", "hybrid", "wrong"), ("d4", "hybrid", "right")),
            encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = research_run.main(["table", leg("host", d / "host.json"), leg("donor", d / "donor.json"),
                                      leg("hybrid", d / "hybrid.json"), "--verdicts", str(d / "v.tsv"),
                                      "--host", "host", "--donor", "donor", "--hybrid", "hybrid"])
        text = buf.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("host         fit 2/2 [0]   heldout 1/2 [0]   all 3/4 [0]", text)
        self.assertIn("donor-win (donor right, host wrong or damaged): 1  d2", text)
        self.assertIn("control (host right and donor right): 1  d3", text)
        self.assertIn("disqualifying (host right, hybrid wrong or damaged): 1  d3", text)
        self.assertIn("hybrid-gain (host wrong or damaged, hybrid right): 1  d2", text)

    def test_table_counts_unjudged_and_refuses_bad_verdicts(self):
        d = self.d
        leg_file(d / "host.json", [row("d1", 0, "fit", "A", "ANSWER: 1", 1)])
        (d / "v.tsv").write_text("d1\thost\tmaybe\t\n", encoding="utf-8")
        with self.assertRaises(SystemExit):
            research_run.main(["table", leg("host", d / "host.json"), "--verdicts", str(d / "v.tsv")])
        (d / "v.tsv").write_text("d1\thost\t\t\n", encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            research_run.main(["table", leg("host", d / "host.json"), "--verdicts", str(d / "v.tsv")])
        self.assertIn("host         fit 0/0 [1]", buf.getvalue())


def leg(name, path):
    return "%s=%s" % (name, path)


def TSV(*rows):
    return "".join("%s\t%s\t%s\t\n" % r for r in rows)


if __name__ == "__main__":
    unittest.main()
