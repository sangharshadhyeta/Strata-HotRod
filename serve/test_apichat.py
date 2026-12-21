"""serve/test_apichat.py - the API chat view: the server's record of programs' requests (serve/apichat.py), against the mock engine.

    python -m unittest serve.test_apichat -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import apichat  # noqa: E402
from serve.apichat import ApiChats, request_messages  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CTX = 4096
ANSWER = "xy" * 300


def _http(base, path, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json", **(headers or {})},
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _chat_body(stream=False, **extra):
    return {"model": "strata", "messages": [{"role": "system", "content": "be brief"},
                                            {"role": "user", "content": "hello there"}],
            "max_tokens": 64, "stream": stream, **extra}


def _content_of(raw):
    """The answer text a streamed reply carried (its content deltas, in order)."""
    out = []
    for line in raw.decode().split("\n"):
        if line.startswith("data: ") and line != "data: [DONE]":
            out.append(json.loads(line[6:])["choices"][0]["delta"].get("content") or "")
    return "".join(out)


def _strip_ids(obj):
    """The response without what changes per request (ids, timestamps) so two replies can be compared."""
    if isinstance(obj, dict):
        return {k: _strip_ids(v) for k, v in obj.items() if k not in ("id", "created", "created_at", "timings")}
    if isinstance(obj, list):
        return [_strip_ids(v) for v in obj]
    return obj


class RequestCopy(unittest.TestCase):
    """What the record keeps of a request: the messages as sent, placeholders for what is not text."""

    def test_openai_parts_and_placeholders(self):
        req = {"messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "x"}}]},
            {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "lookup"}}]},
            {"role": "tool", "content": "42"},
        ]}
        got = request_messages("/v1/chat/completions", req)
        self.assertEqual(got, [{"role": "system", "text": "be brief"},
                               {"role": "user", "text": "look\n[image]"},
                               {"role": "assistant", "text": "[tool call: lookup]"},
                               {"role": "tool", "text": "42"}])

    def test_anthropic_system_and_blocks(self):
        req = {"system": [{"type": "text", "text": "sys"}],
               "messages": [{"role": "user", "content": [{"type": "text", "text": "a"},
                                                         {"type": "image", "source": {}}]},
                            {"role": "assistant", "content": [{"type": "tool_use", "name": "f", "input": {}}]},
                            {"role": "user", "content": [{"type": "tool_result", "content": "done"}]}]}
        got = request_messages("/v1/messages", req)
        self.assertEqual([m["text"] for m in got], ["sys", "a\n[image]", "[tool call: f]", "done"])
        self.assertEqual([m["role"] for m in got], ["system", "user", "assistant", "user"])

    def test_responses_instructions_and_input(self):
        req = {"instructions": "rules", "input": [{"role": "user", "content": [{"type": "input_text", "text": "hi"},
                                                                              {"type": "input_image"}]},
                                                  {"type": "function_call", "name": "g"},
                                                  {"type": "function_call_output", "output": "ok"}]}
        got = request_messages("/v1/responses", req)
        self.assertEqual(got, [{"role": "system", "text": "rules"}, {"role": "user", "text": "hi\n[image]"},
                               {"role": "assistant", "text": "[tool call: g]"}, {"role": "tool", "text": "ok"}])
        self.assertEqual(request_messages("/v1/responses", {"input": "plain"}), [{"role": "user", "text": "plain"}])

    def test_long_text_is_cut_and_marked(self):
        big = "a" * (apichat.TEXT_CHARS + 5)
        got = request_messages("/v1/chat/completions", {"messages": [{"role": "user", "content": big}]})
        self.assertEqual(len(got[0]["text"]), apichat.TEXT_CHARS)
        self.assertTrue(got[0]["truncated"])


class Record(unittest.TestCase):
    """The bound, the switch, and what an entry gains from the items the handler sends."""

    def test_bound_keeps_the_newest(self):
        rec = ApiChats(size=3)
        ids = [rec.begin("/v1/chat/completions", _chat_body())["id"] for _ in range(5)]
        listed = [c["id"] for c in rec.listing()["chats"]]
        self.assertEqual(listed, list(reversed(ids[-3:])))
        self.assertIsNone(rec.view(ids[0]))

    def test_switch_off_keeps_nothing(self):
        rec = ApiChats(enabled=False)
        self.assertIsNone(rec.begin("/v1/chat/completions", _chat_body()))
        self.assertEqual(rec.listing(), {"enabled": False, "size": 50, "chats": []})

    def test_other_routes_are_not_recorded(self):
        rec = ApiChats()
        self.assertIsNone(rec.begin("/v1/images/generations", {"prompt": "x"}))
        self.assertIsNone(rec.begin("/v1/prefill", _chat_body()))

    def test_absorb_copies_openai_pieces_and_usage(self):
        rec = ApiChats()
        e = rec.begin("/v1/chat/completions", _chat_body())
        rec.absorb(e, "openai", {"choices": [{"delta": {"reasoning_content": "hm"}}]})
        rec.absorb(e, "openai", {"choices": [{"delta": {"content": "ans"}, "finish_reason": None}]})
        rec.absorb(e, "openai", {"choices": [{"delta": {}, "finish_reason": "stop"}]})
        rec.absorb(e, "openai", {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 4}})
        rec.end(e)
        v = rec.view(e["id"])
        self.assertEqual((v["reasoning"], v["text"], v["finish"]), ("hm", "ans", "stop"))
        self.assertEqual(v["usage"], {"output_tokens": 4, "input_tokens": 9})
        self.assertEqual(v["state"], "done")

    def test_absorb_never_raises_on_odd_items(self):
        rec = ApiChats()
        e = rec.begin("/v1/messages", {"messages": []})
        for item in ("junk", {"choices": "x"}, ("message_start",), None, {"type": 5}):
            rec.absorb(e, "openai", item)
            rec.absorb(e, "anthropic", item)
            rec.absorb(e, "responses", item)
        self.assertEqual(rec.view(e["id"])["text"], "")

    def test_reply_text_is_bounded(self):
        rec = ApiChats()
        e = rec.begin("/v1/chat/completions", _chat_body())
        piece = "z" * 100000
        for _ in range(4):
            rec.absorb(e, "openai", {"choices": [{"delta": {"content": piece}}]})
        v = rec.view(e["id"])
        self.assertEqual(len(v["text"]), apichat.TEXT_CHARS)
        self.assertTrue(v["truncated"]["text"])

    def test_follow_sends_each_piece_once(self):
        rec = ApiChats()
        e = rec.begin("/v1/chat/completions", _chat_body())
        rec.absorb(e, "openai", {"choices": [{"delta": {"content": "a"}}]})
        sent = {"text": 0, "reasoning": 0, "version": None}
        first = rec.follow(e["id"], sent, wait_s=0.01)
        self.assertEqual(first["text"], "a")
        rec.absorb(e, "openai", {"choices": [{"delta": {"content": "b"}}]})
        self.assertEqual(rec.follow(e["id"], sent, wait_s=0.01)["text"], "b")
        self.assertFalse(rec.follow(e["id"], sent, wait_s=0.01)["done"])
        rec.end(e)
        last = rec.follow(e["id"], sent, wait_s=0.01)
        self.assertTrue(last["done"])
        self.assertEqual(last["text"], "")


class Over(unittest.TestCase):
    """Through the server: the API's reply is unchanged, the page's own requests are not listed, the routes, the key."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "</think>\n\n" + ANSWER, max_context=CTX)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.api_chats = ApiChats()
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.api_chats = ApiChats()

    def test_reply_is_the_same_with_the_record_on_and_off(self):
        status, on = _http(self.base, "/v1/chat/completions", _chat_body())
        self.svc.api_chats = ApiChats(enabled=False)
        status2, off = _http(self.base, "/v1/chat/completions", _chat_body())
        self.assertEqual((status, status2), (200, 200))
        self.assertEqual(_strip_ids(json.loads(on)), _strip_ids(json.loads(off)))

    def test_streamed_reply_is_the_same_with_the_record_on_and_off(self):
        _, on = _http(self.base, "/v1/chat/completions", _chat_body(stream=True))
        self.svc.api_chats = ApiChats(enabled=False)
        _, off = _http(self.base, "/v1/chat/completions", _chat_body(stream=True))

        def frames(raw):
            out = []
            for line in raw.decode().split("\n"):
                if line.startswith("data: ") and line != "data: [DONE]":
                    out.append(_strip_ids(json.loads(line[6:])))
            return out
        self.assertEqual(frames(on), frames(off))
        self.assertTrue(frames(on))

    def test_the_record_holds_the_request_and_the_reply(self):
        _, raw = _http(self.base, "/v1/chat/completions", _chat_body(stream=True))
        sent = _content_of(raw)                                   # what the client got (max_tokens cuts the answer)
        self.assertTrue(sent)
        status, raw = _http(self.base, "/api/chats")
        listing = json.loads(raw)
        self.assertEqual(status, 200)
        self.assertTrue(listing["enabled"])
        entry = listing["chats"][0]
        self.assertEqual(entry["state"], "done")
        self.assertEqual(entry["preview"], "hello there")
        _, raw = _http(self.base, f"/api/chats/{entry['id']}")
        view = json.loads(raw)
        self.assertEqual([m["role"] for m in view["messages"]], ["system", "user"])
        self.assertEqual(view["messages"][1]["text"], "hello there")
        self.assertEqual(view["text"], sent)
        self.assertTrue(view["stream"])
        self.assertIsNotNone(view["finish"])
        self.assertGreater(view["usage"]["output_tokens"], 0)

    def test_the_page_own_requests_are_not_listed(self):
        _http(self.base, "/v1/chat/completions", _chat_body(), headers={"X-Strata-Page": "1"})
        _, raw = _http(self.base, "/api/chats")
        self.assertEqual(json.loads(raw)["chats"], [])
        _http(self.base, "/v1/chat/completions", _chat_body())
        _, raw = _http(self.base, "/api/chats")
        self.assertEqual(len(json.loads(raw)["chats"]), 1)

    def test_a_request_that_fails_is_listed_with_its_error(self):
        status, _ = _http(self.base, "/v1/chat/completions", {"model": "strata", "messages": 5})
        self.assertEqual(status, 400)
        _, raw = _http(self.base, "/api/chats")
        entry = json.loads(raw)["chats"][0]
        self.assertEqual(entry["state"], "error")
        self.assertTrue(entry["error"])

    def test_live_stream_has_the_entry_and_the_whole_reply(self):
        _http(self.base, "/v1/chat/completions", _chat_body(stream=True))
        entry_id = json.loads(_http(self.base, "/api/chats")[1])["chats"][0]["id"]
        status, raw = _http(self.base, f"/api/chats/{entry_id}/live")
        self.assertEqual(status, 200)
        events = [json.loads(line[6:]) for line in raw.decode().split("\n") if line.startswith("data: ")]
        self.assertIn("entry", events[0])
        self.assertEqual(events[0]["entry"]["messages"][1]["text"], "hello there")
        _, plain = _http(self.base, "/v1/chat/completions", _chat_body(stream=True))
        self.assertEqual("".join(e.get("text", "") for e in events[1:]), _content_of(plain))
        self.assertTrue(events[-1]["done"])

    def test_unknown_id_is_404(self):
        self.assertEqual(_http(self.base, "/api/chats/nope")[0], 404)
        self.assertEqual(_http(self.base, "/api/chats/nope/live")[0], 404)

    def test_the_key_protects_the_list_the_same_way_as_the_api(self):
        self.svc.api_key = "secret"
        try:
            self.assertEqual(_http(self.base, "/api/chats")[0], 401)
            self.assertEqual(_http(self.base, "/api/chats", headers={"Authorization": "Bearer secret"})[0], 200)
        finally:
            self.svc.api_key = ""

    def test_switch_off_lists_nothing(self):
        self.svc.api_chats = ApiChats(enabled=False)
        _http(self.base, "/v1/chat/completions", _chat_body())
        listing = json.loads(_http(self.base, "/api/chats")[1])
        self.assertEqual(listing, {"enabled": False, "size": 50, "chats": [], "memory": False})


class RemoveAndClear(unittest.TestCase):
    """The X on a row and Clear in the page's list: finished requests go, a running one stays."""

    def _entry(self, chats, state):
        e = chats.begin("/v1/chat/completions", _chat_body())
        e["state"] = state
        return e

    def test_remove_takes_one_finished_entry_and_keeps_the_running_one(self):
        chats = ApiChats()
        done, running = self._entry(chats, "done"), self._entry(chats, "answering")
        self.assertFalse(chats.remove(running["id"]))
        self.assertFalse(chats.remove("nope"))
        self.assertTrue(chats.remove(done["id"]))
        self.assertEqual([c["id"] for c in chats.listing()["chats"]], [running["id"]])

    def test_clear_removes_every_finished_entry_only(self):
        chats = ApiChats()
        for st in ("done", "disconnected", "done"):
            self._entry(chats, st)
        running = self._entry(chats, "waiting")
        self.assertEqual(chats.clear(), 3)
        self.assertEqual([c["id"] for c in chats.listing()["chats"]], [running["id"]])
        self.assertEqual(chats.clear(), 0)


class RemoveRoute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "</think>\n\n" + ANSWER, max_context=CTX)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.api_chats = ApiChats()
        self.svc.memory = None

    def _ids(self):
        return [c["id"] for c in json.loads(_http(self.base, "/api/chats")[1])["chats"]]

    def test_the_x_and_clear_through_the_route(self):
        for _ in range(2):
            self.assertEqual(_http(self.base, "/v1/chat/completions", _chat_body())[0], 200)
        a, b = self._ids()
        status, body = _http(self.base, "/api/chats/delete", {"id": a})
        self.assertEqual((status, json.loads(body)), (200, {"removed": 1}))
        self.assertEqual(self._ids(), [b])
        self.assertEqual(json.loads(_http(self.base, "/api/chats/delete", {"id": a})[1]), {"removed": 0})
        self.assertEqual(json.loads(_http(self.base, "/api/chats/delete", {"all": True})[1]), {"removed": 1})
        self.assertEqual(self._ids(), [])

    def test_a_bad_body_and_a_foreign_page_are_refused(self):
        self.assertEqual(_http(self.base, "/api/chats/delete", {})[0], 400)
        self.assertEqual(_http(self.base, "/api/chats/delete", {"all": "yes"})[0], 400)
        status, _ = _http(self.base, "/api/chats/delete", {"all": True}, headers={"Origin": "http://evil.example"})
        self.assertEqual(status, 403)

    def test_the_list_says_whether_the_memory_is_on(self):
        self.assertFalse(json.loads(_http(self.base, "/api/chats")[1])["memory"])
        self.svc.memory = object()
        self.assertTrue(json.loads(_http(self.base, "/api/chats")[1])["memory"])


class _NoHost:
    """The part of ServiceHost that StepMode's constructor touches (the donor view's monitor); nothing here runs a step."""

    def monitor(self, d):
        pass


class _FakeStep:
    """The sequential object the handler sees: the donor's name, the loopback token, and serve_donor(req) -> SSE."""

    def __init__(self, sm, script):
        self.sm, self.script = sm, script
        self.loop_token = sm.loop_token

    def is_donor(self, req):
        return req.get("model") == DONOR_MODEL

    def before_host_request(self, req):
        pass

    def serve_donor(self, req):
        return "text/event-stream", self.script(req)


DONOR_MODEL = "DonorModel"
DONOR_TEXT = "[donor part]"


class StepDonorView(unittest.TestCase):
    """The step donor path (serve/step_mode.py) through the real handler: the API chat view lists the one client request, with
    every part's text in order; the host's parts are real loopback requests to this server and add no entry of their own."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "</think>\n\n" + ANSWER, max_context=CTX)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        from serve import step_mode as SM
        self.SM = SM
        self.svc.api_chats = ApiChats()
        self.sent = {"content": [], "reasoning_content": []}     # what the stub sent to the client, in order
        self.sm = SM.from_config({"model": DONOR_MODEL, "donor_url": "http://127.0.0.1:9", "host_url": self.base,
                                  "card_mib": 12288}, _NoHost())
        self.step = _FakeStep(self.sm, self._three_parts)
        self.svc.sequential = self.step

    def tearDown(self):
        self.svc.sequential = None

    def _host_part(self, req):
        """The host's part: this server's own answer, read through StepMode's loopback request."""
        for _t, _fin, field, text in self.sm._host_stream(self.sm._host_body(req, None)):
            if text:
                self.sent.setdefault(field, []).append(text)
                yield self.SM._sse(self.SM._delta(req, field, text))

    def _three_parts(self, req):
        yield from self._host_part(req)
        self.sent["content"].append(DONOR_TEXT)
        yield self.SM._sse(self.SM._delta(req, "content", DONOR_TEXT))
        yield from self._host_part(req)
        yield self.SM._sse(self.SM._finish_chunk(req, "stop"))
        yield b"data: [DONE]\n\n"

    def test_the_three_parts_are_one_entry_with_all_their_text_in_order(self):
        status, raw = _http(self.base, "/v1/chat/completions", _chat_body(stream=True, model=DONOR_MODEL))
        self.assertEqual(status, 200)
        sent = _content_of(raw)
        self.assertIn(DONOR_TEXT, sent)
        listing = json.loads(_http(self.base, "/api/chats")[1])["chats"]
        self.assertEqual(len(listing), 1)                        # the host's loopback parts are not listed again
        entry = listing[0]
        self.assertEqual((entry["state"], entry["model"]), ("done", DONOR_MODEL))
        view = json.loads(_http(self.base, f"/api/chats/{entry['id']}")[1])
        self.assertEqual(view["text"], "".join(self.sent["content"]))
        self.assertEqual(view["text"], sent)
        self.assertEqual(view["reasoning"], "".join(self.sent["reasoning_content"]))
        self.assertEqual(view["finish"], "stop")

    def test_the_live_follow_has_the_same_text(self):
        _http(self.base, "/v1/chat/completions", _chat_body(stream=True, model=DONOR_MODEL))
        entry_id = json.loads(_http(self.base, "/api/chats")[1])["chats"][0]["id"]
        status, raw = _http(self.base, f"/api/chats/{entry_id}/live")
        self.assertEqual(status, 200)
        events = [json.loads(line[6:]) for line in raw.decode().split("\n") if line.startswith("data: ")]
        self.assertEqual("".join(e.get("text", "") for e in events[1:]), "".join(self.sent["content"]))
        self.assertTrue(events[-1]["done"])

    def test_an_error_event_in_the_stream_is_the_entry_error(self):
        def script(req):
            yield from self._host_part(req)
            yield self.SM._sse({"error": {"type": "server_error", "message": "the host refused the part"}})
        self.step.script = script
        _http(self.base, "/v1/chat/completions", _chat_body(stream=True, model=DONOR_MODEL))
        entry = json.loads(_http(self.base, "/api/chats")[1])["chats"][0]
        self.assertEqual((entry["state"], entry["error"]), ("error", "the host refused the part"))

    def test_a_donor_stream_that_breaks_is_the_entry_error(self):
        from serve.sequential import HandoffFailed

        def script(req):
            yield self.SM._sse(self.SM._delta(req, "content", DONOR_TEXT))
            raise HandoffFailed("the donor stopped mid-answer")
        self.step.script = script
        _http(self.base, "/v1/chat/completions", _chat_body(stream=True, model=DONOR_MODEL))
        listing = json.loads(_http(self.base, "/api/chats")[1])["chats"]
        self.assertEqual(len(listing), 1)
        self.assertEqual((listing[0]["state"], listing[0]["error"]), ("error", "the donor stopped mid-answer"))
        view = json.loads(_http(self.base, f"/api/chats/{listing[0]['id']}")[1])
        self.assertEqual(view["text"], DONOR_TEXT)


if __name__ == "__main__":
    unittest.main()
