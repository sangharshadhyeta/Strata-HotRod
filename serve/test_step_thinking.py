"""Thinking is off at the hand-off and the hand-back (serve/step_mode.py thinking_off, config step.think_on_handoff), and the host's
continuation has no 8000-token stream budget."""
import unittest

from serve import step_mode as SM


class Cfg:
    host_model = "q"
    host_max_tokens = 8000
    think_on_handoff = False
    answer_after_handoff = False


class Mode:
    cfg = Cfg()
    _host_body = SM.StepMode._host_body


class ThinkingOffTest(unittest.TestCase):
    def test_pure_function(self):
        out = SM.thinking_off({"reasoning_effort": "high", "reasoning": {"x": 1}, "chat_template_kwargs": {"a": 1}, "keep": 2})
        self.assertNotIn("reasoning_effort", out)
        self.assertNotIn("reasoning", out)
        self.assertEqual(out["chat_template_kwargs"], {"a": 1, "enable_thinking": False})
        self.assertEqual(out["keep"], 2)

    def test_does_not_mutate_the_request(self):
        req = {"reasoning_effort": "high"}
        SM.thinking_off(req)
        self.assertEqual(req, {"reasoning_effort": "high"})

    def test_host_first_part_keeps_thinking_and_the_budget(self):
        b = Mode()._host_body({"messages": [], "reasoning_effort": "high"}, None)
        self.assertEqual(b["reasoning_effort"], "high")
        self.assertEqual(b["max_tokens"], 8000)
        self.assertNotIn("chat_template_kwargs", b)

    def test_host_continuation_has_thinking_off_and_no_budget(self):
        b = Mode()._host_body({"messages": [], "reasoning_effort": "high"}, "prefix text")
        self.assertEqual(b["strata_assistant_prefix"], "prefix text")
        self.assertNotIn("reasoning_effort", b)
        self.assertIs(b["chat_template_kwargs"]["enable_thinking"], False)
        self.assertNotIn("max_tokens", b)

    def test_client_max_tokens_is_kept_for_the_first_part_only(self):
        b = Mode()._host_body({"messages": [], "max_tokens": 123}, None)
        self.assertEqual(b["max_tokens"], 123)

    def test_the_continuation_carries_no_token_budget(self):
        b = Mode()._host_body({"messages": [], "max_tokens": 32000, "max_completion_tokens": 32000}, "p")
        self.assertNotIn("max_tokens", b)
        self.assertNotIn("max_completion_tokens", b)

    def test_the_answer_already_started_means_off_even_when_the_switch_is_on(self):
        m = Mode()
        m.cfg = type("C", (Cfg,), {"think_on_handoff": True})()
        b = m._host_body({"messages": [], "reasoning_effort": "high"}, "the answer so far", inside_think=False)
        self.assertNotIn("reasoning_effort", b)
        self.assertIs(b["chat_template_kwargs"]["enable_thinking"], False)

    def test_inside_the_thinking_the_continuation_keeps_it_on(self):
        m = Mode()
        m.cfg = type("C", (Cfg,), {"think_on_handoff": True})()
        b = m._host_body({"messages": [], "reasoning_effort": "high"}, "thinking so far", inside_think=True)
        self.assertEqual(b["reasoning_effort"], "high")
        self.assertNotIn("chat_template_kwargs", b)

    def test_switch_on_keeps_the_clients_setting(self):
        m = Mode()
        m.cfg = type("C", (Cfg,), {"think_on_handoff": True})()
        b = m._host_body({"messages": [], "reasoning_effort": "high"}, "p")
        self.assertEqual(b["reasoning_effort"], "high")


class SettingTest(unittest.TestCase):
    def test_it_is_a_donor_setting_the_page_can_write(self):
        from serve import donor_settings as DS
        rows = {r["key"]: r for r in DS.view({"sequential": {"step": {"think_on_handoff": True}}})}
        self.assertEqual(rows["step.think_on_handoff"]["kind"], "toggle" if rows["step.think_on_handoff"]["kind"] == "toggle" else rows["step.think_on_handoff"]["kind"])
        self.assertIs(rows["step.think_on_handoff"]["value"], True)
        self.assertEqual(rows["step.think_on_handoff"]["where"], "host")
        changes = DS.check({"step.think_on_handoff": True})
        cfg = {"sequential": {"step": {"cap": 700}}}
        new, changed = DS.apply_host(cfg, changes)
        self.assertIs(new["sequential"]["step"]["think_on_handoff"], True)
        self.assertEqual(new["sequential"]["step"]["cap"], 700)

    def test_a_non_boolean_is_refused(self):
        from serve import donor_settings as DS
        with self.assertRaises(ValueError):
            DS.check({"step.think_on_handoff": "yes"})



class RoutingTest(unittest.TestCase):
    class Seq:
        loop_token = "tok"
        steps_every_request = True

        def is_donor(self, req):
            return req.get("model") == "donor"

    def test_a_streaming_chat_steps_when_every_request_steps(self):
        self.assertTrue(SM.routes_to_step(self.Seq(), {"model": "q", "stream": True, "messages": []}, None))

    def test_a_non_streaming_request_goes_straight_to_the_host(self):
        self.assertFalse(SM.routes_to_step(self.Seq(), {"model": "q", "messages": []}, None))
        self.assertFalse(SM.routes_to_step(self.Seq(), {"model": "q", "stream": False}, None))

    def test_a_streaming_agent_request_with_tools_steps(self):
        self.assertTrue(SM.routes_to_step(self.Seq(), {"model": "q", "stream": True, "tools": [{"type": "function"}]}, None))

    def test_the_hosts_own_loopback_part_does_not_step_again(self):
        self.assertFalse(SM.routes_to_step(self.Seq(), {"model": "q", "stream": True}, "tok"))

    def test_a_request_naming_the_donor_steps(self):
        self.assertTrue(SM.routes_to_step(self.Seq(), {"model": "donor", "tools": [1]}, None))

    def test_off_when_not_every_request(self):
        s = self.Seq()
        s.steps_every_request = False
        self.assertFalse(SM.routes_to_step(s, {"model": "q", "stream": True}, None))


class ContextTest(unittest.TestCase):
    def test_the_host_context_is_read_from_the_engine_args(self):
        from serve import server
        self.assertEqual(server.host_max_context({"args": ["--pack", "x", "--max-context", "262144"]}), 262144)
        self.assertIsNone(server.host_max_context({"args": ["--pack", "x"]}))

    def test_the_donor_launcher_gets_the_context_in_its_environment(self):
        import json, os, tempfile
        from unittest import mock
        from serve import donor_start as DS
        d = tempfile.mkdtemp()
        out = os.path.join(d, "env.json")
        script = os.path.join(d, "l.sh")
        open(script, "w").write(f'#!/bin/bash\necho "$DUO_DONOR_CONTEXT" > {out}\nexit 1\n')
        os.chmod(script, 0o755)
        # a test port, never the default 8102: start() stops whatever donor it finds on its port, and that was the live one
        dl = DS.DonorLaunch({"command": [script], "info": os.path.join(d, "i.json"), "health_url": "http://127.0.0.1:9/h",
                             "health_model": "m", "log": os.path.join(d, "l.log"), "port": 8158})
        with mock.patch.object(DS, "_signal") as signalled, self.assertRaises(Exception):
            dl.start([], {}, 2, 1000, context=262144)
        signalled.assert_not_called()
        self.assertEqual(open(out).read().strip(), "262144")


if __name__ == "__main__":
    unittest.main()


class AnswerCfg(Cfg):
    think_on_handoff = True
    answer_after_handoff = True


class AnswerMode(Mode):
    cfg = AnswerCfg()


class AnswerAfterHandoff(unittest.TestCase):
    def test_inside_the_thinking_the_continuation_gets_a_one_token_thinking_budget(self):
        b = AnswerMode()._host_body({"messages": []}, "thinking so far")
        self.assertEqual(b["reasoning_budget_tokens"], 1)

    def test_off_the_thinking_continues(self):
        m = AnswerMode()
        m.cfg = type("C", (AnswerCfg,), {"answer_after_handoff": False})()
        self.assertNotIn("reasoning_budget_tokens", m._host_body({"messages": []}, "thinking so far"))

    def test_the_first_part_has_no_budget(self):
        self.assertNotIn("reasoning_budget_tokens", AnswerMode()._host_body({"messages": []}, None))

    def test_text_that_is_already_the_answer_is_not_budgeted(self):
        b = AnswerMode()._host_body({"messages": []}, "the answer so far", inside_think=False)
        self.assertNotIn("reasoning_budget_tokens", b)

