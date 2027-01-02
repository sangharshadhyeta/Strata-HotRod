"""Nemo native tool protocol regression and optional live two-turn smoke test."""
import argparse
import json
import pathlib
import sys
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from serve.frontend import OutputParser, openai_to_messages, anthropic_to_messages

TOOL = {"name": "inspect_status", "description": "Return the status for the given query.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}


def parse(text, thinking=False):
    parser = OutputParser(thinking=thinking, tools=[TOOL], call_start="[TOOL_CALLS]",
                          think_start="[THINK]", think_end="[/THINK]")
    events = []
    for char in text:
        events += parser.feed(char)
    events += parser.finish()
    return [e.call for e in events if e.kind == "tool_call"]


def local():
    prefix = "[TOOL_CALLS]inspect_status[ARGS]"
    args = {"query": "سلام"}
    for body in (json.dumps(args), json.dumps(json.dumps(args))):
        calls = parse(prefix + body)
        assert len(calls) == 1 and calls[0].arguments == args, calls
    assert not parse("[TOOL_CALLS]unknown[ARGS]{}")
    assert not parse(prefix + "[]")
    assert not parse("```\n" + prefix + "{}\n```")
    calls = parse("[THINK]Check.\n" + prefix + json.dumps(args) + "[/THINK]", True)
    assert len(calls) == 1 and calls[0].arguments == args, calls
    assert not parse("[THINK]Example:\n" + prefix + "{}\nNot a call.[/THINK]", True)
    o = {"messages": [{"role": "assistant", "tool_calls": [{"id": "abc", "type": "function",
          "function": {"name": TOOL["name"], "arguments": json.dumps(args)}}]},
          {"role": "tool", "tool_call_id": "abc", "content": "OK"}]}
    m, _, _ = openai_to_messages(o, preserve_tool_ids=True)
    assert m[0]["tool_calls"][0]["id"] == m[1]["tool_call_id"] == "abc"
    assert m[1]["name"] == TOOL["name"]
    a = {"messages": [{"role": "assistant", "content": [{"type": "tool_use", "id": "abc",
          "name": TOOL["name"], "input": args}]}, {"role": "user", "content":
          [{"type": "tool_result", "tool_use_id": "abc", "content": "OK"}]}]}
    m, _, _ = anthropic_to_messages(a, preserve_tool_ids=True)
    assert m[0]["tool_calls"][0]["id"] == m[1]["tool_call_id"] == "abc"
    assert m[1]["name"] == TOOL["name"]
    a["tools"] = [{"name": TOOL["name"], "input_schema": TOOL["parameters"], "defer_loading": True}]
    a["messages"][1]["content"][0]["content"] = [{"type": "tool_reference", "tool_name": TOOL["name"]}]
    m, tools, _ = anthropic_to_messages(a, preserve_tool_ids=True)
    assert tools[0]["parameters"] == TOOL["parameters"] and "<tools>" not in m[1]["content"]
    history = {"messages": [{"role": "system", "content": "System A"},
                            {"role": "developer", "content": "Developer B"},
                            {"role": "user", "content": "Question"},
                            {"role": "system", "content": "Late context"}]}
    m, _, _ = openai_to_messages(history, preserve_tool_ids=True)
    assert m[0]["role"] == "system" and m[0]["content"] == "System A\n\nDeveloper B", m
    assert [x["role"] for x in m] == ["system", "user", "user"], m
    legacy, _, _ = openai_to_messages(history)
    assert legacy[1]["role"] == "user", legacy
    print("PASS: leading native system/developer instructions preserved")
    print("PASS: native Mistral fragments, JSON strings, quoted tools, terminal reasoning calls, IDs and deferred schema")


def live(url, key):
    url = url.rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key

    def req(path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        with urllib.request.urlopen(urllib.request.Request(url + path, data=body, headers=headers), timeout=300) as r:
            return json.load(r)

    model = req("/models")["data"][0]["id"]
    messages = [{"role": "user", "content": "Call inspect_status exactly once with query set to alpha. "
                 "After receiving the result, report the exact status string returned by the tool."}]
    opts = {"model": model, "temperature": 0, "max_tokens": 1024, "stream": False,
            "tools": [{"type": "function", "function": TOOL}]}
    first = req("/chat/completions", {**opts, "messages": messages})["choices"][0]["message"]
    calls = first.get("tool_calls") or []
    assert len(calls) == 1, first
    call = calls[0]
    assert call["function"]["name"] == TOOL["name"], call
    assert json.loads(call["function"]["arguments"]) == {"query": "alpha"}, call
    messages += [{"role": "assistant", "content": first.get("content") or "", "tool_calls": calls},
                 {"role": "tool", "tool_call_id": call["id"], "content": "NEMO-STATUS-OK"}]
    second = req("/chat/completions", {**opts, "messages": messages})["choices"][0]["message"]
    assert "NEMO-STATUS-OK" in (second.get("content") or ""), second
    assert not second.get("tool_calls"), second
    print("PASS: live tool schema and result recall", url)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url")
    ap.add_argument("--reference-url")
    ap.add_argument("--api-key")
    a = ap.parse_args()
    local()
    if a.url:
        live(a.url, a.api_key)
    if a.reference_url:
        live(a.reference_url, a.api_key)
