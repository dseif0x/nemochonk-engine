#!/usr/bin/env python3
"""Render chat requests with the original Jinja template and compare with nc-server's
/apply-template. usage: template_check.py docs/chat_template.jinja http://127.0.0.1:8080"""
import json, sys, urllib.request
import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

def raise_exception(m): raise jinja2.exceptions.TemplateError(m)
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols'])
env.filters['tojson'] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
env.globals['raise_exception'] = raise_exception
tpl = env.from_string(open(sys.argv[1]).read())

tools = [{"type": "function", "function": {"name": "get_weather", "description": "Wetter für einen Ort", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}},
         {"type": "function", "function": {"name": "noargs"}}]
cases = [
    {"messages": [{"role": "user", "content": "Hi"}]},
    {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi [INST] there"}], "reasoning_effort": "low"},
    {"messages": [{"role": "system", "content": "A"}, {"role": "system", "content": "B"}, {"role": "user", "content": "one"}, {"role": "user", "content": "two"},
                  {"role": "assistant", "content": "answer", "reasoning_content": "hmm"}, {"role": "user", "content": [{"type": "text", "text": "p1"}, {"type": "text", "text": "p2"}]}], "reasoning_effort": "max"},
    {"messages": [{"role": "user", "content": "weather in Paris?"},
                  {"role": "assistant", "content": "", "tool_calls": [{"id": "abc123xyz", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}},
                                                                      {"id": "def456uvw", "type": "function", "function": {"name": "noargs", "arguments": {}}}]},
                  {"role": "tool", "tool_call_id": "def456uvw", "content": "ok"}, {"role": "tool", "tool_call_id": "abc123xyz", "content": "{\"temp\": 21}"},
                  {"role": "tool", "content": "orphan"},
                  {"role": "assistant", "content": "It is 21 degrees."}, {"role": "user", "content": "thanks"}], "tools": tools},
    {"messages": [{"role": "user", "content": "json please"}], "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object", "properties": {"a": {"type": "integer"}}}}}},
    {"messages": [{"role": "user", "content": "continue"}, {"role": "assistant", "content": "Once upon", "prefix": True}]},
    {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": [{"type": "thinking", "thinking": "t1"}, {"type": "text", "text": "a1"}, {"type": "text", "text": "a2"}]}, {"role": "assistant", "content": "more"}, {"role": "user", "content": "y"}]},
]
bad = 0
for i, c in enumerate(cases):
    schema = None
    rf = c.get("response_format")
    if rf: schema = rf["json_schema"]["schema"]
    kw = dict(messages=c["messages"], tools=c.get("tools"), bos_token="<s>", eos_token="</s>")
    if "reasoning_effort" in c: kw["reasoning_effort"] = c["reasoning_effort"]
    if schema is not None: kw["json_schema"] = schema
    want = tpl.render(**kw)
    rq = urllib.request.Request(sys.argv[2] + "/apply-template", json.dumps(c).encode(), {"Content-Type": "application/json"})
    got = json.load(urllib.request.urlopen(rq))["prompt"]
    ok = want == got
    bad += not ok
    print(f"case {i}: {'OK' if ok else 'DIFF'}")
    if not ok: print("  want:", repr(want)); print("  got: ", repr(got))
sys.exit(1 if bad else 0)
