#!/usr/bin/env python3
"""Multi-turn smoke test against nc-server: prompt reuse across turns and speed.
usage: chat_test.py http://127.0.0.1:8080 [turns]"""
import json, sys, urllib.request
base = sys.argv[1]; turns = int(sys.argv[2]) if len(sys.argv) > 2 else 4
def chat(messages, **kw):
    body = dict(messages=messages, temperature=0.7, seed=7, max_tokens=400, **kw)
    rq = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(rq))
questions = ["Explain in about 150 words how a Kubernetes Deployment rolls out a new version.",
             "Now the same for a StatefulSet, and name the main differences.",
             "Write a small Python function that retries a callable with exponential backoff.",
             "Summarise our conversation so far in three bullet points.",
             "Translate that summary to German."]
msgs = [{"role": "system", "content": "You are a concise assistant."}]
for q in questions[:turns]:
    msgs.append({"role": "user", "content": q})
    r = chat(msgs, reasoning_effort="low")
    m = r["choices"][0]["message"]; t = r["timings"]
    print(f"prompt {r['usage']['prompt_tokens']:5d} (cached {t['cache_n']:5d}, {t['prompt_ms']/1000:5.2f} s)  gen {t['predicted_n']:4d} at {t['predicted_per_second']:5.1f} tok/s  finish={r['choices'][0]['finish_reason']}")
    print("   ", m["content"][:160].replace("\n", " "))
    msgs.append({"role": "assistant", "content": m["content"]})
