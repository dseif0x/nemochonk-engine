# Seeded benchmark through the server (paths as on the dev volume): python3 tools/bench.py http://127.0.0.1:8080 [chat|agent|all] [max_tokens]
# chat: the 12-turn session of drive_chat.py; agent: code edits, a tool call, quoting (copy-heavy output).
import json, urllib.request, sys, os
base = sys.argv[1]; suite = sys.argv[2] if len(sys.argv) > 2 else "chat"; MAXT = int(sys.argv[3]) if len(sys.argv) > 3 else 400
doc = open('/work/nc/long.txt').read()
code = open('/work/engine/src/sampler.hpp').read()
srv = open('/work/engine/src/chat.cpp').read()[:6000]
tot_n = 0; tot_ms = 0.0; tot_d = 0; tot_a = 0
def chat(msgs, max_tokens=None, tools=None):
    global tot_n, tot_ms, tot_d, tot_a
    body = {"model": "x", "messages": msgs, "max_tokens": max_tokens or MAXT, "seed": 7}
    if os.environ.get("TOP_P"): body["top_p"] = float(os.environ["TOP_P"])
    if os.environ.get("TEMP"): body["temperature"] = float(os.environ["TEMP"])
    if tools: body["tools"] = tools
    r = urllib.request.Request(base + '/v1/chat/completions', data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(r, timeout=900))
    m = d["choices"][0]["message"]; t = d.get("timings", {})
    n = d["usage"]["completion_tokens"]; ms = t.get("predicted_ms") or (n * 1000.0 / max(1e-9, t.get("predicted_per_second", 1)))
    tot_n += n; tot_ms += ms; tot_d += t.get("draft_n") or 0; tot_a += t.get("draft_n_accepted") or 0
    print("  prompt %d, gen %d at %.1f tok/s, accepted %s/%s" % (d["usage"]["prompt_tokens"], n, n * 1000.0 / ms, t.get("draft_n_accepted"), t.get("draft_n")), flush=True)
    return m.get("content") or ""
chat_convs = [
 [("Explain in about 150 words how a heat pump works."), ("And why does its efficiency drop when it is very cold outside?")],
 [("Schreibe eine kurze E-Mail an meinen Vermieter: Die Heizung im Bad ist seit drei Tagen kalt. Bitte um einen Termin diese Woche."), ("Mach sie bitte etwas förmlicher und füge hinzu, dass ich vormittags erreichbar bin.")],
 [("Write a Python function that merges overlapping intervals, with type hints and a short docstring. Then show two test cases."), ("Now port it to Go.")],
 [("Here is a text:\n\n" + doc[:40000] + "\n\nSummarize the text above in five bullet points."), ("Which of these points is the most important, and why?")],
 [("Was ist der Unterschied zwischen einem Deployment und einem StatefulSet in Kubernetes? Antworte knapp."), ("Gib ein minimales YAML-Beispiel für ein StatefulSet mit einem Volume.")],
 [("I have a bash script that loops over files with `for f in $(ls *.txt)`. What is wrong with that and how do I fix it?")],
 [("Plan a three-day trip to Vienna for two people who like museums and coffee houses. Keep it compact.")],
]
tools = [{"type": "function", "function": {"name": "write_file", "description": "Write a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
         {"type": "function", "function": {"name": "run", "description": "Run a shell command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
agent_convs = [
 ([("Here is sampler.hpp:\n\n```cpp\n" + code + "\n```\n\nAdd a `min_p` parameter (drop candidates whose probability is below min_p times the best one). Output the complete new file, nothing else.")], None),
 ([("Here is part of chat.cpp:\n\n```cpp\n" + srv + "\n```\n\nRename every local variable called `out` to `result` and print the complete code again, unchanged otherwise.")], None),
 ([("Here is sampler.hpp:\n\n```cpp\n" + code + "\n```\n\nSave this file as /tmp/sampler.hpp with one change: the default temperature is 0.8. Then compile it.")], tools),
 ([("Here is a text:\n\n" + doc[:12000] + "\n\nQuote the first three paragraphs of the text verbatim, then list every proper name that occurs in them.")], None),
 ([("Write a JSON array with 12 objects describing fictional Kubernetes pods: name, namespace, node, phase, restarts, cpu_millicores, memory_mib. Only the JSON.")], None),
]
if suite in ("chat", "all"):
    for c in chat_convs:
        msgs = []
        for u in c:
            msgs.append({"role": "user", "content": u}); a = chat(msgs); msgs.append({"role": "assistant", "content": a})
    print("chat: %d tokens, %.1f tok/s overall, guesses accepted %d/%d" % (tot_n, tot_n * 1000.0 / tot_ms, tot_a, tot_d)); tot_n = 0; tot_ms = 0.0; tot_d = tot_a = 0
if suite in ("agent", "all"):
    for c, tl in agent_convs:
        msgs = []
        for u in c:
            msgs.append({"role": "user", "content": u}); a = chat(msgs, max_tokens=max(MAXT, 900), tools=tl); msgs.append({"role": "assistant", "content": a})
    print("agent: %d tokens, %.1f tok/s overall, guesses accepted %d/%d" % (tot_n, tot_n * 1000.0 / tot_ms, tot_a, tot_d))
