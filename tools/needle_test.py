#!/usr/bin/env python3
"""Long-context check against a running nc-server: hide one sentence in a long text and ask for it.
usage: needle_test.py http://host:port filler.txt target_tokens [position 0..1]"""
import json, sys, time, urllib.request

base, filler_path, target = sys.argv[1], sys.argv[2], int(sys.argv[3])
where = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1
NEEDLE = "Note for the archive: the access code of the Kestrel vault is 7391-AMBER-62."

def post(path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=7200))

filler = open(filler_path).read()
per_copy = len(post("/tokenize", {"content": filler})["tokens"])
paras = (filler.split("\n\n") * (target // per_copy + 1))
text, n = [], 0
budget = int(target * len(filler) / per_copy)          # characters for the target token count
for p in paras:
    if n + len(p) > budget: break
    text.append(p); n += len(p) + 2
text.insert(int(len(text) * where), NEEDLE)
prompt = "\n\n".join(text) + "\n\nQuestion: what is the access code of the Kestrel vault? Answer with the code only."
t0 = time.time()
r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": prompt}], "temperature": 0,
                                   "max_tokens": 300, "reasoning_effort": "low"})
m, tm = r["choices"][0]["message"], r["timings"]
ok = "7391-AMBER-62" in (m.get("content") or "")
print(f"prompt {tm['prompt_n']} tokens in {tm['prompt_ms'] / 1000:.1f} s ({tm['prompt_n'] * 1000 / max(1, tm['prompt_ms']):.0f} tok/s), "
      f"answer {tm['predicted_n']} tokens at {tm['predicted_per_second']:.1f} tok/s, needle at {where:.0%}: {'FOUND' if ok else 'MISSING'}")
print("  content:", repr((m.get("content") or "")[:200]))
if not ok: print("  reasoning:", repr((m.get("reasoning_content") or "")[:400]))
sys.exit(0 if ok else 1)
