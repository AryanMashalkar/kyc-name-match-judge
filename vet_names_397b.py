"""Ask Qwen3.5-397B (on Adaption, reasoning off) which romanized words are real Indian personal names. Cached in data/v6/name_vet_397b.json."""
import json, sys, time, re, pathlib
from adaption_client import client
R = pathlib.Path(__file__).parent; OUT = R / "data/v6/name_vet_397b.json"
names = json.load(open(sys.argv[1])); done = json.loads(OUT.read_text()) if OUT.exists() else {}
todo = [n for n in names if n not in done]
Q = ("Below is a list of romanized words. Return ONLY the ones that are real Indian personal names (a given name or a surname "
     "that a person in India could plausibly have on a PAN card or passport). Exclude place names, common nouns, adjectives, verbs, "
     "book or scripture titles, brands, and English words. Reply with a JSON array of the kept words, nothing else.\n\n")
for i in range(0, len(todo), 250):
    b = todo[i:i + 250]
    for t in range(3):
        try:
            x = client.chat.completions.create(model="qwen3.5-397b", messages=[{"role": "user", "content": Q + ", ".join(b)}],
                                               max_tokens=4000, extra_body={"reasoning_effort": "none"})
            keep = set(json.loads(re.search(r"\[.*\]", x.choices[0].message.content, re.S).group(0))); break
        except Exception as e:
            print("retry", str(e)[:80], file=sys.stderr); time.sleep(20); keep = None
    if keep is None: continue
    for n in b: done[n] = n in keep
    OUT.write_text(json.dumps(done)); print(f"{i + len(b)}/{len(todo)} kept {sum(done.values())}", flush=True)
