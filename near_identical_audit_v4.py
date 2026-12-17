"""Count v3 training pairs whose names are at most 2 edits apart (normalised, spaces removed), by label."""
import json, collections
from evaluate import norm
def lev(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        c = [i]
        for j, cb in enumerate(b, 1): c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (ca != cb)))
        p = c
    return p[-1]
rows = [json.loads(l) for l in open("data/v4/train_v4.jsonl", encoding="utf-8")]
cnt = collections.Counter(f'{r["decision"]}/{r["reason"]}' for r in rows
                          if lev(norm(r["name_a"]).replace(" ", ""), norm(r["name_b"]).replace(" ", "")) <= 2)
print(json.dumps(dict(cnt.most_common()), indent=1))
