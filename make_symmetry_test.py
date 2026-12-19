"""Symmetry and reflexivity checks (no training data involved):
  data/v6/test_sym_reversed.jsonl  the 180 document-format pairs with Name A and Name B swapped (gold unchanged)
  data/v6/test_reflexive.jsonl     judge(A, A) for 60 unique names, 10 per script (Latin + Hindi, Tamil, Telugu, Bengali, Gujarati); gold SAME/EXACT"""
import json, pathlib, re
from make_data_v4 import row, load
R = pathlib.Path(__file__).parent
def W(n, rows): (R / "data/v6" / n).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
rev = []
for g in load(R / "data/v5/test_docformat.jsonl"):
    x = dict(g); x["name_a"], x["name_b"] = g["name_b"], g["name_a"]; x["id"] = "rev-" + g["id"]
    x["prompt"] = g["prompt"].rsplit("\n\nName A:", 1)[0] + f"\n\nName A: {x['name_a']}\nName B: {x['name_b']}"; rev.append(x)
W("test_sym_reversed.jsonl", rev)
rs = [r for r in load(R / "data/v5/test_realspell.jsonl") if r["decision"] == "SAME"]
nat = {}
for r in rs:
    n = r["name_a"] if re.search(r"[^\x00-\x7f]", r["name_a"]) else r["name_b"]; nat.setdefault(r["lang"], [])
    if n not in nat[r["lang"]] and len(nat[r["lang"]]) < 10: nat[r["lang"]].append(n)
lat = []
for g in load(R / "data/v5/test_docformat.jsonl"):
    if not re.search(r"[^\x00-\x7f]", g["name_a"]) and g["name_a"] not in lat and len(lat) < 10: lat.append(g["name_a"])
names = lat + [n for k in sorted(nat) for n in nat[k]]
refl = [dict(row("refl", i, n, n, "EXACT"), id=f"refl-{i:05d}") for i, n in enumerate(names)]
W("test_reflexive.jsonl", refl); print(len(rev), len(refl))
