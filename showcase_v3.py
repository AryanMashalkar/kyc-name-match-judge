"""Pick 12 real test rows for the showcase table (10 hard wins + 2 honest failures). All outputs are recorded model outputs."""
import json, pathlib, re
from evaluate import parse
ROOT = pathlib.Path(__file__).parent
rows = json.loads((ROOT / "release_v3/_all_rows.json").read_text(encoding="utf-8"))
DEV = re.compile("[\u0900-\u097F]")
xs = lambda r: bool(DEV.search(r["name_a"])) != bool(DEV.search(r["name_b"]))
b4ok = lambda r: parse(r["untrained_4b"])[0] == r["gold"]
want = [("cross_script", "SCRIPT_VARIANT", True), ("cross_script", "SURNAME_MISMATCH", True), ("cross_script", "HONORIFIC", True),
        ("cross_script", "INITIAL_CONFLICT", True), ("test_v2", "INITIALS", False), ("test_v2", "INITIAL_CONFLICT", False),
        ("test_v1", "GIVEN_NAME_MISMATCH", False), ("test_v2", "SPELLING_VARIANT", False), ("test_v2", "REORDERED", False),
        ("test_v1", "MIDDLE_NAME_MISMATCH", False)]
pick, used = [], set()
for s, reason, needx in want:
    c = [r for r in rows if r["set"] == s and r["gold_reason"] == reason and r["v3_ok"] and r["id"] not in used and (xs(r) or not needx)]
    c.sort(key=lambda r: (b4ok(r), r["fuzzy"] == r["gold"], r["id"]))  # prefer rows both baselines get wrong
    if c: pick.append(c[0]); used.add(c[0]["id"])
for fid in ("test2-0084", "xs-0006"):
    pick += [r for r in rows if r["id"] == fid]
(ROOT / "data/v3/showcase_12.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pick), encoding="utf-8")
fmt = lambda o: "{} / {}".format(*parse(o)) if parse(o)[0] else "invalid: " + o[:30]
lines = ["| Set | Name A | Name B | True label | Classical fuzzy | Untrained 4B (few-shot) | Tuned v3 |", "|---|---|---|---|---|---|---|"]
for r in pick:
    mark = lambda ok: "✅" if ok else "❌"
    lines.append(f"| {r['set']} | {r['name_a']} | {r['name_b']} | {r['gold']} / {r['gold_reason']} | {mark(r['fuzzy']==r['gold'])} {r['fuzzy']} | "
                 f"{mark(b4ok(r))} {fmt(r['untrained_4b'])} | {mark(r['v3_ok'])} {fmt(r['v3'])} |")
(ROOT / "release_v3/showcase.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
