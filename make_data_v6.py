"""train_v6 = train_v5 (15,576 rows) + cross-script minimal pairs from the Aksharantar TRAIN split (CC-BY 4.0) only.
The blind test (data/v6/test_akblind.jsonl) was frozen before this file ran and uses the valid+test splits.
New rows (all Hindi/Tamil/Telugu/Bengali/Gujarati vs Latin, half single names, half full names):
  DIFFERENT/GIVEN_NAME_MISMATCH  native name vs a different name one edit away: gender suffix (Kumar/Kumari),
                                 final vowel (Rana/Rane), one consonant (Alam/Azam)
  SAME/SCRIPT_VARIANT            native name vs its real romanization
  SAME/SPELLING_VARIANT          native name vs an accepted spelling variant of its romanization (schwa a, h, doubled letter ...)
  DIFFERENT (Latin vs Latin)     the same minimal pairs with both names in Latin script
Zero normalized token overlap with all 7 test sets is asserted."""
import json, random, pathlib, glob
from collections import Counter
from make_data_v4 import row, toks_of, load
from wordfreq import zipf_frequency as zf
from name_variants_v6 import kind
R = pathlib.Path(__file__).parent; A = pathlib.Path("/tmp/aks")
TESTS = ["data/test.jsonl", "data/test_v2.jsonl", "data/v3/test_xscript.jsonl", "data/v4/test_ood_india.jsonl",
         "data/v5/test_docformat.jsonl", "data/v5/test_realspell.jsonl", "data/v6/test_akblind.jsonl"]
TT = set().union(*(toks_of(load(R / t)) for t in TESTS))
n15 = {l.split(":", 1)[1].strip().lower() for l in open(A / "n15.txt") if ":" in l}
REAL = {n for n in n15 if n.isalpha() and len(n) >= 4 and zf(n, "en") < 3.0 and n not in TT}
V = "aeiou"; C = "bcdfghjklmnpqrstvwxyz"
def edits(e):
    out = {e + "i", e + "e"} | ({e[:-1]} if e[-1] in "ie" else set())
    if e[-1] in V: out |= {e[:-1] + v for v in V}
    for i, ch in enumerate(e):
        if ch in C: out |= {e[:i] + c + e[i + 1:] for c in C}
        out.add(e[:i] + e[i + 1:]); out |= {e[:i] + c + e[i:] for c in C + "ah"}
    return out - {e}
rng = random.Random(606); new = []
QUOTA = dict(gender_suffix=110, final_vowel=90, consonant=110)   # per language, DIFFERENT cross-script
for lang in ["hin", "tam", "tel", "ben", "guj"]:
    ent = [json.loads(l) for l in open(A / f"nm_{lang}_train.jsonl", encoding="utf-8")]
    ent = [x for x in ent if x["e"] in REAL and x["n"] not in TT and len(x["n"]) >= 2]
    rng.shuffle(ent); sur = ent[-400:]; ent = ent[:-400]
    got = Counter(); same = var = 0
    def full(x, roman):
        s = rng.choice(sur); return f"{x['n']} {s['n']}", f"{roman.title()} {s['e'].title()}"
    for x in ent:
        e = x["e"]; opts = {}
        for f in edits(e):
            k = kind(e, f)
            if k == "variant" or (f in REAL): opts.setdefault(k, []).append(f)
        ks = [k for k in QUOTA if got[k] < QUOTA[k] and k in opts]
        if ks:
            k = min(ks, key=lambda k: got[k] / QUOTA[k]); f = rng.choice(sorted(opts[k])); got[k] += 1
            a, b = full(x, f) if rng.random() < .5 else (x["n"], f.title())
            new.append(row("v6x", 0, a, b, "GIVEN_NAME_MISMATCH"))
            if rng.random() < .25: new.append(row("v6l", 0, e.title(), f.title(), "GIVEN_NAME_MISMATCH"))   # Latin vs Latin
        elif same < 200:
            a, b = full(x, e) if rng.random() < .5 else (x["n"], e.title()); new.append(row("v6s", 0, a, b, "SCRIPT_VARIANT")); same += 1
        elif var < 100 and "variant" in opts:
            f = rng.choice(sorted(opts["variant"])); a, b = full(x, f) if rng.random() < .5 else (x["n"], f.title())
            new.append(row("v6v", 0, a, b, "SPELLING_VARIANT")); var += 1
        if sum(got.values()) >= sum(QUOTA.values()) and same >= 200 and var >= 100: break
    print(lang, dict(got), "same", same, "variant", var)
for r in new:
    if rng.random() < .5: r["name_a"], r["name_b"] = r["name_b"], r["name_a"]
    r["prompt"] = r["prompt"].rsplit("\n\nName A:", 1)[0] + f"\n\nName A: {r['name_a']}\nName B: {r['name_b']}"
seen = set(); new = [r for r in new if not ((r["name_a"], r["name_b"]) in seen or seen.add((r["name_a"], r["name_b"])))]
n0 = len(new); new = [r for r in new if not (toks_of([r]) & TT)]; print('dropped for normalized overlap:', n0 - len(new))
leak = toks_of(new) & TT; assert not leak, list(leak)[:10]
for i, r in enumerate(new): r["id"] = f"v6-{i:05d}"
train = load(R / "data/v5/train_v5.jsonl") + new; rng.shuffle(train)
def w(n, rows): (R / "data/v6" / n).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
w("train_v6.jsonl", train); w("train_v6_upload.jsonl", [{"prompt": r["prompt"], "completion": r["completion"]} for r in train])
audit = dict(new_rows=len(new), total=len(train), new_by_label=dict(Counter((r["decision"], r["reason"]) for r in new)),
             new_token_overlap_with_7_tests=len(leak))
(R / "data/v6/build_audit_v6.json").write_text(json.dumps({k: str(v) if isinstance(v, dict) else v for k, v in audit.items()}, indent=1))
print(json.dumps({k: str(v) for k, v in audit.items()}))
