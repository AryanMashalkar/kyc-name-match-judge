"""Aksharantar-blind-200 (data/v6/test_akblind.jsonl): frozen blind test, built before any v6 training data.
Source: AI4Bharat Aksharantar VALID and TEST splits (CC-BY 4.0), Hindi/Tamil/Telugu/Bengali/Gujarati; v6 training uses only the TRAIN split.
Every romanization must be in swami93/indian-names-1.5M, attested in Aksharantar for 2+ language splits, not a common English word,
and kept by Qwen3.5-397B as a real Indian personal name (vet_names_397b.py; places, nouns and titles dropped).
Per script: 20 SAME (native name vs its real romanization) + 20 DIFFERENT (native name vs a different real name one edit
away: gender suffix, final vowel, or one consonant). Spelling variants (schwa a, aspiration h, doubled letters, v/w, i/y,
k/g, t/d, p/b ...) are never DIFFERENT (name_variants_v6.kind). Every name is used once. Zero normalized token overlap with
all training data v1-v5 and all earlier test sets, including Aksharantar-230."""
import json, random, pathlib, hashlib, glob
from collections import Counter
from make_data_v4 import row, toks_of, load
from wordfreq import zipf_frequency as zf
from name_variants_v6 import kind
R = pathlib.Path(__file__).parent; A = pathlib.Path("/tmp/aks")
nei = {json.loads(l)["e"].strip().lower() for f in glob.glob(str(A / "nei_*_test.jsonl")) for l in open(f, encoding="utf-8")}
n15 = {l.split(":", 1)[1].strip().lower() for l in open(A / "n15.txt") if ":" in l}
REAL = {n for n in n15 if n.isalpha() and len(n) >= 4 and (zf(n, "en") < 3.0 or n in nei)}
VET = json.loads((R / "data/v6/name_vet_397b.json").read_text())   # vet_names_397b.py: Qwen3.5-397B kept only real Indian personal names
REAL = {n for n in REAL if VET.get(n)}
EXCL = set()
for p in sorted(glob.glob(str(R / "data/*.jsonl")) + glob.glob(str(R / "data/v[1-5]/*.jsonl"))):
    EXCL |= toks_of([r for r in load(p) if "name_a" in r])
V = "aeiou"; C = "bcdfghjklmnpqrstvwxyz"
def cands(e):
    out = set()
    out |= {e + "i", e + "e"} | ({e[:-1]} if e[-1] in "ie" else set())
    if e[-1] in V: out |= {e[:-1] + v for v in V}
    for i, ch in enumerate(e):
        if ch in C: out |= {e[:i] + c + e[i + 1:] for c in C}
        out.add(e[:i] + e[i + 1:])
        out |= {e[:i] + c + e[i:] for c in C}
    return {f for f in out if f != e and f in REAL and f not in EXCL}
WANT = {"gender_suffix": 7, "final_vowel": 6, "consonant": 7}
rng = random.Random(2026); out = []; used = set()
for lang in ["hin", "tam", "tel", "ben", "guj"]:
    ent = [json.loads(l) for sp in ("valid", "test") for l in open(A / f"nm_{lang}_{sp}.jsonl", encoding="utf-8")]
    ent = [x for x in ent if x["e"] in REAL and x["e"] not in EXCL and x["n"] not in EXCL]
    rng.shuffle(ent)
    got = Counter(); diff = []
    for x in ent:
        if x["e"] in used: continue
        opts = {}
        for f in cands(x["e"]):
            k = kind(x["e"], f)
            if k in WANT and f not in used: opts.setdefault(k, []).append(f)
        need = [k for k in WANT if got[k] < WANT[k] and k in opts]
        if not need: continue
        k = min(need, key=lambda k: got[k] / WANT[k]); f = rng.choice(sorted(opts[k]))
        diff.append((x, f, k)); got[k] += 1; used |= {x["e"], f}
        if sum(got.values()) >= 20: break
    if sum(got.values()) < 20:   # fill from any category if one ran short
        for x in ent:
            if sum(got.values()) >= 20: break
            if x["e"] in used: continue
            fs = sorted(f for f in cands(x["e"]) if kind(x["e"], f) in WANT and f not in used)
            if fs: f = rng.choice(fs); k = kind(x["e"], f); diff.append((x, f, k)); got[k] += 1; used |= {x["e"], f}
    same = [x for x in ent if x["e"] not in used][:20]; used |= {x["e"] for x in same}
    for x in same: out.append({**row("akb", 0, x["n"], x["e"].title(), "SCRIPT_VARIANT"), "lang": lang, "kind": "same", "src_id": x["e"]})
    for x, f, k in diff: out.append({**row("akb", 0, x["n"], f.title(), "GIVEN_NAME_MISMATCH"), "lang": lang, "kind": k, "src_id": f"{x['e']}|{f}"})
rng.shuffle(out)
for i, x in enumerate(out):
    x["id"] = f"akb-{i:05d}"
    if rng.random() < .5: x["name_a"], x["name_b"] = x["name_b"], x["name_a"]
    x["prompt"] = x["prompt"].rsplit("\n\nName A:", 1)[0] + f"\n\nName A: {x['name_a']}\nName B: {x['name_b']}"
(R / "data/v6").mkdir(exist_ok=True)
p = R / "data/v6/test_akblind.jsonl"; p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
meta = dict(rows=len(out), by_lang=dict(Counter(x["lang"] for x in out)), by_kind=dict(Counter(x["kind"] for x in out)),
            token_overlap_with_all_earlier_data=len(toks_of(out) & EXCL), unique_names=len(used),
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(), frozen="before any v6 training data was built",
            source="ai4bharat/Aksharantar valid+test splits (CC-BY 4.0); names filter swami93/indian-names-1.5M (MIT)")
(R / "data/v6/test_akblind_meta.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta))
