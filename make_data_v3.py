"""Data v3. Leaves every v1/v2 file untouched. Writes, under data/v3/:
  train_v3.jsonl / train_v3_upload.jsonl  v2 train (5,000) + targeted rows below
  test_xscript.jsonl                      held-out cross-script slice (names from the lexicon, never in any train set)
  lexicon_clean.json / cleaning_audit.json  what survived validation of the Adaptive Data lexicon, and why rows were dropped

New train rows:
  1. INITIALS vs INITIAL_CONFLICT contrast twins: same full name, one matching initial and one conflicting initial.
  2. One-letter lookalikes: different people whose names differ by one letter (GIVEN_NAME_MISMATCH), twinned with
     one-letter accepted spelling variants (SPELLING_VARIANT) so the model learns that a 1-letter edit is not enough.
  3. Cross-script rows built from the cleaned Adaptive Data lexicon (one side Devanagari, all 11 reasons).
Labels are still decided by construction; the lexicon only supplies names."""
import csv, difflib, json, pathlib, random, re, sys, unicodedata
import make_data as v1
import make_data_v2 as v2
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

ROOT = pathlib.Path(__file__).parent
D, OUT = ROOT / "data", ROOT / "data" / "v3"
DEVA = re.compile(r"^[\u0900-\u097F\u200c\u200d]+$")

# Train-only one-letter lookalike pairs (different people) and their Devanagari.
NEW_LOOK = "Rajan=राजन ; Ranjan=रंजन ; Manish=मनीष ; Anish=अनीश ; Gita|Geeta=गीता ; Sita|Seeta=सीता ; Rina|Reena=रीना ; Tina|Teena=टीना ; Hemant=हेमंत ; Hemanth=हेमंथ"
NEW_LOOK_PAIRS = [("Rajan", "Ranjan"), ("Manish", "Anish"), ("Gita", "Sita"), ("Rina", "Tina")]

def rom(d):
    s = transliterate(d, sanscript.DEVANAGARI, sanscript.IAST)
    s = unicodedata.normalize("NFD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()

def key(s):
    s = re.sub(r"[^a-z]", "", s.lower())
    for a, b in [("ee", "i"), ("oo", "u"), ("aa", "a"), ("ch", "c"), ("th", "t"), ("dh", "d"), ("bh", "b"), ("kh", "k"),
                 ("gh", "g"), ("ph", "f"), ("sh", "s"), ("w", "v"), ("z", "j"), ("y", "i"), ("q", "k"), ("x", "ks"), ("m", "n")]:
        s = s.replace(a, b)
    s = re.sub(r"(.)\1", r"\1", s)
    return re.sub(r"a$", "", s)

def sim(latin, deva):
    return difflib.SequenceMatcher(None, key(latin), key(rom(deva))).ratio()

def lev1(a, b):
    a, b = a.lower(), b.lower()
    if abs(len(a) - len(b)) > 1 or a == b: return False
    return sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b)) == 1 if len(a) == len(b) else \
        any(a[:i] + a[i + 1:] == b or b[:i] + b[i + 1:] == a for i in range(max(len(a), len(b))))

def strip_fence(s):
    s = (s or "").strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    return s.strip()

def clean_lexicon(path, taken_latin, taken_deva):
    """Validate the Adaptive Data rows. Returns (entries by part, audit)."""
    audit = {"rows": 0, "code_fence_stripped": 0, "bad_json": 0, "bad_fields": 0, "not_devanagari": 0,
             "latin_not_ascii": 0, "transliteration_mismatch": 0, "duplicate": 0, "overlaps_existing_pool": 0, "kept": 0}
    kept, seen = {"given": [], "middle": [], "surname": []}, set()
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows:
        audit["rows"] += 1
        raw = r.get("enhanced_completion") or r.get("completion") or ""
        if "```" in raw: audit["code_fence_stripped"] += 1
        try: o = json.loads(strip_fence(raw))
        except Exception: audit["bad_json"] += 1; continue
        if not isinstance(o, dict): audit["bad_fields"] += 1; continue
        prompt = (r.get("enhanced_prompt") or r.get("prompt") or "").lower()
        part = "surname" if "surname" in prompt else "middle" if "middle" in prompt else "given" if "given" in prompt else None
        lat, dev, var = o.get("latin"), o.get("devanagari"), o.get("variants") or []
        if not (part and isinstance(lat, str) and isinstance(dev, str) and isinstance(var, list)): audit["bad_fields"] += 1; continue
        lat, dev = lat.strip().title(), dev.strip()
        var = [v.strip().title() for v in var if isinstance(v, str) and v.strip()]
        if not DEVA.match(dev): audit["not_devanagari"] += 1; continue
        if not re.fullmatch(r"[A-Za-z]+", lat): audit["latin_not_ascii"] += 1; continue
        if var: audit["variants_dropped"] = audit.get("variants_dropped", 0) + 1
        var = []  # LLM "variants" sometimes name a different person (Deepa -> Deepika); keep only the main spelling
        if sim(lat, dev) < 0.7: audit["transliteration_mismatch"] += 1; continue
        if lat.lower() in seen or dev in seen: audit["duplicate"] += 1; continue
        if lat.lower() in taken_latin or dev in taken_deva or any(v.lower() in taken_latin for v in var):
            audit["overlaps_existing_pool"] += 1; continue
        seen |= {lat.lower(), dev}
        kept[part].append(([lat, *var], dev))
        audit["kept"] += 1
    return kept, audit

def make_native(rng, p, reason):
    """v1.make with one side always in Devanagari; EXACT is skipped (cross-script is SCRIPT_VARIANT)."""
    for _ in range(200):
        a, b, hard = v1.make(rng, p, reason)
        both = any("\u0900" <= c <= "\u097f" for c in a + b) and any(c.isascii() and c.isalpha() for c in a + b)
        if both: return a, b
    raise RuntimeError(reason)

def row(prefix, i, a, b, r, hard=True):
    return dict(id=f"{prefix}-{i:04d}", name_a=a, name_b=b, hard=hard, prompt=f"{v1.POLICY}\n\nName A: {a}\nName B: {b}",
                completion=json.dumps({"decision": v1.DECISION[r], "reason": r}), decision=v1.DECISION[r], reason=r)

def contrast_initials(rng, p, n):
    """Twins: 'K Lal Shah' vs 'Kiran Lal Shah' (INITIALS) and 'M Lal Shah' vs 'Kiran Lal Shah' (INITIAL_CONFLICT)."""
    out = []
    while len(out) < n:
        g, m, s = rng.choice(p["given"]), rng.choice(p["mid"]), rng.choice(p["sur"])
        parts = [g, m, s] if rng.random() < 0.7 else [g, s]
        i = rng.choice(range(len(parts) - 1))
        full = [x[0][0] for x in parts]
        native = rng.random() < 0.35
        full_s = " ".join(x[1] for x in parts) if native else " ".join(full)
        ok = list(full); ok[i] = full[i][0]
        bad = list(full); bad[i] = rng.choice([c for c in "ABDGHKLMNPRSTV" if c != full[i][0]])
        for short, r in ((ok, "INITIALS"), (bad, "INITIAL_CONFLICT")):
            a, b = v2.noisy(" ".join(short), rng), full_s
            if rng.random() < 0.25: b = b.upper()
            if rng.random() < 0.5: a, b = b, a
            out.append((a, b, r))
    return out

def one_letter(rng, p, n):
    """Different people one letter apart vs. accepted spellings one letter apart."""
    look = [(x, y) for x, y in p["look"] if lev1(x[0][0], y[0][0])]
    spell = [(x, v) for x in p["given"] + p["sur"] for v in x[0][1:] if lev1(x[0][0], v)]
    out = []
    while len(out) < n:
        s = rng.choice(p["sur"])[0][0]
        if len(out) % 2 == 0:
            x, y = rng.choice(look)
            if rng.random() < 0.5: x, y = y, x
            a, b, r = f"{x[0][0]} {s}", f"{y[0][0]} {s}", "GIVEN_NAME_MISMATCH"
            if rng.random() < 0.3: b = f"{y[1]} {dict((q[0][0], q[1]) for q in p['sur'])[s]}"
        else:
            x, v = rng.choice(spell)
            if x in p["sur"]:
                g = rng.choice(p["given"])[0][0]; a, b, r = f"{g} {x[0][0]}", f"{g} {v}", "SPELLING_VARIANT"
            else:
                a, b, r = f"{x[0][0]} {s}", f"{v} {s}", "SPELLING_VARIANT"
        if rng.random() < 0.25: a = a.upper()
        if rng.random() < 0.5: a, b = b, a
        out.append((a, b, r))
    return out

if __name__ == "__main__":
    lex_path = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    p = v2.pools()
    tr, te = p["train"], p["test"]
    look = {x[0][0]: x for x in v1.parse(NEW_LOOK)}
    tr["look"] = tr["look"] + [(look[a], look[b]) for a, b in NEW_LOOK_PAIRS]
    tr["given"] = tr["given"] + [look[n] for a, b in NEW_LOOK_PAIRS for n in (a, b)]

    taken_latin = {v.lower() for pool in (tr, te) for k in ("given", "sur", "mid") for x in pool[k] for v in x[0]}
    taken_deva = {x[1] for pool in (tr, te) for k in ("given", "sur", "mid") for x in pool[k]}
    for k in ("given", "sur", "mid"):
        assert not {x[1] for x in tr[k]} & {x[1] for x in te[k]}, k

    lex, audit = clean_lexicon(lex_path, taken_latin, taken_deva)
    rng = random.Random(21)
    for k in lex: rng.shuffle(lex[k])
    # Hold out about 40% of the lexicon for the cross-script test slice.
    cut = {k: max(1, int(len(v) * 0.6)) for k, v in lex.items()}
    xtr = {k: v[:cut[k]] for k, v in lex.items()}
    xte = {k: v[cut[k]:] for k, v in lex.items()}
    assert not {x[1] for v in xtr.values() for x in v} & {x[1] for v in xte.values() for x in v}
    def pool(x, base):  # lexicon names, padded with the split's own names where a part is thin
        return dict(given=x["given"] + (base["given"] if len(x["given"]) < 8 else []),
                    mid=x["middle"] + (base["mid"] if len(x["middle"]) < 4 else []),
                    sur=x["surname"] + (base["sur"] if len(x["surname"]) < 8 else []),
                    look=base["look"])
    ptr, pte = pool(xtr, tr), pool(xte, te)

    old = [json.loads(l) for f in ("test.jsonl", "test_v2.jsonl", "train_v2.jsonl") for l in open(D / f, encoding="utf-8")]
    seen = {(r["name_a"], r["name_b"]) for r in old}
    reasons = v1.SAME + v1.PROOF + v1.DIFF

    new = []
    for a, b, r in contrast_initials(rng, tr, 1200) + one_letter(rng, tr, 800):
        if (a, b) not in seen: seen.add((a, b)); new.append((a, b, r))
    i = 0
    while sum(1 for x in new if x[2]) < 2000 + 1100 and i < 5000:
        r = reasons[i % len(reasons)]; i += 1
        if r in ("EXACT", "SPELLING_VARIANT"): continue
        a, b = make_native(rng, ptr, r)
        if (a, b) not in seen: seen.add((a, b)); new.append((a, b, r))
    xtest, i = [], 0
    while len(xtest) < 330 and i < 5000:
        r = reasons[i % len(reasons)]; i += 1
        if r in ("EXACT", "SPELLING_VARIANT"): continue
        a, b = make_native(rng, pte, r)
        if (a, b) not in seen: seen.add((a, b)); xtest.append(row("xs", len(xtest), a, b, r))

    v2rows = [json.loads(l) for l in open(D / "train_v2.jsonl", encoding="utf-8")]
    train = v2rows + [row("train3", k, a, b, r, hard=True) for k, (a, b, r) in enumerate(new)]
    rng.shuffle(train)

    # Leak check against every test set, by name token.
    tok = lambda rows: {t.strip(".").lower() for r in rows for t in (r["name_a"] + " " + r["name_b"]).split() if len(t.strip(".")) > 1}
    hon = {"dr", "kum", "mr", "mrs", "shri", "smt", "sri", "श्री"}
    tests = {f: [json.loads(l) for l in open(D / f, encoding="utf-8")] for f in ("test.jsonl", "test_v2.jsonl")}
    tests["test_xscript.jsonl"] = xtest
    leaks = {f: sorted((tok(rows) & tok(train)) - hon) for f, rows in tests.items()}
    audit["leaks"] = leaks
    assert not any(leaks.values()), leaks

    w = lambda f, rows: (OUT / f).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    w("train_v3.jsonl", train); w("test_xscript.jsonl", xtest)
    w("train_v3_upload.jsonl", [{"prompt": r["prompt"], "completion": r["completion"]} for r in train])
    (OUT / "lexicon_clean.json").write_text(json.dumps(lex, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    audit["train_rows"] = len(train); audit["new_rows"] = Counter(r for _, _, r in new); audit["xscript_test_rows"] = len(xtest)
    (OUT / "cleaning_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=1))
