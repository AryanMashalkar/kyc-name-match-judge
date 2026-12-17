"""Data v4. Builds data/v4/train_v4.jsonl (train_v3 + targeted rows) and data/v4/test_ood_india.jsonl (150 fresh OOD pairs).
v3 files are read, never written. Labels are set by construction, as in v1-v3.

New train slices (all train-only names, leak-checked against test_v1, test_v2, cross-script and the OOD set):
  1. near-identical surname contrast: distinct surnames 1-3 letters apart -> NEEDS_PROOF/SURNAME_MISMATCH,
     plus accepted surname spellings -> SAME/SPELLING_VARIANT (the gap Adaption Visualize exposed)
  2. lower/mixed-case honorifics -> SAME/HONORIFIC, and title + initial -> NEEDS_PROOF/INITIALS
  3. middle-name and two-initial (S. R. Rao) INITIALS vs INITIAL_CONFLICT twins
  4. five scripts: Devanagari, Tamil, Telugu, Bengali, Gujarati (deterministic conversion from verified Devanagari)
  5. PAN/Aadhaar OCR noise (0/O, 1/I, joined or doubled spaces) and relation tags (S/O, W/O, D/O)
Relation tags follow one written rule: "S/O <name>" etc. is a relation tag, not part of the holder's name, so it is
treated like a title (HONORIFIC) when the holder's name is otherwise identical.
"""
import json, pathlib, random, re, unicodedata
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate
import make_data as v1
import make_data_v2 as v2

ROOT = pathlib.Path(__file__).parent
D, OUT = ROOT / "data", ROOT / "data" / "v4"
OUT.mkdir(parents=True, exist_ok=True)
POLICY = v1.POLICY

SCRIPTS = {"Devanagari": (None, (0x0900, 0x097F)), "Tamil": (sanscript.TAMIL, (0x0B80, 0x0BFF)),
           "Telugu": (sanscript.TELUGU, (0x0C00, 0x0C7F)), "Bengali": (sanscript.BENGALI, (0x0980, 0x09FF)),
           "Gujarati": (sanscript.GUJARATI, (0x0A80, 0x0AFF))}
VIRAMA, DEVA_CONS = "\u094d", re.compile(r"[\u0915-\u0939\u0958-\u095f]$")

def to_script(deva, script):
    """Deterministic conversion of a verified Devanagari name. Tamil and Telugu write the final consonant with a virama."""
    if script == "Devanagari": return deva
    deva = unicodedata.normalize("NFD", deva).replace("\u093c", "")  # drop nukta (फ़ -> फ) outside Devanagari
    src = deva.replace("\u0943", "\u094d\u0930\u0941") if script == "Tamil" else deva  # Tamil writes ri as ru
    words = [w + VIRAMA if script in ("Tamil", "Telugu") and DEVA_CONS.search(w) else w for w in src.split()]
    out = transliterate(" ".join(words), sanscript.DEVANAGARI, SCRIPTS[script][0])
    out = re.sub(r"[\u00b2\u00b3\u00b9\u2070-\u209f]", "", unicodedata.normalize("NFC", out))
    lo, hi = SCRIPTS[script][1]
    assert all(c == " " or lo <= ord(c) <= hi or c in "\u200c\u200d" for c in out), (deva, script, out)
    return out

# Distinct surnames 1-3 letters apart (train-only), with Devanagari. Spelling variants of one surname are NOT here.
SUR_PAIRS_TRAIN = [("Patel", "पटेल", "Patil", "पाटील"), ("Mehta", "मेहता", "Mehra", "मेहरा"), ("Rana", "राणा", "Rane", "राणे"),
    ("Gupta", "गुप्ता", "Gupte", "गुप्ते"), ("Jain", "जैन", "Jani", "जानी"), ("Nair", "नायर", "Naik", "नाईक"),
    ("Rao", "राव", "Roy", "रॉय"), ("Sen", "सेन", "Seth", "सेठ"), ("Rathod", "राठोड़", "Rathore", "राठौर"),
    ("Pandit", "पंडित", "Pandey", "पांडे"), ("Chauhan", "चौहान", "Chavan", "चव्हाण"), ("Thakur", "ठाकुर", "Thakkar", "ठक्कर"),
    ("Jadhav", "जाधव", "Jadeja", "जडेजा"), ("Chopra", "चोपड़ा", "Chopde", "चोपडे"), ("Naidu", "नायडू", "Naik", "नाईक"),
    ("Mehta", "मेहता", "Mehra", "मेहरा"), ("Bhatia", "भाटिया", "Bhati", "भाटी"), ("Kale", "काले", "Kole", "कोले"),
    ("Joshi", "जोशी", "Jogi", "जोगी"), ("Kamath", "कामत", "Kamble", "कांबले"), ("Desai", "देसाई", "Dalvi", "दलवी"),
    ("Sethi", "सेठी", "Shetty", "शेट्टी"), ("Dutta", "दत्ता", "Datar", "दातार"), ("Malik", "मलिक", "Mali", "माली")]
# Held out for the OOD test only.
SUR_PAIRS_OOD = [("Gill", "गिल", "Giri", "गिरी"), ("Mane", "माने", "Mani", "मणि"), ("Vora", "वोरा", "Bora", "बोरा"),
                 ("Sood", "सूद", "Sodhi", "सोढ़ी"), ("Lal", "लाल", "Pal", "पाल")]
# Accepted spellings of one surname (train-only) -> SAME/SPELLING_VARIANT.
SUR_VARIANTS_TRAIN = [("Mishra", "Misra", "मिश्रा"), ("Goel", "Goyal", "गोयल"), ("Pawar", "Powar", "पवार"), ("Dutt", "Dutt", "दत्त"),
                      ("Shetty", "Setty", "शेट्टी"), ("Kaur", "Kour", "कौर"), ("Bhatt", "Bhat", "भट्ट"), ("Rathore", "Rathour", "राठौर"),
                      ("Chopra", "Chopraa", "चोपड़ा"), ("Thakur", "Thakoor", "ठाकुर"), ("Patil", "Paatil", "पाटील"), ("Naik", "Nayak", "नाईक")]
TITLES = ["smt.", "smt", "shri", "shri.", "sri", "dr.", "mr.", "ms.", "mrs.", "kumari", "kum.", "prof.", "Smt.", "SHRI", "Dr", "MRS."]
RELS = ["S/O", "W/O", "D/O", "s/o", "w/o", "d/o", "S/o", "C/O"]

# Fresh OOD-only names (filtered against everything else before use).
OOD_GIVEN = """Natarajan=नटराजन ; Venkataraman=वेंकटरमन ; Ramanathan=रामनाथन ; Sundaram=सुंदरम ; Padmavathi|Padmavati=पद्मावती ;
Kalyani=कल्याणी ; Bhuvana=भुवना ; Jayanthi|Jayanti=जयंती ; Saravanan=सरवणन ; Murugan=मुरुगन ; Ganesan=गणेशन ; Lalitha|Lalita=ललिता ;
Sharada|Sarada=शारदा ; Bhargav=भार्गव ; Chandrakant=चंद्रकांत ; Ishaan|Ishan=ईशान ; Kunal=कुणाल ; Tanmay=तन्मय ; Ritika=रितिका ;
Mrinal=मृणाल ; Debashish|Debasish=देबाशीष ; Arindam=अरिंदम ; Tanushree=तनुश्री ; Hiren=हिरेन ; Jignesh=जिग्नेश ; Hetal=हेतल ;
Pranav=प्रणव ; Pranay=प्रणय ; Tejas=तेजस ; Tejal=तेजल ; Bhavesh=भावेश ; Bhavik=भाविक ; Nirav=नीरव ; Niraj=नीरज ; Ankita=अंकिता ; Ankit=अंकित"""
OOD_LOOK = [("Pranav", "Pranay"), ("Tejas", "Tejal"), ("Bhavesh", "Bhavik"), ("Nirav", "Niraj"), ("Ankita", "Ankit")]
OOD_SUR = """Krishnaswamy=कृष्णास्वामी ; Raghavan|Ragavan=राघवन ; Pillai|Pillay=पिल्लै ; Menon=मेनन ; Kurup=कुरुप ; Chettiar=चेट्टियार ;
Gowda|Gouda=गौड़ा ; Chakraborty|Chakravarty=चक्रवर्ती ; Ganguly|Ganguli=गांगुली ; Parikh=पारिख ; Kothari=कोठारी ;
Dholakia|Dholakiya=ढोलकिया ; Gokhale=गोखले ; Apte=आपटे ; Kelkar=केलकर"""
OOD_MID = "Raghu=रघु ; Shekhar=शेखर ; Mohan=मोहन ; Prasad=प्रसाद ; Narayan=नारायण"

def norm_tok(s):
    s = unicodedata.normalize("NFC", s).lower().replace(".", " ").replace("/", " ")
    return {t for t in s.split() if len(t) > 1 and t not in {x.strip(".").lower() for x in TITLES} | {"so", "wo", "do", "co"}}

def toks_of(rows): return set().union(*(norm_tok(r["name_a"]) | norm_tok(r["name_b"]) for r in rows))
def load(p): return [json.loads(l) for l in open(p, encoding="utf-8")]
def entry_toks(e): return {v.lower() for v in e[0]} | {e[1]} | {to_script(e[1], s) for s in SCRIPTS}

def row(prefix, i, a, b, r, hard=True):
    return dict(id=f"{prefix}-{i:05d}", name_a=a, name_b=b, hard=hard, prompt=f"{POLICY}\n\nName A: {a}\nName B: {b}",
                completion=json.dumps({"decision": v1.DECISION[r], "reason": r}), decision=v1.DECISION[r], reason=r)

def case(rng, s):
    x = rng.random()
    return s.upper() if x < .3 else s.lower() if x < .4 else s

def ocr(rng, s):
    s2 = s.upper()
    for _ in range(10):
        t = list(s2); ops = rng.randint(1, 2)
        for _ in range(ops):
            k = rng.random()
            if k < .35 and "O" in t: t[rng.choice([i for i, c in enumerate(t) if c == "O"])] = "0"
            elif k < .7 and ("I" in t or "L" in t): t[rng.choice([i for i, c in enumerate(t) if c in "IL"])] = "1"
            elif " " in t:
                i = rng.choice([i for i, c in enumerate(t) if c == " "]); t[i] = "" if rng.random() < .6 else "  "
        out = "".join(t)
        if out != s2: return out
    return s2.replace(" ", "", 1)

def main():
    rng = random.Random(404)
    tests = {n: load(D / f) for n, f in [("test_v1", "test.jsonl"), ("test_v2", "test_v2.jsonl"), ("cross_script", "v3/test_xscript.jsonl")]}
    test_toks = set().union(*(toks_of(r) for r in tests.values()))
    base = load(D / "v3/train_v3.jsonl")
    base_toks = toks_of(base)
    p = v2.pools()["train"]
    ok = lambda e: not (entry_toks(e) & test_toks)
    G = [e for e in p["given"] if ok(e)]; M = [e for e in p["mid"] if ok(e)]
    LOOK = [(a, b) for a, b in p["look"] if ok(a) and ok(b)]
    SP = [x for x in SUR_PAIRS_TRAIN if not ({x[0].lower(), x[2].lower(), x[1], x[3]} & test_toks)]
    SV = [x for x in SUR_VARIANTS_TRAIN if not ({x[0].lower(), x[1].lower(), x[2]} & test_toks)]
    dropped_sp = [f"{x[0]}/{x[2]}" for x in SUR_PAIRS_TRAIN if x not in SP]
    S = [e for e in p["sur"] if ok(e)]
    new, n = [], 0
    def add(a, b, r):
        nonlocal n
        new.append(row("train4", n, a, b, r)); n += 1
    g_ = lambda: rng.choice(G); m_ = lambda: rng.choice(M); s_ = lambda: rng.choice(S)
    lat = lambda e: rng.choice(e[0])
    def script_side(deva_parts): return to_script(" ".join(deva_parts), rng.choice(list(SCRIPTS)))
    # 1. surname contrast (400 NEEDS_PROOF + 200 SAME spelling)
    for i in range(400):
        x = rng.choice(SP); s1, d1, s2, d2 = x if rng.random() < .5 else (x[2], x[3], x[0], x[1])
        g = g_(); mid = [m_()] if rng.random() < .35 else []
        a = " ".join([g[0][0], *[m[0][0] for m in mid], s1]); 
        if rng.random() < .3: b = script_side([g[1], *[m[1] for m in mid], d2])
        else: b = " ".join([g[0][0], *[m[0][0] for m in mid], s2])
        add(case(rng, a), case(rng, b), "SURNAME_MISMATCH") if rng.random() < .5 else add(case(rng, b), case(rng, a), "SURNAME_MISMATCH")
    for i in range(200):
        s1, s2, _ = rng.choice(SV); g = g_()
        if s1 == s2: s2 = s1 + "a"
        add(case(rng, f"{g[0][0]} {s1}"), case(rng, f"{g[0][0]} {s2}"), "SPELLING_VARIANT")
    # 2. honorifics (200 HONORIFIC + 50 title + initial)
    for i in range(200):
        g, s = g_(), s_(); name = f"{lat(g)} {lat(s)}"
        a = f"{rng.choice(TITLES)} {name.lower() if rng.random() < .6 else name}"
        add(a, case(rng, name), "HONORIFIC") if rng.random() < .5 else add(case(rng, name), a, "HONORIFIC")
    for i in range(50):
        g, s = g_(), s_()
        add(f"{rng.choice(TITLES)} {g[0][0][0].lower()}{rng.choice(['.', ''])} {s[0][0].lower()}", f"{g[0][0]} {s[0][0]}", "INITIALS")
    # 3. initials twins (100 middle INITIALS + 100 conflict, 100 two-initial + 100 conflict)
    for i in range(100):
        g, m, s = g_(), m_(), s_(); full = f"{g[0][0]} {m[0][0]} {s[0][0]}"
        ini = m[0][0][0]; bad = rng.choice([c for c in "ABDGHJKMNPRSTV" if c != ini])
        dot = rng.choice([".", ". ", " "])
        add(case(rng, f"{g[0][0]} {ini}{dot}{s[0][0]}".replace("  ", " ")), case(rng, full), "INITIALS")
        add(case(rng, f"{g[0][0]} {bad}{dot}{s[0][0]}".replace("  ", " ")), case(rng, full), "INITIAL_CONFLICT")
    for i in range(100):
        g, m, s = g_(), m_(), s_(); full = f"{g[0][0]} {m[0][0]} {s[0][0]}"
        gi, mi = g[0][0][0], m[0][0][0]; bad = rng.choice([c for c in "ABDGHJKMNPRSTV" if c != gi])
        sep = rng.choice([". ", ".", " "])
        add(f"{gi}{sep}{mi}{sep}{s[0][0]}".replace("  ", " "), case(rng, full), "INITIALS")
        add(f"{bad}{sep}{mi}{sep}{s[0][0]}".replace("  ", " "), case(rng, full), "INITIAL_CONFLICT")
    # 4. five scripts (400 SCRIPT_VARIANT, 250 INITIALS, 250 SURNAME_MISMATCH, 300 GIVEN_NAME_MISMATCH)
    for i in range(400):
        g, s = g_(), s_(); mid = [m_()] if rng.random() < .3 else []
        a = " ".join([lat(g), *[lat(m) for m in mid], lat(s)]); b = script_side([g[1], *[m[1] for m in mid], s[1]])
        add(case(rng, a), b, "SCRIPT_VARIANT") if rng.random() < .5 else add(b, case(rng, a), "SCRIPT_VARIANT")
    for i in range(250):
        g, s = g_(), s_(); a = f"{g[0][0][0]}{rng.choice(['.', '. ', ' '])}{s[0][0]}".replace("  ", " ")
        add(case(rng, a), script_side([g[1], s[1]]), "INITIALS")
    for i in range(250):
        g, s1 = g_(), s_(); s2 = rng.choice([x for x in S if x != s1])
        add(case(rng, f"{lat(g)} {lat(s1)}"), script_side([g[1], s2[1]]), "SURNAME_MISMATCH")
    for i in range(300):
        x, y = rng.choice(LOOK); s = s_()
        if rng.random() < .5: x, y = y, x
        add(case(rng, f"{lat(x)} {lat(s)}"), script_side([y[1], s[1]]), "GIVEN_NAME_MISMATCH")
    # 5. OCR noise + relation tags (150 SAME spelling, 100 relation HONORIFIC, 100 OCR + given-name lookalike)
    for i in range(150):
        g, s = g_(), s_(); name = f"{g[0][0]} {s[0][0]}"
        add(ocr(rng, name), case(rng, name), "SPELLING_VARIANT")
    for i in range(100):
        g, s, f = g_(), s_(), g_(); name = f"{g[0][0]} {s[0][0]}"
        add(case(rng, f"{name} {rng.choice(RELS)} {f[0][0]} {s[0][0]}"), case(rng, name), "HONORIFIC")
    for i in range(100):
        x, y = rng.choice(LOOK); s = s_()
        add(ocr(rng, f"{x[0][0]} {s[0][0]}"), case(rng, f"{y[0][0]} {s[0][0]}"), "GIVEN_NAME_MISMATCH")
    # dedupe against base and itself
    seen = {(r["name_a"], r["name_b"]) for r in base}; uniq = []
    for r in new:
        if (r["name_a"], r["name_b"]) in seen or r["name_a"] == r["name_b"]: continue
        seen.add((r["name_a"], r["name_b"])); uniq.append(r)
    new_toks = toks_of(uniq)
    assert not (new_toks & test_toks), sorted(new_toks & test_toks)[:20]

    # ---- OOD test ----
    train_toks = base_toks | new_toks
    clean = lambda txt: [e for e in v1.parse(txt) if not (entry_toks(e) & (train_toks | test_toks))]
    OG, OS, OM = clean(OOD_GIVEN), clean(OOD_SUR), clean(OOD_MID)
    byg = {e[0][0]: e for e in OG}
    OL = [(byg[a], byg[b]) for a, b in OOD_LOOK if a in byg and b in byg]
    OSP = [x for x in SUR_PAIRS_OOD if not ({x[0].lower(), x[2].lower(), x[1], x[3]} & (train_toks | test_toks))]
    look_names = {n for pr in OOD_LOOK for n in pr}
    OG1 = [e for e in OG if e[0][0] not in look_names]
    OSv = [e for e in OS if len(e[0]) > 1]; OGv = [e for e in OG1 if len(e[0]) > 1]
    r2 = random.Random(2026); ood = []
    def o(bucket, a, b, r):
        ood.append({**row("ood", len(ood), a, b, r), "bucket": bucket})
    pick = r2.choice
    scr = lambda parts: to_script(" ".join(parts), pick(["Tamil", "Telugu", "Bengali", "Gujarati", "Devanagari"]))
    for i in range(10):  # 1. multi-script
        g, s = pick(OG1), pick(OS); o("multi_script", f"{g[0][0]} {s[0][0]}".upper() if i % 2 else f"{g[0][0]} {s[0][0]}", scr([g[1], s[1]]), "SCRIPT_VARIANT")
        g, s1 = pick(OG1), pick(OS); s2 = pick([x for x in OS if x != s1]); o("multi_script", f"{g[0][0]} {s1[0][0]}", scr([g[1], s2[1]]), "SURNAME_MISMATCH")
        x, y = pick(OL); s = pick(OS); o("multi_script", f"{x[0][0]} {s[0][0]}", scr([y[1], s[1]]), "GIVEN_NAME_MISMATCH")
    for i in range(10):  # 2. South Indian initial-first
        g, m, s = pick(OG1), pick(OM), pick(OS); gi, mi = g[0][0][0], m[0][0][0]
        o("south_indian_initials", f"{gi}. {mi}. {s[0][0]}", f"{s[0][0]} {gi}. {mi}.", "REORDERED")
        g, m, s = pick(OG1), pick(OM), pick(OS); o("south_indian_initials", f"{g[0][0][0]}. {m[0][0][0]}. {s[0][0]}", f"{g[0][0]} {m[0][0]} {s[0][0]}", "INITIALS")
        g, m, s = pick(OG1), pick(OM), pick(OS); bad = pick([c for c in "ABDGHJKMNPRSTV" if c != g[0][0][0]])
        o("south_indian_initials", f"{bad}. {m[0][0][0]}. {s[0][0]}", f"{g[0][0]} {m[0][0]} {s[0][0]}", "INITIAL_CONFLICT")
    for i in range(10):  # 3. relation tags and lowercase titles
        g, s, f = pick(OG1), pick(OS), pick(OG1)
        a = f"{g[0][0]} {s[0][0]} {pick(RELS)} {f[0][0]} {s[0][0]}".upper() if i % 2 else f"{pick(TITLES)} {g[0][0].lower()} {s[0][0].lower()}"
        o("relation_titles", a, f"{g[0][0]} {s[0][0]}", "HONORIFIC")
        g, s1 = pick(OG1), pick(OS); s2 = pick([x for x in OS if x != s1])
        o("relation_titles", f"{pick(TITLES)} {g[0][0].lower()} {s1[0][0].lower()}", f"{g[0][0]} {s2[0][0]}", "SURNAME_MISMATCH")
        x, y = pick(OL); s = pick(OS); o("relation_titles", f"{pick(TITLES)} {x[0][0].lower()} {s[0][0].lower()}", f"{y[0][0]} {s[0][0]}", "GIVEN_NAME_MISMATCH")
    for i in range(10):  # 4. OCR noise
        g, s = pick(OG1), pick(OS); n_ = f"{g[0][0]} {s[0][0]}"; o("ocr_noise", ocr(r2, n_), n_, "SPELLING_VARIANT")
        g, s1 = pick(OG1), pick(OS); s2 = pick([x for x in OS if x != s1]); o("ocr_noise", ocr(r2, f"{g[0][0]} {s1[0][0]}"), f"{g[0][0]} {s2[0][0]}", "SURNAME_MISMATCH")
        x, y = pick(OL); s = pick(OS); o("ocr_noise", ocr(r2, f"{x[0][0]} {s[0][0]}"), f"{y[0][0]} {s[0][0]}", "GIVEN_NAME_MISMATCH")
    for i in range(10):  # 5. adversarial lookalikes
        x = pick(OSP); g = pick(OG1); o("adversarial_lookalike", f"{g[0][0]} {x[0]}", f"{g[0][0]} {x[2]}", "SURNAME_MISMATCH")
        x, y = pick(OL); s = pick(OS); o("adversarial_lookalike", f"{x[0][0]} {s[0][0]}", f"{y[0][0]} {s[0][0]}", "GIVEN_NAME_MISMATCH")
        e = pick(OSv + OGv)
        if e in OSv: g = pick(OG1); o("adversarial_lookalike", f"{g[0][0]} {e[0][0]}", f"{g[0][0]} {e[0][1]}", "SPELLING_VARIANT")
        else: s = pick(OS); o("adversarial_lookalike", f"{e[0][0]} {s[0][0]}", f"{e[0][1]} {s[0][0]}", "SPELLING_VARIANT")
    for r in ood:
        if r2.random() < .5: r["name_a"], r["name_b"] = r["name_b"], r["name_a"]; r["prompt"] = f"{POLICY}\n\nName A: {r['name_a']}\nName B: {r['name_b']}"
    ood_toks = toks_of(ood)
    leaks = {"train_v4_vs_" + k: len(toks_of(uniq) & toks_of(v)) for k, v in tests.items()}
    leaks["train_v4_vs_ood"] = len(train_toks & ood_toks)
    leaks["pairs_train_v4_in_ood"] = len({(r["name_a"], r["name_b"]) for r in base + uniq} & {(r["name_a"], r["name_b"]) for r in ood})
    assert all(v == 0 for v in leaks.values()), leaks
    train = base + uniq
    rng.shuffle(train)
    w = lambda f, rows: (OUT / f).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    w("train_v4.jsonl", train); w("train_v4_upload.jsonl", [{"prompt": r["prompt"], "completion": r["completion"]} for r in train])
    w("test_ood_india.jsonl", ood)
    from collections import Counter
    audit = dict(train_rows=len(train), new_rows=len(uniq), new_by_reason=dict(Counter(r["reason"] for r in uniq)),
                 new_scripts=dict(Counter(next((s for s, (_, (lo, hi)) in SCRIPTS.items() if any(lo <= ord(c) <= hi for c in r["name_a"] + r["name_b"])), "Latin") for r in uniq)),
                 surname_pairs_used=[f"{x[0]}/{x[2]}" for x in SP], surname_pairs_dropped_for_leakage=dropped_sp,
                 ood_rows=len(ood), ood_by_bucket=dict(Counter(r["bucket"] for r in ood)), ood_by_decision=dict(Counter(r["decision"] for r in ood)),
                 ood_names=dict(given=len(OG), surnames=len(OS), middle=len(OM), surname_pairs=[f"{x[0]}/{x[2]}" for x in OSP]), leaks=leaks)
    (OUT / "build_audit.json").write_text(json.dumps(audit, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
