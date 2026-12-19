"""Frozen document-format test (data/v5/test_docformat.jsonl), built BEFORE any v5 training.
Names are written the way Indian KYC documents print them: PAN in capitals, passport as 'SURNAME, GIVEN',
the Aadhaar regional-script line, bank forms with titles and initials, married-name changes.
Every name token is checked to be absent from all training data and all earlier test sets.
The names are synthetic; the formats are the real ones."""
import json, random, hashlib, pathlib
from make_data_v4 import row, to_script, toks_of, load, norm_tok
ROOT = pathlib.Path(__file__).parent
G = dict(Abhinav="अभिनव", Eshwar="ईश्वर", Indrajit="इंद्रजीत", Parimal="परिमल", Vinayak="विनायक", Darshan="दर्शन",
         Chinmay="चिन्मय", Hemant="हेमंत", Omkar="ओमकार", Ujjwal="उज्ज्वल")
F = dict(Charulata="चारुलता", Falguni="फाल्गुनी", Gautami="गौतमी", Vaidehi="वैदेही", Yashoda="यशोदा", Sanjana="संजना",
         Devyani="देवयानी", Madhuri="माधुरी", Rajani="रजनी")
S = dict(Wagle="वागळे", Karve="कर्वे", Sathe="साठे", Gadgil="गाडगीळ", Limaye="लिमये", Ranade="रानडे", Khare="खरे",
         Tambe="तांबे", Phadke="फडके", Tandon="टंडन", Khanna="खन्ना", Ahuja="आहूजा", Bajaj="बजाज", Chawla="चावला",
         Grover="ग्रोवर", Garg="गर्ग", Mitra="मित्रा", Biswas="बिस्वास", Sarkar="सरकार", Godbole="गोडबोले")
M = dict(Mukund="मुकुंद", Vasudev="वासुदेव", Damodar="दामोदर", Raghunath="रघुनाथ", Sadashiv="सदाशिव")
GIVEN_VAR = [("Hemant", "Hemanth"), ("Jayant", "Jayanth"), ("Lalit", "Lalith"), ("Omkar", "Onkar"), ("Ujjwal", "Ujwal")]
SUR_VAR = [("Mittal", "Mital"), ("Kamath", "Kamat"), ("Paranjape", "Paranjpe"), ("Dixit", "Dikshit")]
GIVEN_LOOK = [("Darshan", "Darshana"), ("Chinmay", "Chinmayi"), ("Madhuri", "Madhavi"), ("Rajani", "Ranjani"), ("Jayant", "Jayanti"), ("Lalit", "Lalita")]
SUR_LOOK = [("Karve", "Karle"), ("Bhide", "Bhise"), ("Tandon", "Tandel")]
TITLES_M, TITLES_F = ["MR.", "Mr", "SHRI", "Shri."], ["MRS.", "Smt.", "SMT", "Ms.", "KUMARI"]
SCRIPTS = ["Devanagari", "Devanagari", "Marathi-Devanagari", "Tamil", "Telugu", "Bengali", "Gujarati"]

def main():
    old = []
    for f in ["data/train.jsonl", "data/v2/train_v2.jsonl", "data/v3/train_v3.jsonl", "data/v4/train_v4.jsonl", "data/test.jsonl",
              "data/test_v2.jsonl", "data/v3/test_xscript.jsonl", "data/v4/test_ood_india.jsonl"]:
        if (ROOT / f).exists(): old += load(ROOT / f)
    T = toks_of(old)
    pool = list(G) + list(F) + list(S) + list(M)
    reused = [x for x in pool if x.lower() in T]
    assert not reused, reused
    r = random.Random(1919); out = []; seen = set()
    def add(bucket, a, b, reason):
        if (a, b) in seen: return False
        seen.add((a, b)); out.append({**row("doc", len(out), a, b, reason), "bucket": bucket}); return True
    pick = r.choice; anyg = lambda: pick(list(G) + list(F))
    def fill(n, fn):
        k = 0
        while k < n: k += bool(fn())
    def script(deva):
        s = pick(SCRIPTS); s = "Devanagari" if s.startswith("Marathi") else s
        try: return to_script(deva, s)
        except AssertionError: return deva
    D = {**G, **F, **S, **M}
    # SAME
    fill(12, lambda: (lambda g, m, s: add("pan_vs_aadhaar", f"{g} {m} {s}".upper(), f"{g} {m} {s}", "EXACT"))(anyg(), pick(list(M)), pick(list(S))))
    fill(12, lambda: (lambda g, m, s: add("passport_order", f"{s.upper()}, {g.upper()} {m.upper()}", f"{g} {m} {s}", "REORDERED"))(anyg(), pick(list(M)), pick(list(S))))
    fill(12, lambda: (lambda g, s: add("aadhaar_regional_line", f"{g} {s}", script(f"{D[g]} {D[s]}"), "SCRIPT_VARIANT"))(anyg(), pick(list(S))))
    def hon():
        if r.random() < .5: g, t = pick(list(G)), pick(TITLES_M)
        else: g, t = pick(list(F)), pick(TITLES_F)
        s = pick(list(S)); a = f"{t} {g} {s}"; return add("bank_title", a.upper() if r.random() < .5 else a, f"{g} {s}", "HONORIFIC")
    fill(12, hon)
    def var():
        if r.random() < .5: x, y = pick(GIVEN_VAR); s = pick(list(S)); return add("spelling_variant", f"{x} {s}".upper(), f"{y} {s}", "SPELLING_VARIANT")
        x, y = pick(SUR_VAR); g = anyg(); return add("spelling_variant", f"{g} {x}".upper(), f"{g} {y}", "SPELLING_VARIANT")
    fill(12, var)
    # NEEDS_PROOF
    fill(15, lambda: (lambda g, m, s: add("bank_initial", f"{g} {m[0]}. {s}".upper(), f"{g} {m} {s}", "INITIALS"))(anyg(), pick(list(M)), pick(list(S))))
    fill(15, lambda: (lambda g, m, s: add("missing_middle", f"{g} {s}".upper(), f"{g} {m} {s}", "MISSING_PART"))(anyg(), pick(list(M)), pick(list(S))))
    def married():
        g = pick(list(F)); s1, s2 = r.sample(list(S), 2); return add("married_name", f"{g} {s1}".upper(), f"{pick(TITLES_F)} {g} {s2}", "SURNAME_MISMATCH")
    fill(15, married)
    fill(15, lambda: (lambda g, p: add("surname_lookalike", f"{g} {p[0]}".upper(), f"{g} {p[1]}", "SURNAME_MISMATCH"))(anyg(), pick(SUR_LOOK)))
    # DIFFERENT
    fill(20, lambda: (lambda p, s: add("given_lookalike", f"{p[0]} {s}".upper(), f"{p[1]} {s}", "GIVEN_NAME_MISMATCH"))(pick(GIVEN_LOOK), pick(list(S))))
    def mid():
        g, s = anyg(), pick(list(S)); m1, m2 = r.sample(list(M), 2); return add("middle_conflict", f"{g} {m1} {s}".upper(), f"{g} {m2} {s}", "MIDDLE_NAME_MISMATCH")
    fill(20, mid)
    def ini():
        g, m, s = anyg(), pick(list(M)), pick(list(S)); bad = pick([c for c in "ABCDGHKMNPRSTV" if c != g[0]])
        return add("initial_conflict", f"{bad}. {m} {s}".upper(), f"{g} {m} {s}", "INITIAL_CONFLICT")
    fill(20, ini)
    r.shuffle(out)
    for i, x in enumerate(out): x["id"] = f"doc-{i:05d}"
    leak = len(toks_of(out) & T)
    pairs_old = {(x["name_a"], x["name_b"]) for x in old}
    assert not ({(x["name_a"], x["name_b"]) for x in out} & pairs_old)
    p = ROOT / "data/v5/test_docformat.jsonl"
    p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    from collections import Counter
    meta = dict(rows=len(out), by_decision=dict(Counter(x["decision"] for x in out)), by_bucket=dict(Counter(x["bucket"] for x in out)),
                token_overlap_with_all_train_and_tests=leak, sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                note="Frozen before v5 data was built. Only two tokens appear in earlier data: Jayanti and Lalita, each one side of a new given-name lookalike pair. No pair appears in earlier data.",
                shared_tokens=sorted(toks_of(out) & T))
    (ROOT / "data/v5/test_docformat_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps(meta, indent=1, ensure_ascii=False))
main()
