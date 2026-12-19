"""Data v5 = train_v4 + targeted rows for v4's main weakness: one-letter given-name lookalikes (Tejas/Tejal,
Ankit/Ankita) accepted as spelling variants, especially under document noise (titles, relation tags, OCR, merged
spaces, other scripts). Each lookalike row has a contrasting SAME row with the same noise, so the model learns that
noise is not the signal. Every new token is checked against all five test sets (token overlap must be 0).
The frozen document-format test (data/v5/test_docformat.jsonl) was built before this file existed."""
import json, random, hashlib, pathlib
from collections import Counter
from make_data_v4 import row, to_script, toks_of, load, ocr, TITLES, RELS, SUR_PAIRS_TRAIN, POLICY
import make_data_v2 as v2
ROOT = pathlib.Path(__file__).parent; OUT = ROOT / "data/v5"
LOOK = dict(Ramesh="रमेश", Rajesh="राजेश", Rakesh="राकेश", Hitesh="हितेश", Ritesh="रितेश", Mitesh="मितेश", Nitesh="नितेश",
    Paresh="परेश", Naresh="नरेश", Manish="मनीष", Manisha="मनीषा", Sonal="सोनल", Sonali="सोनाली", Rupal="रूपल", Rupali="रूपाली",
    Akhil="अखिल", Akhila="अखिला", Rahul="राहुल", Rahil="राहिल", Sahil="साहिल", Sahir="साहिर", Aman="अमन", Amar="अमर",
    Rajat="रजत", Rajan="राजन", Sachin="सचिन", Sachit="सचित", Meena="मीना", Teena="टीना", Leela="लीला", Neela="नीला",
    Rohini="रोहिणी", Mohini="मोहिनी", Rekha="रेखा", Lekha="लेखा", Jaya="जया", Maya="माया", Kamal="कमल", Kamala="कमला",
    Vimal="विमल", Vimala="विमला", Nirmal="निर्मल", Nirmala="निर्मला", Shyam="श्याम", Shyama="श्यामा", Vinit="विनीत",
    Vinita="विनीता", Ashwin="अश्विन", Ashwini="अश्विनी", Harish="हरीश", Girish="गिरीश", Kishore="किशोर", Kishori="किशोरी",
    Anup="अनूप", Anupa="अनुपा", Dev="देव", Devi="देवी", Mayur="मयूर", Mayuri="मयूरी", Hemal="हेमल", Hemali="हेमाली",
    Jatin="जतिन", Nitin="नितिन", Nilesh="निलेश")
PAIRS = [("Ramesh", "Rajesh"), ("Rajesh", "Rakesh"), ("Hitesh", "Ritesh"), ("Mitesh", "Nitesh"), ("Paresh", "Naresh"),
    ("Manish", "Manisha"), ("Sonal", "Sonali"), ("Rupal", "Rupali"), ("Akhil", "Akhila"), ("Rahul", "Rahil"), ("Sahil", "Sahir"),
    ("Aman", "Amar"), ("Rajat", "Rajan"), ("Sachin", "Sachit"), ("Meena", "Teena"), ("Leela", "Neela"), ("Rohini", "Mohini"),
    ("Rekha", "Lekha"), ("Jaya", "Maya"), ("Kamal", "Kamala"), ("Vimal", "Vimala"), ("Nirmal", "Nirmala"), ("Shyam", "Shyama"),
    ("Vinit", "Vinita"), ("Ashwin", "Ashwini"), ("Harish", "Girish"), ("Kishore", "Kishori"), ("Anup", "Anupa"), ("Dev", "Devi"),
    ("Mayur", "Mayuri"), ("Hemal", "Hemali"), ("Jatin", "Nitin"), ("Nilesh", "Mitesh")]
SCR = ["Devanagari", "Tamil", "Telugu", "Bengali", "Gujarati"]

def main():
    tests = {k: load(ROOT / p) for k, p in dict(test_v1="data/test.jsonl", test_v2="data/test_v2.jsonl",
             cross_script="data/v3/test_xscript.jsonl", ood_india="data/v4/test_ood_india.jsonl",
             docformat="data/v5/test_docformat.jsonl").items()}
    TT = set().union(*(toks_of(v) for v in tests.values()))
    pool = v2.pools()["train"]
    SUR = [s for s in pool["sur"] if not ({x.lower() for x in s[0]} & TT)]
    GV = [g for g in pool["given"] if len(g[0]) > 1 and not ({x.lower() for x in g[0]} & TT)]  # spelling-variant given names
    GX = [g for g in pool["given"] if not ({x.lower() for x in g[0]} & TT)]
    PAIRS_OK = [p for p in PAIRS if not ({x.lower() for x in p} & TT)]
    SP = [x for x in SUR_PAIRS_TRAIN if not ({x[0].lower(), x[2].lower()} & TT)]
    rng = random.Random(55); new = []; seen = set()
    def add(a, b, reason):
        if rng.random() < .5: a, b = b, a
        if (a, b) in seen or a == b: return
        seen.add((a, b)); new.append(row("v5", len(new), a, b, reason))
    pick = rng.choice
    def noisy(given_a, given_b, sur, deva_a, deva_b, same_reason):
        """One row with the same noise applied; given_a vs given_b decides the label."""
        mode = pick(["plain", "caps", "title", "relation", "ocr", "merged", "script"])
        diff = same_reason is None
        A, B = f"{given_a} {sur[0][0]}", f"{given_b} {pick(sur[0])}" if not diff else f"{given_b} {sur[0][0]}"
        reason = "GIVEN_NAME_MISMATCH" if diff else same_reason
        if mode == "caps": A = A.upper()
        elif mode == "title": A = f"{pick(TITLES)} {A.lower()}"; reason = reason if diff or same_reason != "EXACT" else "HONORIFIC"
        elif mode == "relation":
            f = pick(GX)[0][0]; A = f"{A} {pick(RELS)} {f} {sur[0][0]}".upper(); reason = reason if diff or same_reason != "EXACT" else "HONORIFIC"
        elif mode == "ocr": A = ocr(rng, A); reason = reason if diff else "SPELLING_VARIANT"
        elif mode == "merged": A = A.replace(" ", "").upper(); reason = reason if diff else "SPELLING_VARIANT"
        elif mode == "script":
            try: A = to_script(f"{deva_a} {sur[1]}", pick(SCR)); reason = reason if diff else "SCRIPT_VARIANT"
            except AssertionError: pass
        if same_reason == "EXACT" and mode in ("plain", "caps"): return  # plain exact pairs are already plentiful
        add(A, B, reason)
    for _ in range(2200):  # DIFFERENT: one-letter lookalikes under noise
        x, y = pick(PAIRS_OK); s = pick(SUR)
        if rng.random() < .5: x, y = y, x
        noisy(x, y, s, LOOK[x], LOOK[y], None)
    for _ in range(1400):  # SAME: accepted spelling variants under the same noise
        g = pick(GV); s = pick(SUR); a, b = rng.sample(g[0], 2); noisy(a, b, s, g[1], g[1], "SPELLING_VARIANT")
    for _ in range(900):  # SAME: identical lookalike-pool names under noise (so the pool itself is not a DIFFERENT cue)
        x = pick([n for p in PAIRS_OK for n in p]); s = pick(SUR); noisy(x, x, s, LOOK[x], LOOK[x], "EXACT")
    for _ in range(500):  # NEEDS_PROOF: surname lookalikes under noise
        x = pick(SP); g = pick(GX)[0][0]; A, B = f"{g} {x[0]}", f"{g} {x[2]}"
        m = pick(["plain", "caps", "title", "ocr"])
        A = A.upper() if m == "caps" else f"{pick(TITLES)} {A.lower()}" if m == "title" else ocr(rng, A) if m == "ocr" else A
        add(A, B, "SURNAME_MISMATCH")
    leaks = {k: len(toks_of(new) & toks_of(v)) for k, v in tests.items()}
    assert all(v == 0 for v in leaks.values()), leaks
    base = load(ROOT / "data/v4/train_v4.jsonl"); train = base + new; rng.shuffle(train)
    w = lambda f, rows: (OUT / f).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    w("train_v5.jsonl", train); w("train_v5_upload.jsonl", [{"prompt": r["prompt"], "completion": r["completion"]} for r in train])
    audit = dict(train_rows=len(train), new_rows=len(new), new_by_decision=dict(Counter(r["decision"] for r in new)),
                 new_by_reason=dict(Counter(r["reason"] for r in new)), lookalike_pairs=[f"{a}/{b}" for a, b in PAIRS_OK],
                 leaks_new_rows_vs_tests=leaks, docformat_sha256=hashlib.sha256((OUT / "test_docformat.jsonl").read_bytes()).hexdigest())
    (OUT / "build_audit_v5.json").write_text(json.dumps(audit, indent=1, ensure_ascii=False)); print(json.dumps(audit, indent=1, ensure_ascii=False))
main()
