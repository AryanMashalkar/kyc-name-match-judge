"""Synthetic Indian KYC name pairs. Labels are decided by construction, so they are exact.
Test names never appear in train. Writes data/{train,test}.jsonl and data/gold_50.csv."""
import csv, json, pathlib, random

# Each given name: "Spelling|variant|...=Devanagari". Lookalikes are different people.
GIVEN = """
Lakshmi|Laxmi=लक्ष्मी ; Srinivas|Shrinivas|Sreenivas=श्रीनिवास ; Mohammed|Mohammad|Mohamed=मोहम्मद ;
Priya|Priyaa=प्रिया ; Aryan|Aaryan=आर्यन ; Deepak|Dipak=दीपक ; Pooja|Puja=पूजा ; Vijay|Vijai=विजय ;
Sunita|Suneeta=सुनीता ; Ganesh|Ganesha=गणेश ; Meenakshi|Minakshi=मीनाक्षी ; Harpreet|Harprit=हरप्रीत ;
Gurpreet|Gurprit=गुरप्रीत ; Subramaniam|Subramanyam=सुब्रमण्यम ; Venkatesh|Venkatesha=वेंकटेश ;
Abdul|Abdool=अब्दुल ; Fatima|Fathima=फ़ातिमा ; Sandeep|Sandip=संदीप ; Kavita|Kavitha=कविता ;
Anita|Anitha=अनीता ; Sangeeta|Sangita=संगीता ; Ashok|Asok=अशोक ; Krishna|Krishnaa=कृष्णा ;
Shobha|Sobha=शोभा ; Jyoti|Jyothi=ज्योति ; Swati|Swathi=स्वाति ; Rekha=रेखा ; Manoj=मनोज ;
Tushar=तुषार ; Nilesh|Neelesh=नीलेश ; Farhan=फ़रहान ; Imran|Emran=इमरान ; Sourav|Saurav|Sourabh=सौरव ;
Debashish|Debasish=देबाशीष ; Ananya=अनन्या ; Bhavesh=भावेश ; Chetan|Chethan=चेतन ; Divya|Dhivya=दिव्या ;
Karthik|Kartik=कार्तिक ; Murali|Muraly=मुरली ; Prakash|Prakas=प्रकाश ; Rajesh=राजेश ; Ramesh=रमेश ;
Rakesh=राकेश ; Mahesh=महेश ; Mukesh=मुकेश ; Suresh=सुरेश ; Naresh=नरेश ; Dinesh=दिनेश ;
Ritesh=रितेश ; Hitesh=हितेश ; Amit=अमित ; Sumit=सुमित ; Rohit=रोहित ; Mohit=मोहित ;
Seema=सीमा ; Reema=रीमा ; Neha=नेहा ; Sneha=स्नेहा ; Ravi=रवि ; Kiran|Kiren=किरण ;
Arun=अरुण ; Varun=वरुण ; Tarun=तरुण ; Anil=अनिल ; Sunil=सुनील ; Nikhil|Nikhill=निखिल
"""
LOOKALIKE = [("Ramesh","Rakesh"),("Mahesh","Mukesh"),("Suresh","Naresh"),("Dinesh","Ritesh"),("Ritesh","Hitesh"),
    ("Amit","Sumit"),("Rohit","Mohit"),("Seema","Reema"),("Neha","Sneha"),("Arun","Varun"),("Varun","Tarun"),("Anil","Sunil")]
SURNAME = """
Sharma=शर्मा ; Verma|Varma=वर्मा ; Iyer|Aiyar=अय्यर ; Nair=नायर ; Reddy|Reddi=रेड्डी ; Patil=पाटिल ; Deshmukh=देशमुख ;
Kulkarni=कुलकर्णी ; Joshi=जोशी ; Gupta=गुप्ता ; Agarwal|Agrawal|Aggarwal=अग्रवाल ; Banerjee|Banerji=बनर्जी ;
Chatterjee|Chatterji=चटर्जी ; Mukherjee|Mukherji=मुखर्जी ; Das=दास ; Ghosh=घोष ; Singh=सिंह ; Kaur=कौर ;
Khan=ख़ान ; Shaikh|Sheikh=शेख ; Ansari=अंसारी ; Pillai|Pillay=पिल्लई ; Menon=मेनन ; Rao=राव ; Naidu=नायडू ;
Gowda|Gouda=गौड़ा ; Shetty|Setty=शेट्टी ; Patel=पटेल ; Shah=शाह ; Mehta=मेहता ; Yadav=यादव ; Mishra|Misra=मिश्रा ;
Tiwari|Tewari=तिवारी ; Pandey|Pande=पांडे ; Chaudhary|Choudhary|Chowdhury=चौधरी ; Thakur=ठाकुर ; Kamble=कांबले ;
Jadhav=जाधव ; Pawar=पवार ; More=मोरे
"""
MIDDLE = "Kumar=कुमार ; Prasad=प्रसाद ; Narayan=नारायण ; Shankar=शंकर ; Mohan=मोहन ; Gopal=गोपाल ; Baburao=बाबूराव ; Devi=देवी ; Raj=राज ; Lal=लाल ; Chandra=चंद्र ; Nath=नाथ"

def parse(block):
    out = []
    for item in block.split(";"):
        latin, deva = item.strip().split("=")
        out.append((latin.split("|"), deva))
    return out

POLICY = """You verify names for Indian KYC. Compare the two names and reply with JSON only: {"decision": D, "reason": R}.
SAME: EXACT (identical ignoring case/punctuation), HONORIFIC (only a title differs), REORDERED (same parts, new order), SPELLING_VARIANT (accepted alternate spelling), SCRIPT_VARIANT (same name in another script).
NEEDS_PROOF: INITIALS (a part is only an initial that matches), MISSING_PART (a part is absent), SURNAME_MISMATCH (given name matches, surname differs).
DIFFERENT: GIVEN_NAME_MISMATCH, MIDDLE_NAME_MISMATCH, INITIAL_CONFLICT (an initial does not match the full part)."""

SAME = ["EXACT", "HONORIFIC", "REORDERED", "SPELLING_VARIANT", "SCRIPT_VARIANT"]
PROOF = ["INITIALS", "MISSING_PART", "SURNAME_MISMATCH"]
DIFF = ["GIVEN_NAME_MISMATCH", "MIDDLE_NAME_MISMATCH", "INITIAL_CONFLICT"]
DECISION = {**{r: "SAME" for r in SAME}, **{r: "NEEDS_PROOF" for r in PROOF}, **{r: "DIFFERENT" for r in DIFF}}

def split_pools():
    given, sur, mid = parse(GIVEN), parse(SURNAME), parse(MIDDLE)
    look = {n for p in LOOKALIKE for n in p}
    by = {g[0][0]: g for g in given}
    test_look = {"Arun", "Varun", "Tarun", "Seema", "Reema", "Amit", "Sumit"}
    rest = [g for g in given if g[0][0] not in look]
    pools = {}
    for name, is_test in (("train", False), ("test", True)):
        pools[name] = dict(
            given=[g for i, g in enumerate(rest) if (i % 4 == 0) == is_test] + [by[n] for n in sorted(look) if (n in test_look) == is_test],
            sur=[s for i, s in enumerate(sur) if (i % 4 == 0) == is_test],
            mid=[m for i, m in enumerate(mid) if (i % 3 == 0) == is_test],
            look=[(by[a], by[b]) for a, b in LOOKALIKE if (a in test_look) == is_test and (b in test_look) == is_test])
    return pools

def make(rng, p, reason):
    """Return (name_a, name_b, hard)."""
    g, m, s = rng.choice(p["given"]), rng.choice(p["mid"]), rng.choice(p["sur"])
    native = reason == "SCRIPT_VARIANT" or rng.random() < 0.15
    mid = [m] if reason in ("MIDDLE_NAME_MISMATCH", "REORDERED") or rng.random() < 0.4 else []
    if reason == "INITIAL_CONFLICT" or (reason == "INITIALS" and rng.random() < 0.5): mid = [m]
    a, b, hard = [g, *mid, s], None, False
    b = list(a)
    if reason == "SPELLING_VARIANT":
        while not any(len(x[0]) > 1 for x in a):
            g, s = rng.choice(p["given"]), rng.choice(p["sur"]); a = [g, *mid, s]; b = list(a)
        native = False
    elif reason == "SURNAME_MISMATCH":
        b[-1] = rng.choice([x for x in p["sur"] if x != s])
    elif reason == "GIVEN_NAME_MISMATCH":
        pairs = p["look"]
        if pairs and rng.random() < 0.7:
            x, y = rng.choice(pairs); a[0], b[0] = (x, y) if rng.random() < .5 else (y, x); hard = True
        else:
            b[0] = rng.choice([x for x in p["given"] if x != g])
    elif reason == "MIDDLE_NAME_MISMATCH":
        b[1] = rng.choice([x for x in p["mid"] if x != m])

    la = [x[0][0] for x in a]
    lb = [x[0][0] for x in b]
    if reason == "SPELLING_VARIANT":
        for i, x in enumerate(a):
            if len(x[0]) > 1: lb[i] = rng.choice(x[0][1:])
    elif reason == "REORDERED":
        lb = lb[-1:] + lb[:-1]
    elif reason == "MISSING_PART":
        if len(lb) == 3 and rng.random() < .5: del lb[1]
        else: lb = lb[:-1]
    elif reason == "INITIALS":
        i = rng.choice(range(len(lb) - 1)); lb[i] = lb[i][0]; hard = True
    elif reason == "INITIAL_CONFLICT":
        i = rng.choice([0, 1]); lb[i] = rng.choice([c for c in "ABGKMNPRSTV" if c != a[i][0][0][0]]); hard = True

    name_a, name_b = " ".join(la), " ".join(lb)
    if native:  # one side in Devanagari, same rule applied to it
        hard = True
        deva = {x[0][0]: x[1] for x in b}
        if all(t in deva for t in lb): name_b = " ".join(deva[t] for t in lb)
        else: name_a = " ".join(x[1] for x in a)
    if reason == "HONORIFIC":
        name_b = rng.choice(["Shri", "Smt", "Mr", "Mrs", "Dr", "Kum", "श्री" if native else "Sri"]) + rng.choice([" ", ". "]) + name_b
    if rng.random() < 0.25: name_a = name_a.upper()
    if rng.random() < 0.10: name_b = name_b.lower()
    if reason == "EXACT" and name_a == name_b: name_a = name_a.upper()
    if rng.random() < .5: name_a, name_b = name_b, name_a
    return name_a, name_b, hard

def build(split, n, seed, seen):
    rng, p, rows = random.Random(seed), split_pools()[split], []
    reasons = SAME + PROOF + DIFF
    while len(rows) < n:
        r = reasons[len(rows) % len(reasons)]
        a, b, hard = make(rng, p, r)
        if (a, b) in seen: continue
        seen.add((a, b))
        rows.append(dict(id=f"{split}-{len(rows):04d}", name_a=a, name_b=b, hard=hard,
                         prompt=f"{POLICY}\n\nName A: {a}\nName B: {b}",
                         completion=json.dumps({"decision": DECISION[r], "reason": r}),
                         decision=DECISION[r], reason=r))
    rng.shuffle(rows)
    return rows

if __name__ == "__main__":
    pools = split_pools()
    for k in ("given", "sur", "mid"):
        assert not {x[1] for x in pools["train"][k]} & {x[1] for x in pools["test"][k]}, k
    assert pools["test"]["look"] and pools["train"]["look"]
    seen = set()
    data = {"train": build("train", 1650, 1, seen), "test": build("test", 440, 2, seen)}
    out = pathlib.Path(__file__).parent / "data"; out.mkdir(exist_ok=True)
    for k, rows in data.items():
        (out / f"{k}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    gold = random.Random(3).sample([r for r in data["test"] if r["hard"]], 50)
    with open(out / "gold_50.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["id", "name_a", "name_b", "decision", "reason", "your_verdict_ok_or_wrong"])
        w.writerows([[r["id"], r["name_a"], r["name_b"], r["decision"], r["reason"], ""] for r in gold])
    print({k: len(v) for k, v in data.items()}, "hard in test:", sum(r["hard"] for r in data["test"]))
