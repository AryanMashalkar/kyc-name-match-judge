"""Data v2. Keeps data/test.jsonl as it is (v1 test, 5 labels fixed) so scores stay comparable.
Train v2: v1 train pools plus new train-only names, about 5,000 rows, and these changes:
- a pair in two scripts is never labelled EXACT (v1 did this 38 times; it is SCRIPT_VARIANT),
- initials sometimes written with dots or joined ("K. Venkatesh", "S.R. Rao"), labels unchanged.
Also writes data/test_v2.jsonl: 440 new pairs from the test-only pools with the same surface noise.
Writes data/train_v2.jsonl and data/train_v2_upload.jsonl (prompt, completion)."""
import json, pathlib, random
import make_data as v1

NEW_GIVEN = """
Aditya=आदित्य ; Pankaj=पंकज ; Rahul=राहुल ; Sachin=सचिन ; Vikram=विक्रम ; Anjali=अंजलि ; Shweta|Swetha=श्वेता ;
Pallavi=पल्लवी ; Nandini=नंदिनी ; Preeti|Priti=प्रीति ; Sushma=सुषमा ; Usha=उषा ; Vandana=वंदना ; Zoya=ज़ोया ;
Salman=सलमान ; Mayank=मयंक ; Gaurav|Gourav=गौरव ; Vaishali=वैशाली ; Shalini|Shalinee=शालिनी ; Yusuf|Yousuf=यूसुफ़
"""
NEW_LOOK = """Yogesh=योगेश ; Lokesh=लोकेश ; Harish=हरीश ; Girish=गिरीश ; Mukul=मुकुल ; Bakul=बकुल ; Kamal=कमल ; Komal=कोमल"""
NEW_LOOK_PAIRS = [("Yogesh", "Lokesh"), ("Harish", "Girish"), ("Mukul", "Bakul"), ("Kamal", "Komal")]
NEW_SUR = """
Bhatt|Bhat=भट्ट ; Saxena|Saksena=सक्सेना ; Srivastava|Shrivastava=श्रीवास्तव ; Dubey|Dube=दुबे ; Trivedi=त्रिवेदी ;
Bose|Basu=बोस ; Sen=सेन ; Hegde=हेगड़े ; Kapoor|Kapur=कपूर ; Malhotra=मल्होत्रा ; Chauhan=चौहान ; Qureshi|Kureshi=क़ुरैशी
"""
NEW_MID = "Kishan=किशन ; Dev=देव ; Anand=आनंद ; Vasant=वसंत ; Rajendra=राजेंद्र ; Vinod=विनोद ; Hari=हरि ; Bhushan=भूषण ; Dutt=दत्त ; Pal=पाल"

def pools():
    p = v1.split_pools()
    tr = p["train"]
    look = {x[0][0]: x for x in v1.parse(NEW_LOOK)}
    tr["given"] = tr["given"] + v1.parse(NEW_GIVEN) + list(look.values())
    tr["look"] = tr["look"] + [(look[a], look[b]) for a, b in NEW_LOOK_PAIRS]
    tr["sur"] = tr["sur"] + v1.parse(NEW_SUR)
    tr["mid"] = tr["mid"] + v1.parse(NEW_MID)
    te = p["test"]
    for k in ("given", "sur", "mid"):  # no test name may reach train
        assert not {x[1] for x in tr[k]} & {x[1] for x in te[k]}, k
    return p

def noisy(name, rng):
    """Initials written as 'K.' and sometimes joined to the next part. Label-neutral."""
    parts = name.split(" ")
    if not any(len(x) == 1 for x in parts) or rng.random() < 0.4: return name
    out = ""
    for i, x in enumerate(parts):
        if len(x) == 1 and x.isalpha():
            out += x + "." + ("" if rng.random() < 0.3 else " ")
        else:
            out += x + " "
    return out.strip()

def make(rng, p, reason, noise):
    while True:
        a, b, hard = v1.make(rng, p, reason)
        if reason != "EXACT": break
        if not (any("\u0900" <= c <= "\u097f" for c in a + b) and any(c.isascii() and c.isalpha() for c in a + b)): break
    if noise: a, b = noisy(a, rng), noisy(b, rng)
    return a, b, hard

def build(split, n, seed, seen, p, noise, prefix):
    rng, rows = random.Random(seed), []
    reasons = v1.SAME + v1.PROOF + v1.DIFF
    while len(rows) < n:
        r = reasons[len(rows) % len(reasons)]
        a, b, hard = make(rng, p, r, noise)
        if (a, b) in seen: continue
        seen.add((a, b))
        rows.append(dict(id=f"{prefix}-{len(rows):04d}", name_a=a, name_b=b, hard=hard,
                         prompt=f"{v1.POLICY}\n\nName A: {a}\nName B: {b}",
                         completion=json.dumps({"decision": v1.DECISION[r], "reason": r}),
                         decision=v1.DECISION[r], reason=r))
    rng.shuffle(rows)
    return rows

if __name__ == "__main__":
    D = pathlib.Path(__file__).parent / "data"
    p = pools()
    old_test = [json.loads(l) for l in open(D / "test.jsonl", encoding="utf-8")]
    seen = {(r["name_a"], r["name_b"]) for r in old_test}
    train = build("train", 5000, 11, seen, {**p["train"]}, True, "train2")
    test2 = build("test", 440, 12, seen, p["test"], True, "test2")
    w = lambda f, rows: (D / f).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    w("train_v2.jsonl", train); w("test_v2.jsonl", test2)
    w("train_v2_upload.jsonl", [{"prompt": r["prompt"], "completion": r["completion"]} for r in train])
    print("train", len(train), "test_v2", len(test2), "hard test_v2", sum(r["hard"] for r in test2))
