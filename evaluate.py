"""Score predictions. `python evaluate.py` runs the classical baselines;
`python evaluate.py preds.jsonl` scores model output rows {"id":..., "output":...}."""
import json, pathlib, re, sys, unicodedata

LABELS = ["SAME", "DIFFERENT", "NEEDS_PROOF"]
D = pathlib.Path(__file__).parent / "data"
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]

def lev(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return 1 - row[-1] / max(len(a), len(b), 1)

def jaro_winkler(a, b):
    if a == b: return 1.0
    w = max(len(a), len(b)) // 2 - 1
    used, ma = [False] * len(b), []
    for i, x in enumerate(a):
        for j in range(max(0, i - w), min(len(b), i + w + 1)):
            if not used[j] and b[j] == x:
                used[j] = True; ma.append(x); break
    if not ma: return 0.0
    mb = [b[j] for j in range(len(b)) if used[j]]
    t = sum(x != y for x, y in zip(ma, mb)) / 2
    m = len(ma)
    j = (m / len(a) + m / len(b) + (m - t) / m) / 3
    p = 0
    while p < min(4, len(a), len(b)) and a[p] == b[p]: p += 1
    return j + p * 0.1 * (1 - j)

def norm(s):
    s = unicodedata.normalize("NFC", s).lower().replace(".", " ")
    return " ".join(s.split())

def parse(output):
    m = re.search(r"\{.*?\}", output, re.S)
    try:
        o = json.loads(m.group())
        return (o["decision"], o.get("reason")) if o["decision"] in LABELS else (None, None)
    except Exception:
        return None, None

def metrics(gold, pred):
    """pred: list of (decision or None, reason or None) aligned with gold."""
    n = len(gold)
    f1 = []
    for lab in LABELS:
        tp = sum(g["decision"] == lab == p[0] for g, p in zip(gold, pred))
        fp = sum(p[0] == lab != g["decision"] for g, p in zip(gold, pred))
        fn = sum(g["decision"] == lab != p[0] for g, p in zip(gold, pred))
        f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    not_same = [p for g, p in zip(gold, pred) if g["decision"] != "SAME"]
    pct = lambda x, d: round(100 * x / d, 1) if d else 0.0
    return dict(n=n, accuracy=pct(sum(g["decision"] == p[0] for g, p in zip(gold, pred)), n),
                macro_f1=round(100 * sum(f1) / 3, 1),
                false_accept_rate=pct(sum(p[0] == "SAME" for p in not_same), len(not_same)),
                reason_accuracy=pct(sum(g["reason"] == p[1] for g, p in zip(gold, pred)), n),
                valid_json=pct(sum(p[0] is not None for p in pred), n))

def report(name, gold, pred):
    print(f"{name:28} all  {metrics(gold, pred)}")
    hard = [(g, p) for g, p in zip(gold, pred) if g["hard"]]
    print(f"{name:28} hard {metrics([g for g, _ in hard], [p for _, p in hard])}")

def fuzzy(train, test, sim, sort_tokens):
    """Two thresholds tuned on train: >=hi SAME, <lo DIFFERENT, else NEEDS_PROOF."""
    def score(r):
        a, b = norm(r["name_a"]), norm(r["name_b"])
        if sort_tokens: a, b = " ".join(sorted(a.split())), " ".join(sorted(b.split()))
        return sim(a, b)
    s = [(score(r), r) for r in train]
    cuts = [i / 100 for i in range(20, 101, 2)]
    pick = lambda v, lo, hi: "SAME" if v >= hi else "DIFFERENT" if v < lo else "NEEDS_PROOF"
    lo, hi = max(((lo, hi) for lo in cuts for hi in cuts if lo <= hi),
                 key=lambda c: metrics(train, [(pick(v, *c), None) for v, _ in s])["macro_f1"])
    return [(pick(score(r), lo, hi), None) for r in test]

if __name__ == "__main__":
    assert round(jaro_winkler("martha", "marhta"), 3) == 0.961 and abs(lev("kitten", "sitting") - 4 / 7) < 1e-9
    assert parse('x {"decision": "SAME", "reason": "EXACT"}') == ("SAME", "EXACT") and parse("no") == (None, None)
    train, test = load(D / "train.jsonl"), load(D / "test.jsonl")
    if len(sys.argv) > 1:
        out = {r["id"]: r["output"] for r in load(sys.argv[1])}
        report(pathlib.Path(sys.argv[1]).stem, test, [parse(out.get(r["id"], "")) for r in test])
    else:
        for name, sim in (("levenshtein", lev), ("jaro_winkler", jaro_winkler)):
            for sort in (False, True):
                report(name + ("+token_sort" if sort else ""), test, fuzzy(train, test, sim, sort))
