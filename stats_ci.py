"""95% confidence intervals and paired significance tests from per-row predictions.
Wilson intervals for accuracy and false-accept rate, a paired bootstrap (2,000 resamples,
seed 0) for macro-F1 and its difference, and an exact two-sided McNemar test on correctness."""
import json, math, random, sys, pathlib
from evaluate import load, parse, metrics, D, fuzzy, lev
R = pathlib.Path(__file__).parent
def preds(path, gold):
    o = {r["id"]: parse(r["output"]) for r in load(path)}
    return [o.get(g["id"], (None, None)) for g in gold]
def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, round(100 * (c - h), 1)), round(100 * (c + h), 1))
def mcnemar(gold, a, b):
    ca = [p[0] == g["decision"] for g, p in zip(gold, a)]
    cb = [p[0] == g["decision"] for g, p in zip(gold, b)]
    b01 = sum(x and not y for x, y in zip(ca, cb)); b10 = sum(y and not x for x, y in zip(ca, cb))
    n = b01 + b10
    if n == 0: return b01, b10, 1.0
    k = min(b01, b10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return b01, b10, p
def boot(gold, a, b=None, B=2000):
    rnd = random.Random(0); n = len(gold); fa, fd = [], []
    for _ in range(B):
        idx = [rnd.randrange(n) for _ in range(n)]
        g = [gold[i] for i in idx]
        x = metrics(g, [a[i] for i in idx])["macro_f1"]; fa.append(x)
        if b is not None: fd.append(x - metrics(g, [b[i] for i in idx])["macro_f1"])
    q = lambda v: (round(sorted(v)[int(.025 * B)], 1), round(sorted(v)[int(.975 * B) - 1], 1))
    return q(fa), (q(fd) if b is not None else None)
def summarize(name, gold, p):
    m = metrics(gold, p); ns = [x for g, x in zip(gold, p) if g["decision"] != "SAME"]
    fa_k = sum(x[0] == "SAME" for x in ns)
    return dict(model=name, n=m["n"], macro_f1=m["macro_f1"], f1_ci=boot(gold, p)[0],
                accuracy=m["accuracy"], acc_ci=wilson(sum(x[0] == g["decision"] for g, x in zip(gold, p)), m["n"]),
                false_accept=m["false_accept_rate"], fa_k=fa_k, fa_n=len(ns), fa_ci=wilson(fa_k, len(ns)))
def compare(gold, a_name, a, b_name, b):
    b01, b10, p = mcnemar(gold, a, b); _, d = boot(gold, a, b)
    return dict(a=a_name, b=b_name, f1_diff=round(metrics(gold, a)["macro_f1"] - metrics(gold, b)["macro_f1"], 1),
                f1_diff_ci=d, a_right_b_wrong=b01, b_right_a_wrong=b10, mcnemar_p=float(f"{p:.3g}"))
train = load(D / "train.jsonl")
sets = {
  "test_v1": (D / "test.jsonl", {"v5": "release_v5/preds_v5_test_v1.jsonl", "v4": "release_v4/preds_v4_t1.jsonl", "v3": "preds/v3_test.jsonl",
              "untrained 4B few-shot": "preds/preds_base4b_fewshot.jsonl"}),
  "test_v2": (D / "test_v2.jsonl", {"v5": "release_v5/preds_v5_test_v2.jsonl", "v4": "release_v4/preds_v4_t2.jsonl", "v3": "preds/v3_testv2.jsonl",
              "untrained 4B few-shot": "preds/base4b_fs_testv2.jsonl"}),
  "cross_script": (D / "v3/test_xscript.jsonl", {"v5": "release_v5/preds_v5_cross_script.jsonl", "v4": "release_v4/preds_v4_xs_cpu.jsonl",
              "v3": "preds/xs_v3_4b.jsonl", "397B reasoning": "preds/frontier_397b_cross_script.jsonl", "untrained 4B few-shot": "preds/xs_base4b_fs.jsonl"}),
  "ood_india": (D / "v4/test_ood_india.jsonl", {"v5": "release_v5/preds_v5_ood_india.jsonl", "v4": "release_v4/preds_v4_ood.jsonl",
              "v3": "release_v4/preds_v3_ood.jsonl", "397B reasoning": "preds/frontier_397b_ood_india.jsonl"}),
  "docformat": (D / "v5/test_docformat.jsonl", {"v5": "release_v5/preds_v5_docformat.jsonl", "v4": "release_v5/preds_v4_docformat_cpu.jsonl",
              "397B reasoning": "preds/frontier_397b_docformat.jsonl"}),
}
out = {}
for s, (gp, models) in (sets.items() if __name__ == '__main__' else []):
    gold = load(gp); P = {}
    for k, f in models.items():
        if pathlib.Path(f).exists() and sum(1 for _ in open(f)) >= len(gold): P[k] = preds(f, gold)
    P["fuzzy (Levenshtein)"] = fuzzy(train, gold, lev, True)
    M = "v5" if "v5" in P else "v4"
    out[s] = dict(rows=[summarize(k, gold, v) for k, v in P.items()],
                  tests=[compare(gold, M, P[M], k, v) for k, v in P.items() if k != M])
    for r in out[s]["rows"]: print(s, r)
    for t in out[s]["tests"]: print(s, t)
if out: json.dump(out, open(R / "release_v5/stats_ci_v5.json", "w"), indent=1)
