"""Aksharantar sets: v5 / v6 / Qwen3.5-397B / fuzzy, with and without the xscript guard. 95% CIs (Wilson, bootstrap) and McNemar.
Writes release_v6/stats_aksharantar.json and prints one compact table."""
import json, os, sys
from stats_ci import preds, summarize, compare, load, D, fuzzy, lev
from strict_mode import xscript_guard
train = load(D / "train.jsonl"); res = {}
SETS = {"akblind200": ("v6/test_akblind.jsonl", "akblind"), "realspell230": ("v5/test_realspell.jsonl", "realspell")}
for name, (t, k) in SETS.items():
    gold = load(D / t); P = {}
    for m, f in [("v6", f"release_v6/preds_v6_{k}.jsonl"), ("v5", f"release_v5/preds_v5_{k}.jsonl"), ("397B", f"preds/frontier_397b_{k}.jsonl")]:
        if os.path.exists(f): P[m] = preds(f, gold)
    for m in list(P): P[m + "+guard"] = [xscript_guard(g, x) for g, x in zip(gold, P[m])]
    P["fuzzy"] = fuzzy(train, gold, lev, True)
    S = [summarize(m, gold, p) for m, p in P.items()]
    C = [compare(gold, a, P[a], b, P[b]) for a, b in [("v6", "v5"), ("v6", "397B"), ("v5", "397B"), ("v5+guard", "v5")] if a in P and b in P]
    res[name] = dict(summary=S, compare=C)
    print(f"== {name}")
    for s in S: print(f"{s['model']:12} acc {s['accuracy']:5} {s['acc_ci']} | FA {s['fa_k']}/{s['fa_n']} = {s['false_accept']} {s['fa_ci']} | F1 {s['macro_f1']}")
    for c in C: print(f"  {c['a']} vs {c['b']}: F1 diff {c['f1_diff']} {c['f1_diff_ci']}, McNemar p={c['mcnemar_p']} ({c['a_right_b_wrong']}/{c['b_right_a_wrong']})")
os.makedirs("release_v6", exist_ok=True); json.dump(res, open("release_v6/stats_aksharantar.json", "w"), indent=1)
