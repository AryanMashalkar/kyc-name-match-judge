"""v6 vs v5 vs Qwen3.5-397B vs fuzzy on all 7 test sets: macro-F1 (bootstrap CI), accuracy, false-accept (Wilson CI), McNemar.
v6 = GGUF Q8_0 through llama.cpp (release_v6/preds_v6_*); v5 = fp32 CPU (release_v5/preds_v5_*). Writes release_v6/stats_v6.json."""
import json, os
from stats_ci import preds, summarize, compare, load, D, fuzzy, lev
train = load(D / "train.jsonl")
SETS = {"test_v1": ("test.jsonl", "test_v1", None), "test_v2": ("test_v2.jsonl", "test_v2", None),
        "cross_script": ("v3/test_xscript.jsonl", "cross_script", "cross_script"), "ood_india": ("v4/test_ood_india.jsonl", "ood_india", "ood_india"),
        "docformat": ("v5/test_docformat.jsonl", "docformat", "docformat"), "realspell230": ("v5/test_realspell.jsonl", "realspell", None),
        "akblind200": ("v6/test_akblind.jsonl", "akblind", "akblind")}
res = {}
for name, (t, k, q) in SETS.items():
    gold = load(D / t); P = {}
    for m, f in [("v6", f"release_v6/preds_v6_{k}.jsonl"), ("v5", f"release_v5/preds_v5_{k}.jsonl"), ("397B", f"preds/frontier_397b_{q}.jsonl" if q else "")]:
        if f and os.path.exists(f): P[m] = preds(f, gold)
    P["fuzzy"] = fuzzy(train, gold, lev, True)
    res[name] = dict(summary={m: summarize(m, gold, p) for m, p in P.items()},
                     compare=[compare(gold, a, P[a], b, P[b]) for a, b in [("v6", "v5"), ("v6", "397B")] if a in P and b in P])
    s = res[name]["summary"]
    print(f"{name:13} " + " | ".join(f"{m} {v['macro_f1']}/{v['false_accept']} acc {v['accuracy']}" for m, v in s.items()) + " || " +
          "; ".join(f"{c['a']}-{c['b']} {c['f1_diff']} p={c['mcnemar_p']}" for c in res[name]["compare"]))
json.dump(res, open("release_v6/stats_v6.json", "w"), indent=1)
