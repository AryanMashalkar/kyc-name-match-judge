"""Optional high-security mode for deployment: any Latin-script pair the model calls SAME / SPELLING_VARIANT
goes to human review (NEEDS_PROOF) instead of being accepted. Scores saved v4 predictions both ways.
python strict_mode.py"""
import re
from evaluate import load, D, parse, metrics, norm

def strict(g, p):
    if p[0] != "SAME" or p[1] != "SPELLING_VARIANT": return p
    if re.search(r"[^\x00-\x7f]", norm(g["name_a"]) + norm(g["name_b"])): return p
    return ("NEEDS_PROOF", "SPELLING_VARIANT")

for name, test, pf in [("test_v1", "test.jsonl", "release_v4/preds_v4_t1.jsonl"), ("test_v2", "test_v2.jsonl", "release_v4/preds_v4_t2.jsonl"),
                       ("ood_india", "v4/test_ood_india.jsonl", "release_v4/preds_v4_ood.jsonl")]:
    gold = load(D / test); out = {r["id"]: r["output"] for r in load(pf)}
    p = [parse(out[g["id"]]) for g in gold]; s = [strict(g, x) for g, x in zip(gold, p)]
    a, b = metrics(gold, p), metrics(gold, s)
    print(f"{name:10} default F1 {a['macro_f1']} FA {a['false_accept_rate']} | strict F1 {b['macro_f1']} FA {b['false_accept_rate']}")
