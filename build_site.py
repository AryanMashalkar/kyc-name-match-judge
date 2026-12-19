"""Builds site/ : a static evidence page (index.html + data.json) with every test pair and every model's answer.
Only reads prediction files that exist; numbers are recomputed here from the per-row files."""
import json, pathlib, sys
from evaluate import load, parse, metrics, D, fuzzy, lev
from stats_ci import wilson, boot
R = pathlib.Path(__file__).parent; OUT = R / "site"; OUT.mkdir(exist_ok=True)
SETS = {"test_v1": ("Test v1", D / "test.jsonl"), "test_v2": ("Test v2 (harder)", D / "test_v2.jsonl"),
        "cross_script": ("Cross-script", D / "v3/test_xscript.jsonl"), "ood_india": ("OOD India", D / "v4/test_ood_india.jsonl"),
        "docformat": ("Document formats (frozen)", D / "v5/test_docformat.jsonl"),
        "realspell": ("Aksharantar-230 (diagnostic)", D / "v5/test_realspell.jsonl"), "akblind": ("Aksharantar-blind-200 (frozen)", D / "v6/test_akblind.jsonl")}
MODELS = {  # key: (label, {set: file})
 "v6": ("v6 4B LoRA (Q8_0)", {s: f"release_v6/preds_v6_{s}.jsonl" for s in SETS}),
 "v5": ("v5 4B LoRA", {s: f"release_v5/preds_v5_{s}.jsonl" for s in SETS}),
 "v4": ("v4 4B LoRA", {"test_v1": "release_v4/preds_v4_t1.jsonl", "test_v2": "release_v4/preds_v4_t2.jsonl",
        "cross_script": "release_v4/preds_v4_xs_cpu.jsonl", "ood_india": "release_v4/preds_v4_ood.jsonl", "docformat": "release_v5/preds_v4_docformat_cpu.jsonl"}),
 "q397": ("Qwen3.5-397B, reasoning", {s: f"preds/frontier_397b_{s}.jsonl" for s in SETS}),
 "base4": ("Untrained 4B, few-shot", {"test_v1": "preds/preds_base4b_fewshot.jsonl", "test_v2": "preds/base4b_fs_testv2.jsonl", "cross_script": "preds/xs_base4b_fs.jsonl"}),
}
train = load(D / "train.jsonl"); data = {"sets": {}, "models": {}, "summary": {}}
for s, (label, gp) in SETS.items():
    gold = load(gp); P = {}
    for k, (ml, files) in MODELS.items():
        f = R / files.get(s, "-")
        if f.exists():
            o = {r["id"]: parse(r["output"]) for r in load(f)}
            if all(g["id"] in o for g in gold): P[k] = [o[g["id"]] for g in gold]
    P["fuzzy"] = fuzzy(train, gold, lev, True)
    data["sets"][s] = {"label": label, "rows": [{"a": g["name_a"], "b": g["name_b"], "gold": g["decision"], "why": g["reason"],
        "tag": g.get("bucket", "hard" if g.get("hard") else ""), **{k: (v[i][0] or "INVALID") for k, v in P.items()}} for i, g in enumerate(gold)]}
    for k, p in P.items():
        m = metrics(gold, p); ns = [x for g, x in zip(gold, p) if g["decision"] != "SAME"]
        data["summary"].setdefault(k, {})[s] = dict(f1=m["macro_f1"], f1_ci=boot(gold, p, B=1000)[0], fa=m["false_accept_rate"],
            fa_ci=wilson(sum(x[0] == "SAME" for x in ns), len(ns)), n=m["n"], json=m["valid_json"])
data["models"] = {k: v[0] for k, v in MODELS.items()} | {"fuzzy": "Fuzzy matching (Levenshtein)"}
(OUT / "data.json").write_text(json.dumps(data, ensure_ascii=False))
print({k: {s: v["f1"] for s, v in d.items()} for k, d in data["summary"].items()})
