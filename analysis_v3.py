"""Error analysis, confusion matrices, showcase table and dataset audit for v3, from saved predictions
(CPU bf16 runs) and the data files. Writes release_v3/analysis.json, release_v3/analysis.md, data/v3/showcase_12.jsonl."""
import json, pathlib, re, unicodedata, collections
from evaluate import D, load, parse, metrics, fuzzy, lev, LABELS, norm

ROOT = pathlib.Path(__file__).parent; P = ROOT / "preds"
TESTS = {"test_v1": "test.jsonl", "test_v2": "test_v2.jsonl", "cross_script": "v3/test_xscript.jsonl"}
V3 = {"test_v1": "v3_test.jsonl", "test_v2": "v3_testv2.jsonl", "cross_script": "xs_v3_4b.jsonl"}
B4 = {"test_v1": "preds_base4b_fewshot.jsonl", "test_v2": "base4b_fs_testv2.jsonl", "cross_script": "xs_base4b_fs.jsonl"}
DEV = re.compile("[\u0900-\u097F]")
train_v1 = load(D / "train.jsonl")
out = {"confusion": {}, "per_class": {}, "errors": {}}
rows_all = {}
for t, f in TESTS.items():
    gold = load(D / f)
    v3 = {r["id"]: r["output"] for r in load(P / V3[t])}; b4 = {r["id"]: r["output"] for r in load(P / B4[t])}
    fz = fuzzy(train_v1, gold, lev, True)
    pv = [parse(v3[g["id"]]) for g in gold]
    cm = {a: {b: sum(g["decision"] == a and p[0] == b for g, p in zip(gold, pv)) for b in LABELS + [None]} for a in LABELS}
    out["confusion"][t] = {a: {str(b): n for b, n in r.items()} for a, r in cm.items()}
    pc = {}
    for lab in LABELS:
        tp = cm[lab][lab]; fp = sum(cm[a][lab] for a in LABELS if a != lab); fn = sum(v for b, v in cm[lab].items() if b != lab)
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
        pc[lab] = dict(precision=round(100 * pr, 1), recall=round(100 * rc, 1), f1=round(100 * 2 * pr * rc / (pr + rc), 1) if pr + rc else 0.0, support=tp + fn)
    out["per_class"][t] = pc
    errs = [dict(id=g["id"], name_a=g["name_a"], name_b=g["name_b"], gold=f'{g["decision"]}/{g["reason"]}', v3=f"{p[0]}/{p[1]}")
            for g, p in zip(gold, pv) if p[0] != g["decision"]]
    out["errors"][t] = errs
    for g, p, z in zip(gold, pv, fz):
        rows_all[(t, g["id"])] = dict(set=t, id=g["id"], name_a=g["name_a"], name_b=g["name_b"], gold=g["decision"], gold_reason=g["reason"],
                                      fuzzy=z[0], untrained_4b=b4[g["id"]].strip(), v3=v3[g["id"]].strip(), v3_ok=p[0] == g["decision"])
# dataset audit
tr = load(D / "v3/train_v3.jsonl")
def stats(rows):
    return dict(n=len(rows), decision=dict(collections.Counter(r["decision"] for r in rows)), reason=dict(collections.Counter(r["reason"] for r in rows)),
                cross_script=sum(bool(DEV.search(r["name_a"])) != bool(DEV.search(r["name_b"])) for r in rows),
                both_devanagari=sum(bool(DEV.search(r["name_a"])) and bool(DEV.search(r["name_b"])) for r in rows),
                hard=sum(bool(r.get("hard")) for r in rows))
audit = {"train_v3": stats(tr)}
trn = {norm(x) for r in tr for x in (r["name_a"], r["name_b"])}
trp = {(norm(r["name_a"]), norm(r["name_b"])) for r in tr}
STOP = {"shri", "smt", "kumari", "mr", "mrs", "ms", "dr", "श्री", "श्रीमती", "कुमारी", "डॉ"}
def toks(s): return {w for w in norm(s).split() if len(w) > 1 and w not in STOP}
for t, f in TESTS.items():
    g = load(D / f); s = stats(g)
    s["exact_pair_overlap_with_train"] = sum((norm(r["name_a"]), norm(r["name_b"])) in trp for r in g)
    s["normalized_full_name_overlap_with_train"] = sum(norm(x) in trn for r in g for x in (r["name_a"], r["name_b"]))
    audit[t] = s
audit["cleaning_cross_script_lexicon"] = json.load(open(D / "v3/cleaning_audit.json"))
audit["cleaning_adaptive_data_invent_rejected_source"] = json.load(open(D / "v3/cleaning_audit_adaptive_data_invent.json"))
out["dataset_audit"] = audit
(ROOT / "release_v3/analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
pickle_rows = list(rows_all.values())
(ROOT / "release_v3/_all_rows.json").write_text(json.dumps(pickle_rows, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("confusion", "per_class")}, indent=0)[:3000])
print(json.dumps(audit, ensure_ascii=False, indent=0)[:3500])
for t in TESTS: print(t, len(out["errors"][t]), "errors"); [print("  ", e) for e in out["errors"][t]]
