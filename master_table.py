"""Build the master ablation table from saved predictions. Writes release_v3/results.md and results.json.
Classical baseline = Levenshtein + token sort, thresholds tuned on the v1 train set (as in evaluate.py)."""
import json, pathlib
from evaluate import D, load, parse, metrics, fuzzy, lev

ROOT = pathlib.Path(__file__).parent
P = ROOT / "preds"
TESTS = {"test_v1 (440)": "test.jsonl", "test_v2 (440)": "test_v2.jsonl", "cross-script (330)": "v3/test_xscript.jsonl"}
METHODS = [  # name, {test file: preds file}
    ("Untrained Qwen3.5-4B, few-shot", {"test.jsonl": "preds_base4b_fewshot.jsonl", "test_v2.jsonl": "base4b_fs_testv2.jsonl", "v3/test_xscript.jsonl": "xs_base4b_fs.jsonl"}),
    ("Tuned Qwen3.5-2B v1", {"test.jsonl": "preds_trained.jsonl", "test_v2.jsonl": "preds_trained_testv2.jsonl", "v3/test_xscript.jsonl": "xs_v1_2b.jsonl"}),
    ("Tuned Qwen3.5-4B v2", {"test.jsonl": "preds_v2_4b.jsonl", "test_v2.jsonl": "preds_v2_4b_testv2.jsonl", "v3/test_xscript.jsonl": "xs_v2_4b.jsonl"}),
    ("Tuned Qwen3.5-4B v3", {"test.jsonl": "v3_test.jsonl", "test_v2.jsonl": "v3_testv2.jsonl", "v3/test_xscript.jsonl": "xs_v3_4b.jsonl"}),
]
train = load(D / "train.jsonl")
res = {}
for tname, tf in TESTS.items():
    gold = load(D / tf)
    def score(pred):
        hard = [(g, p) for g, p in zip(gold, pred) if g["hard"]]
        a, h = metrics(gold, pred), metrics([g for g, _ in hard], [p for _, p in hard])
        return dict(macro_f1=a["macro_f1"], hard_f1=h["macro_f1"], false_accept=a["false_accept_rate"], valid_json=a["valid_json"], reason_acc=a["reason_accuracy"])
    res.setdefault("Classical fuzzy (Levenshtein + token sort)", {})[tname] = {**score(fuzzy(train, gold, lev, True)), "valid_json": None, "reason_acc": None}
    for name, files in METHODS:
        f = P / files[tf]
        if not f.exists(): continue
        out = {r["id"]: r["output"] for r in load(f)}
        if len(out) < len(gold): continue
        res.setdefault(name, {})[tname] = score([parse(out.get(g["id"], "")) for g in gold])

fmt = lambda x: "n/a" if x is None else f"{x:.1f}"
lines = ["| Method | " + " | ".join(f"{t} F1 / hard F1 / false-accept / valid JSON" for t in TESTS) + " |",
         "|---|" + "---|" * len(TESTS)]
for name, by in res.items():
    cells = [" / ".join(fmt(by[t][k]) for k in ("macro_f1", "hard_f1", "false_accept", "valid_json")) if t in by else "not run" for t in TESTS]
    lines.append(f"| {name} | " + " | ".join(cells) + " |")
out = ROOT / "release_v3"; out.mkdir(exist_ok=True)
(out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
(out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print("\n".join(lines))
