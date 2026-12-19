"""Frontier baseline: Qwen3.5-397B (hosted on Adaption), with its default reasoning on (or off with --fast), the same policy and the
same one-example-per-reason few-shot prompt as the untrained 4B baseline. Resumable; writes preds/frontier_397b_<set>.jsonl."""
import json, sys, pathlib, concurrent.futures as cf, time
from adaption_client import client
from evaluate import load, D
R = pathlib.Path(__file__).parent; MODEL = "qwen3.5-397b"
FAST = "--fast" in sys.argv  # reasoning off
ARGS = [a for a in sys.argv[1:] if a != "--fast"]
SETS = {"test_v1": D / "test.jsonl", "test_v2": D / "test_v2.jsonl", "cross_script": D / "v3/test_xscript.jsonl",
        "ood_india": D / "v4/test_ood_india.jsonl", "docformat": D / "v5/test_docformat.jsonl",
        "realspell": D / "v5/test_realspell.jsonl", "akblind": D / "v6/test_akblind.jsonl"}
seen = {}
for r in load(D / "train.jsonl"): seen.setdefault(r["reason"], r)
shots = []
for r in seen.values():
    shots += [{"role": "user", "content": f"Name A: {r['name_a']}\nName B: {r['name_b']}"}, {"role": "assistant", "content": r["completion"]}]
def ask(r, cap=4000):
    policy = r["prompt"].split("\n\nName A:")[0]
    msgs = [{"role": "system", "content": policy}, *shots, {"role": "user", "content": f"Name A: {r['name_a']}\nName B: {r['name_b']}"}]
    for t in range(4):
        try:
            x = client.chat.completions.create(model=MODEL, messages=msgs, max_tokens=cap, **({"extra_body": {"reasoning_effort": "none"}} if FAST else {}))
            return dict(id=r["id"], output=x.choices[0].message.content or "", tokens=x.usage.total_tokens)
        except Exception as e:
            err = str(e)[:200]; time.sleep(5 * (t + 1))
    return dict(id=r["id"], output="", error=err)
for name in ([] if __name__ != '__main__' else (ARGS or SETS)):
    out = R / f"preds/frontier_397b{'_fast' if FAST else ''}_{name}.jsonl"
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    todo = [r for r in load(SETS[name]) if r["id"] not in done]
    with open(out, "a", encoding="utf-8") as f, cf.ThreadPoolExecutor(16 if not FAST else 8) as ex:
        for i, res in enumerate(ex.map(ask, todo)):
            f.write(json.dumps(res, ensure_ascii=False) + "\n"); f.flush()
            if i % 50 == 0: print(name, i, "/", len(todo), flush=True)
    print(name, "done", flush=True)
