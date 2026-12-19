"""Score a GGUF build through a local llama-server (llama.cpp, --jinja), same prompt as infer.py, thinking off, greedy.
python eval_gguf.py <tag> [sets...]  -> preds/gguf_<tag>_<set>.jsonl"""
import json, sys, urllib.request, concurrent.futures as cf, pathlib
from evaluate import load, D, parse, metrics
R = pathlib.Path(__file__).parent
SETS = {"test_v1": D / "test.jsonl", "test_v2": D / "test_v2.jsonl", "cross_script": D / "v3/test_xscript.jsonl",
        "ood_india": D / "v4/test_ood_india.jsonl", "docformat": D / "v5/test_docformat.jsonl",
        "realspell": D / "v5/test_realspell.jsonl", "akblind": D / "v6/test_akblind.jsonl",
        "sym_reversed": D / "v6/test_sym_reversed.jsonl", "reflexive": D / "v6/test_reflexive.jsonl"}
URL = "http://localhost:8088/v1/chat/completions"
def ask(r):
    req = {"messages": [{"role": "user", "content": r["prompt"]}], "temperature": 0, "max_tokens": 64,
           "chat_template_kwargs": {"enable_thinking": False}}
    x = json.load(urllib.request.urlopen(urllib.request.Request(URL, data=json.dumps(req).encode(), headers={"Content-Type": "application/json"}), timeout=600))
    return {"id": r["id"], "output": x["choices"][0]["message"]["content"]}
tag = sys.argv[1]; res = {}
for name in sys.argv[2:] or SETS:
    gold = load(SETS[name])
    with cf.ThreadPoolExecutor(4) as ex: out = list(ex.map(ask, gold))
    (R / f"preds/gguf_{tag}_{name}.jsonl").write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8")
    o = {x["id"]: parse(x["output"]) for x in out}; res[name] = metrics(gold, [o[g["id"]] for g in gold]); print(name, res[name], flush=True)
json.dump(res, open(R / f"preds/gguf_{tag}_metrics.json", "w"), indent=1)
