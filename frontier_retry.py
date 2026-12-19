"""Re-ask the 397B for rows where its reasoning used up the 4,000-token cap without an answer, with a 16,000-token cap."""
import json, sys, concurrent.futures as cf
import frontier_baseline as fb  # noqa: imported for ask(); module runs nothing when given no sets
from evaluate import load, parse
for name in sys.argv[1:]:
    path = fb.R / f"preds/frontier_397b_{name}.jsonl"
    rows = load(path); gold = {g["id"]: g for g in load(fb.SETS[name])}
    bad = [r for r in rows if parse(r["output"])[0] is None]
    with cf.ThreadPoolExecutor(16) as ex:
        new = dict(zip([r["id"] for r in bad], ex.map(lambda r: {**fb.ask(gold[r["id"]], 16000), "retry_cap": 16000}, bad)))
    rows = [new.get(r["id"], r) for r in rows]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(name, "retried", len(bad), "still empty", sum(parse(r["output"])[0] is None for r in rows))
