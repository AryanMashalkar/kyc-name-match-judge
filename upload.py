import json
from adaption_client import client, ROOT
rows = [json.loads(l) for l in open(ROOT/"data/train.jsonl", encoding="utf-8")]
up = ROOT/"data/train_upload.jsonl"
up.write_text("".join(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}, ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")
r = client.datasets.upload_file(up, name="kyc-name-match-train", processing_mode="raw", column_mapping={"prompt":"prompt","completion":"completion"})
print(r)
did = getattr(r, "dataset_id", None) or getattr(r, "id", None)
(ROOT/"state.json").write_text(json.dumps({"train_dataset_id": did}))
import time
for _ in range(30):
    s = client.datasets.get_status(did); print(s)
    if "pending" not in str(s) and "processing" not in str(s): break
    time.sleep(10)
for name, call in [("credits", lambda: client.datasets.get_preprocessing_credits(did)),
                   ("adapt_est", lambda: client.datasets.run(did, column_mapping={"prompt":"prompt","completion":"completion"}, job_specification={"max_rows":100}, estimate=True)),
                   ("translate_est", lambda: client.datasets.translate(did, languages=["hi","mr"], sample_rate=0.05, estimate=True)),
                   ("recommend", lambda: client.autoscientist.recommend_hyperparams(dataset_id=did, model="Qwen/Qwen3.5-2B"))]:
    try: print(name, call())
    except Exception as e: print(name, type(e).__name__, str(e)[:500])
