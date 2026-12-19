"""Upload train_v6 and launch ONE AutoScientist run on Qwen3.5-4B (max 3 iterations). Saves ids to release_v6/v6_run.json."""
import json, time, pathlib
from adaption_client import client as c
R = pathlib.Path(__file__).parent; O = R / "release_v6"; O.mkdir(exist_ok=True); F = O / "v6_run.json"
d = json.loads(F.read_text()) if F.exists() else {}
if "dataset_id" not in d:
    up = c.datasets.upload_file(str(R / "data/v6/train_v6_upload.jsonl"), name="kyc-name-match-v6", processing_mode="raw",
                                column_mapping={"prompt": "prompt", "completion": "completion"})
    d["dataset_id"] = up.dataset_id if hasattr(up, "dataset_id") else up.id; F.write_text(json.dumps(d, indent=1))
for _ in range(60):
    s = c.datasets.get_status(d["dataset_id"]); st = str(getattr(s, "status", s))
    if any(k in st.lower() for k in ("ready", "complete", "succeeded", "processed")): break
    time.sleep(10)
print("dataset", d["dataset_id"], st[:60])
if "run_id" not in d:
    r = c.autoscientist.create(dataset_id=d["dataset_id"], model="Qwen/Qwen3.5-4B", max_iterations=3,
                               augmentation_domain_rows=0, augmentation_general_rows=0)
    d.update(run_id=r.id, status_at_launch=str(r.status), estimated_credits=str(getattr(r, "estimated_credits", "")),
             launched_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    F.write_text(json.dumps(d, indent=1))
print(json.dumps(d))
