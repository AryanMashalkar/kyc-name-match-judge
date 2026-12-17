import json
from adaption_client import client, ROOT
s = json.loads((ROOT/"state.json").read_text())
for k, v in s.items():
    if k.startswith("run_"):
        r = client.autoscientist.get(v); print(k, r.status, r.iterations_completed, r.best_win_rate, r.download_available, r.error)
if "adapt_pilot" in s:
    print("adapt", client.datasets.get_status(s["adapt_pilot"]["dataset_id"]))
