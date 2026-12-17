import json, time
from adaption_client import client, ROOT
state = json.loads((ROOT/"state.json").read_text()); did = state["train_dataset_id"]
def save(): (ROOT/"state.json").write_text(json.dumps(state, indent=2))
if "run_raw_id" not in state:
    run = client.autoscientist.create(dataset_id=did, model="Qwen/Qwen3.5-2B", max_iterations=1,
                                      augmentation_domain_rows=0, augmentation_general_rows=0)
    state["run_raw_id"] = run.id; save(); print("RUN", run)
if "adapt_pilot" not in state:
    r = client.datasets.adapt(did, column_mapping={"prompt":"prompt","completion":"completion"},
        job_specification={"max_rows":200},
        recipe_specification={"recipes":{"prompt_rephrase":False,"deduplication":False,"reasoning_traces":False}},
        brand_controls={"blueprint":"KYC safety: never answer SAME when unsure. Keep the completion exactly as the given JSON; do not change decision or reason."})
    state["adapt_pilot"] = r.model_dump(mode="json"); save(); print("ADAPT", r)
