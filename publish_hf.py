"""Publish the model, dataset and demo Space to Hugging Face.

Log in first in your own terminal (the token is never typed here or stored in this repo):
    hf auth login            # paste a Write token when it asks

Then:
    python publish_hf.py --user YOUR_HF_USERNAME                 # dry run: shows what would be uploaded
    python publish_hf.py --user YOUR_HF_USERNAME --yes           # upload v3 (default)
    python publish_hf.py --user YOUR_HF_USERNAME --version v2 --yes   # fallback: upload v2 instead
"""
import argparse, pathlib, shutil, tempfile
from huggingface_hub import HfApi

ROOT = pathlib.Path(__file__).parent
VERSIONS = {
    "v3": dict(adapter=ROOT / "models/adapter_v3_4b", card=ROOT / "release_v3/README.md", dcard=ROOT / "release_v3/DATASET_CARD.md",
               data=[ROOT / "data/v3/train_v3.jsonl", ROOT / "data/test.jsonl", ROOT / "data/test_v2.jsonl",
                     ROOT / "data/v3/test_xscript.jsonl", ROOT / "data/v3/cleaning_audit.json",
                     ROOT / "data/v3/cleaning_audit_adaptive_data_invent.json"]),
    "v2": dict(adapter=ROOT / "models/adapter_v2_4b", card=ROOT / "release/README.md", dcard=ROOT / "release/DATASET_CARD.md",
               data=[ROOT / "data/train_v2.jsonl", ROOT / "data/test.jsonl", ROOT / "data/test_v2.jsonl", ROOT / "data/train.jsonl"]),
}
CODE = ["make_data.py", "make_data_v2.py", "make_data_v3.py", "evaluate.py", "infer_cpu.py"]
ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "chat_template.jinja", "trainer_state.json"]

ap = argparse.ArgumentParser()
ap.add_argument("--user", required=True)
ap.add_argument("--version", default="v3", choices=VERSIONS)
ap.add_argument("--model-name", default="kyc-name-match-judge-qwen3.5-4b")
ap.add_argument("--dataset-name", default="indian-kyc-name-pairs")
ap.add_argument("--space-name", default="kyc-name-match-judge")
ap.add_argument("--private", action="store_true", help="create the repos private (make them public before submitting)")
ap.add_argument("--yes", action="store_true", help="actually upload; without it this is a dry run")
a = ap.parse_args()
v = VERSIONS[a.version]
model_id, data_id, space_id = (f"{a.user}/{n}" for n in (a.model_name, a.dataset_name, a.space_name))

def stage(files, card, extra=()):
    d = pathlib.Path(tempfile.mkdtemp())
    for f in files:
        if not f.exists(): raise SystemExit(f"missing: {f}")
        shutil.copy(f, d / f.name)
    (d / "README.md").write_text(card.read_text(encoding="utf-8").replace("HF_USER", a.user), encoding="utf-8")
    for f in extra: shutil.copy(ROOT / f, d / pathlib.Path(f).name)
    return d

mdir = stage([v["adapter"] / f for f in ADAPTER_FILES if (v["adapter"] / f).exists()], v["card"])
ddir = stage(v["data"], v["dcard"], CODE)
sdir = stage([ROOT / "space/app.py", ROOT / "space/requirements.txt"], ROOT / "space/README.md")
(sdir / "app.py").write_text((sdir / "app.py").read_text().replace("YOUR_HF_USERNAME/kyc-name-match-judge-qwen3.5-4b", model_id))

for name, d, rid in (("model", mdir, model_id), ("dataset", ddir, data_id), ("space", sdir, space_id)):
    print(f"{name:8} -> https://huggingface.co/{'datasets/' if name == 'dataset' else 'spaces/' if name == 'space' else ''}{rid}")
    for f in sorted(d.iterdir()): print(f"           {f.name} ({f.stat().st_size:,} bytes)")
if not a.yes:
    raise SystemExit("\nDry run. Add --yes to upload.")

api = HfApi()
print("Logged in as", api.whoami()["name"])
api.create_repo(model_id, repo_type="model", private=a.private, exist_ok=True)
api.upload_folder(folder_path=str(mdir), repo_id=model_id, repo_type="model", commit_message=f"Upload {a.version} adapter and card")
api.create_repo(data_id, repo_type="dataset", private=a.private, exist_ok=True)
api.upload_folder(folder_path=str(ddir), repo_id=data_id, repo_type="dataset", commit_message=f"Upload {a.version} data and card")
api.create_repo(space_id, repo_type="space", space_sdk="gradio", private=a.private, exist_ok=True)
api.upload_folder(folder_path=str(sdir), repo_id=space_id, repo_type="space", commit_message="Demo")
print("Done.")
