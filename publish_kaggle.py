"""Publish the model and dataset to Kaggle.

Credentials stay out of this repo. In your own terminal, either put kaggle.json (Kaggle > Settings > API >
Create New Token) in %USERPROFILE%\\.kaggle\\ , or set KAGGLE_USERNAME and KAGGLE_KEY in that terminal only.

    pip install kagglehub
    python publish_kaggle.py --user YOUR_KAGGLE_USERNAME --hf-user YOUR_HF_USERNAME              # dry run
    python publish_kaggle.py --user YOUR_KAGGLE_USERNAME --hf-user YOUR_HF_USERNAME --yes        # upload v3
    python publish_kaggle.py --user YOUR_KAGGLE_USERNAME --hf-user YOUR_HF_USERNAME --version v2 --yes   # fallback

New Kaggle models and datasets start private. Make them public on kaggle.com before you submit.
"""
import argparse, json, pathlib, shutil, tempfile
import kagglehub

ROOT = pathlib.Path(__file__).parent
VERSIONS = {
    "v3": dict(adapter=ROOT / "models/adapter_v3_4b", card=ROOT / "release_v3/README.md", dcard=ROOT / "release_v3/DATASET_CARD.md",
               data=[ROOT / "data/v3/train_v3.jsonl", ROOT / "data/test.jsonl", ROOT / "data/test_v2.jsonl",
                     ROOT / "data/v3/test_xscript.jsonl", ROOT / "data/v3/cleaning_audit.json",
                     ROOT / "data/v3/cleaning_audit_adaptive_data_invent.json"]),
    "v2": dict(adapter=ROOT / "models/adapter_v2_4b", card=ROOT / "release/README.md", dcard=ROOT / "release/DATASET_CARD.md",
               data=[ROOT / "data/train_v2.jsonl", ROOT / "data/test.jsonl", ROOT / "data/test_v2.jsonl", ROOT / "data/train.jsonl"]),
}
ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "chat_template.jinja", "trainer_state.json"]

ap = argparse.ArgumentParser()
ap.add_argument("--user", required=True)
ap.add_argument("--version", default="v3", choices=VERSIONS)
ap.add_argument("--model-slug", default="kyc-name-match-judge")
ap.add_argument("--dataset-slug", default="indian-kyc-name-pairs")
ap.add_argument("--hf-user", required=True, help="your Hugging Face username, used in the card links")
ap.add_argument("--yes", action="store_true")
a = ap.parse_args()
v = VERSIONS[a.version]

mdir, ddir = pathlib.Path(tempfile.mkdtemp()), pathlib.Path(tempfile.mkdtemp())
for f in ADAPTER_FILES:
    if (v["adapter"] / f).exists(): shutil.copy(v["adapter"] / f, mdir / f)
(mdir / "README.md").write_text(v["card"].read_text(encoding="utf-8").replace("HF_USER", a.hf_user), encoding="utf-8")
for f in v["data"]:
    if not f.exists(): raise SystemExit(f"missing: {f}")
    shutil.copy(f, ddir / f.name)
(ddir / "README.md").write_text(v["dcard"].read_text(encoding="utf-8").replace("HF_USER", a.hf_user), encoding="utf-8")

model_handle = f"{a.user}/{a.model_slug}/transformers/{a.version}"
data_handle = f"{a.user}/{a.dataset_slug}"
for name, d, h in (("model", mdir, model_handle), ("dataset", ddir, data_handle)):
    print(f"{name:8} -> {h}")
    for f in sorted(d.iterdir()): print(f"           {f.name} ({f.stat().st_size:,} bytes)")
if not a.yes:
    raise SystemExit("\nDry run. Add --yes to upload.")

kagglehub.model_upload(model_handle, str(mdir), license_name="Apache 2.0", version_notes=f"{a.version}: Qwen3.5-4B LoRA trained with AutoScientist by Adaption")
kagglehub.dataset_upload(data_handle, str(ddir), version_notes=f"{a.version} data")
print("Done. Open kaggle.com, check both pages, and set them to Public.")
