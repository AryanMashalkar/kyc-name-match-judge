"""Upload v5 to NEW Kaggle pages (v3 and v4 pages are untouched) and make them public.
Needs KAGGLE_API_TOKEN in the environment. Usage: python publish_kaggle_v5.py"""
import json, pathlib, shutil, tempfile
import kagglehub
from kagglesdk import KaggleClient
from kagglesdk.models.types.model_api_service import ApiUpdateModelRequest
from kagglesdk.datasets.types.dataset_api_service import ApiUpdateDatasetMetadataRequest
from kagglesdk.datasets.types.dataset_types import DatasetSettings
from google.protobuf.field_mask_pb2 import FieldMask

ROOT = pathlib.Path(__file__).resolve().parent
USER, MODEL, DATA = "aryanmashalkar", "kyc-name-match-judge-v5", "indian-kyc-name-pairs-v5"

tmp = pathlib.Path(tempfile.mkdtemp())
mdir, ddir = tmp / "model", tmp / "data"
mdir.mkdir(); ddir.mkdir()
for f in (ROOT / "release_v5" / "adapter_4b").iterdir():
    if f.suffix in (".json", ".safetensors", ".jinja") and f.name != "trainer_state.json": shutil.copy(f, mdir)
shutil.copy(ROOT / "release_v5" / "MODEL_CARD_v5.md", mdir / "README.md")
for src in ["data/v5/train_v5.jsonl", "data/v5/test_docformat.jsonl", "data/v5/test_docformat_meta.json", "data/v5/test_realspell.jsonl", "data/v5/test_realspell_meta.json", "data/v5/build_audit_v5.json", "data/v4/test_ood_india.jsonl", "data/test.jsonl",
            "data/test_v2.jsonl", "data/v3/test_xscript.jsonl", "evaluate.py", "make_data.py", "make_data_v2.py", "make_data_v4.py", "make_data_v5.py", "make_test_docformat.py", "make_test_realspell.py",
            "release_v5/stats_ci_v5.json"]:
    shutil.copy(ROOT / src, ddir)
shutil.copy(ROOT / "release_v5" / "DATASET_CARD_v5.md", ddir / "README.md")

kagglehub.model_upload(f"{USER}/{MODEL}/transformers/v5", str(mdir), license_name="Apache 2.0",
                       version_notes="v5: Qwen3.5-4B LoRA trained with AutoScientist by Adaption on train_v5")
kagglehub.dataset_upload(f"{USER}/{DATA}", str(ddir), version_notes="v5 data")

card = (ROOT / "release_v5" / "KAGGLE_MODEL_CARD_v5.md")
desc = card.read_text(encoding="utf-8") if card.exists() else (ROOT / "release_v5" / "MODEL_CARD_v5.md").read_text(encoding="utf-8").split("---", 2)[-1]
with KaggleClient() as k:
    r = ApiUpdateModelRequest(); r.owner_slug = USER; r.model_slug = MODEL; r.is_private = False
    r.title = "KYC Name-Match Judge v5"; r.subtitle = "Qwen3.5-4B LoRA for cross-script Indian KYC name checks (6 scripts)"
    r.description = desc; r.update_mask = FieldMask(paths=["is_private", "title", "subtitle", "description"])
    k.models.model_api_client.update_model(r)
    d = ApiUpdateDatasetMetadataRequest(); d.owner_slug = USER; d.dataset_slug = DATA
    d.settings = DatasetSettings.from_dict({"title": "Indian KYC name pairs v5", "isPrivate": False,
                                            "description": (ROOT / "release_v5" / "DATASET_CARD_v5.md").read_text(encoding="utf-8").split("---", 2)[-1],
                                            "licenses": [{"name": "apache-2.0"}]})
    k.datasets.dataset_api_client.update_dataset_metadata(d)
print(f"https://www.kaggle.com/models/{USER}/{MODEL}\nhttps://www.kaggle.com/datasets/{USER}/{DATA}")
