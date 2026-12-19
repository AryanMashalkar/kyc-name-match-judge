"""Publish kit for v6 (new -v6 repos only; v3, v4 and v5 repos and files are never touched).
Keys come only from environment variables: ADAPTION_API_KEY (or key.txt), HF_TOKEN, KAGGLE_API_TOKEN.
  python finish_v6_pub.py publish_hf | push_notebook | results"""
import io, json, pathlib, sys, tarfile, time
ROOT = pathlib.Path(__file__).resolve().parent
HF_USER, KAGGLE_USER = "AryanM121", "aryanmashalkar"
RUN = json.loads((ROOT / "release_v6/v6_run.json").read_text())
V4_4B = f"{HF_USER}/kyc-name-match-judge-qwen3.5-4b-v4"
V4_9B = f"{HF_USER}/kyc-name-match-judge-qwen3.5-9b-v4"
V5_4B = f"{HF_USER}/kyc-name-match-judge-qwen3.5-4b-v5"
V6_4B = f"{HF_USER}/kyc-name-match-judge-qwen3.5-4b-v6"
V6_DATASET = f"{HF_USER}/indian-kyc-name-pairs-v6"
V5_DATASET = f"{HF_USER}/indian-kyc-name-pairs-v5"
GGUF_REPO = f"{HF_USER}/kyc-name-match-judge-qwen3.5-4b-v6-GGUF"
KERNEL_SLUG = "kyc-name-match-judge-v6-verify"

def adaption():
    sys.path.insert(0, str(ROOT)); from adaption_client import client; return client

def cmd_publish_hf():
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(V6_DATASET, repo_type="dataset", exist_ok=True)
    files = {"data/v6/train_v6.jsonl": "train_v6.jsonl", "data/v6/test_akblind.jsonl": "test_akblind.jsonl",
             "data/v6/test_akblind_meta.json": "test_akblind_meta.json", "data/v6/build_audit_v6.json": "build_audit_v6.json",
             "data/v5/test_realspell.jsonl": "test_realspell.jsonl", "data/v5/test_docformat.jsonl": "test_docformat.jsonl",
             "data/v5/test_docformat_meta.json": "test_docformat_meta.json",
             "data/v4/test_ood_india.jsonl": "test_ood_india.jsonl", "data/test.jsonl": "test.jsonl", "data/test_v2.jsonl": "test_v2.jsonl",
             "data/v3/test_xscript.jsonl": "test_xscript.jsonl", "data/v6/name_vet_397b.json": "name_vet_397b.json",
             "evaluate.py": "evaluate.py", "make_data.py": "make_data.py", "make_data_v6.py": "make_data_v6.py",
             "make_test_akblind.py": "make_test_akblind.py", "name_variants_v6.py": "name_variants_v6.py",
             "release_v6/DATASET_CARD_v6.md": "README.md"}
    for s, d in files.items():
        if (ROOT / s).exists(): api.upload_file(path_or_fileobj=str(ROOT / s), path_in_repo=d, repo_id=V6_DATASET, repo_type="dataset")
    print("dataset https://huggingface.co/datasets/" + V6_DATASET)
    api.create_repo(V6_4B, exist_ok=True)
    api.upload_folder(folder_path=str(ROOT / "release_v6/adapter_4b"), repo_id=V6_4B, allow_patterns=["*.json", "*.safetensors", "*.jinja"])
    api.upload_file(path_or_fileobj=str(ROOT / "release_v6/MODEL_CARD_v6.md"), path_in_repo="README.md", repo_id=V6_4B)
    print("model https://huggingface.co/" + V6_4B)
    g = pathlib.Path("/root/gguf_v6")
    if g.exists() and any(g.glob("*.gguf")):
        api.create_repo(GGUF_REPO, exist_ok=True)
        api.upload_folder(folder_path=str(g), repo_id=GGUF_REPO, allow_patterns=["*.gguf", "README.md", "Modelfile"])
        print("gguf https://huggingface.co/" + GGUF_REPO)

NB = [
("markdown", """# KYC Name-Mismatch Judge v6: verify on a T4

Loads every adapter with `AutoModelForImageTextToText`, asserts every LoRA layer is attached and active, and scores
v5 (previous release) and v6 (fp16 and 4-bit NF4) on seven held-out sets, including two **frozen blind tests**: the
180-pair document-format test (hashed before v5 data existed) and Aksharantar-blind-200 (hashed before v6 data existed). Per-pair answers are printed so anyone
can recompute the confidence intervals."""),
("code", """MODELS = %s
DATASET = "%s"
!pip -q install -U "transformers>=5.0" "peft>=0.17" accelerate huggingface_hub bitsandbytes > /dev/null 2>&1 || true"""),
("code", """import json, time, sys, gc, torch
from huggingface_hub import hf_hub_download, HfApi
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
names = ["test.jsonl", "test_v2.jsonl", "test_xscript.jsonl", "test_ood_india.jsonl", "test_docformat.jsonl", "test_realspell.jsonl", "test_akblind.jsonl", "evaluate.py", "make_data.py"]
files = {n: hf_hub_download(DATASET, n, repo_type="dataset") for n in names}
sys.path.insert(0, files["evaluate.py"].rsplit("/", 1)[0])
from evaluate import parse, metrics
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
TESTS = {"test_v1": load(files["test.jsonl"]), "test_v2": load(files["test_v2.jsonl"]), "cross_script": load(files["test_xscript.jsonl"]),
         "ood_india": load(files["test_ood_india.jsonl"]), "docformat": load(files["test_docformat.jsonl"]),
         "realspell230": load(files["test_realspell.jsonl"]), "akblind200": load(files["test_akblind.jsonl"])}
api = HfApi(); RESULTS = {}
print({k: len(v) for k, v in TESTS.items()})"""),
("code", """def load_model(base, adapter, nf4=False):
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    kw = dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
              bnb_4bit_compute_dtype=torch.float16)) if nf4 else dict(dtype=torch.float16)
    m = AutoModelForImageTextToText.from_pretrained(base, device_map="cuda", **kw)
    m = PeftModel.from_pretrained(m, adapter).eval()
    n = sum(1 for k, _ in m.named_modules() if k.endswith("lora_A.default"))
    active = sum(1 for k, p in m.named_parameters() if "lora_B" in k and p.abs().sum() > 0)
    assert n > 0 and n == active, f"adapter not applied: {n} attached, {active} active"
    print(f"{adapter} on {base} ({'NF4' if nf4 else 'fp16'}): {n} LoRA layers attached and active")
    return m
@torch.inference_mode()
def run(m, tok, rows, batch):
    out = []
    for i in range(0, len(rows), batch):
        p = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows[i:i+batch]]
        x = tok(p, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        y = m.generate(**x, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        out += [tok.decode(o[x["input_ids"].shape[1]:], skip_special_tokens=True) for o in y]
    return out
for tag, (base, repo, nf4, batch) in MODELS.items():
    if not api.repo_exists(repo): print("skip", tag, repo); continue
    tok = AutoTokenizer.from_pretrained(base, padding_side="left"); m = load_model(base, repo, nf4); res = {}
    for name, gold in TESTS.items():
        t = time.time(); outs = run(m, tok, gold, batch); dt = time.time() - t; pred = [parse(o) for o in outs]; a = metrics(gold, pred)
        res[name] = dict(macro_f1=a["macro_f1"], false_accept=a["false_accept_rate"], valid_json=a["valid_json"], pairs_per_sec=round(len(gold)/dt, 2))
        print(f"[{tag}] {name:13}", res[name])
        print("PRED_JSON=" + json.dumps({"model": tag, "set": name, "pred": {g["id"]: list(p) for g, p in zip(gold, pred)}}))
    res["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2); RESULTS[tag] = res; del m
json.dump(RESULTS, open("/kaggle/working/v6_results.json", "w"), indent=1)
print("V6_RESULTS_JSON=" + json.dumps(RESULTS))"""),
]

def cmd_push_notebook():
    models = {"v6_4b_fp16": ("Qwen/Qwen3.5-4B", V6_4B, False, 16), "v6_4b_nf4": ("Qwen/Qwen3.5-4B", V6_4B, True, 16),
              "v5_4b_fp16": ("Qwen/Qwen3.5-4B", V5_4B, False, 16)}
    cells = []
    for kind, src in NB:
        if kind == "code" and src.startswith("MODELS"): src = src % (repr(models), V6_DATASET)
        c = {"cell_type": kind, "metadata": {}, "source": src}
        if kind == "code": c.update(execution_count=None, outputs=[])
        cells.append(c)
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
    p = ROOT / "kaggle/kyc_judge_v6_verify.ipynb"; p.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    from kagglesdk import KaggleClient
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    req = ApiSaveKernelRequest(); req.slug = f"{KAGGLE_USER}/{KERNEL_SLUG}"; req.new_title = "KYC Name-Match Judge v6 verify"
    req.text = p.read_text(encoding="utf-8"); req.language = "python"; req.kernel_type = "notebook"
    req.is_private = False; req.enable_gpu = True; req.enable_internet = True; req.machine_shape = "NvidiaTeslaT4"
    with KaggleClient() as k: r = k.kernels.kernels_api_client.save_kernel(req)
    print("pushed", getattr(r, "url", None), getattr(r, "error", "") or "")

def cmd_results():
    from kagglesdk import KaggleClient
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest
    with KaggleClient() as k:
        s = ApiGetKernelSessionStatusRequest(); s.user_name = KAGGLE_USER; s.kernel_slug = KERNEL_SLUG
        st = k.kernels.kernels_api_client.get_kernel_session_status(s); print("status", st.status, st.failure_message or "")
        o = ApiListKernelSessionOutputRequest(); o.user_name = KAGGLE_USER; o.kernel_slug = KERNEL_SLUG
        log = k.kernels.kernels_api_client.list_kernel_session_output(o).log or ""
    text = "".join(e.get("data", "") for e in json.loads(log)) if log.strip().startswith("[") else log
    preds = [json.loads(l.split("=", 1)[1]) for l in text.splitlines() if l.startswith("PRED_JSON=")]
    for p in preds:
        (ROOT / f"release_v6/t4_preds_{p['model']}_{p['set']}.jsonl").write_text(
            "".join(json.dumps({"id": i, "output": json.dumps({"decision": d[0], "reason": d[1]}) if d[0] else ""}) + "\n" for i, d in p["pred"].items()))
    line = next((l for l in text.splitlines() if l.startswith("V6_RESULTS_JSON=")), None)
    if not line: print("no final results yet;", len(preds), "per-set prediction blocks found"); return
    res = json.loads(line.split("=", 1)[1]); (ROOT / "release_v6/t4_results_v6.json").write_text(json.dumps(res, indent=1))
    for c, r in res.items(): print(c, {n: (r[n]["macro_f1"], r[n]["false_accept"]) for n in r if n != "peak_vram_gib"}, r["peak_vram_gib"], "GiB")

if __name__ == "__main__":
    globals()["cmd_" + sys.argv[1]]()
