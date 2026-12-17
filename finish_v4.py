"""Finish kit for the v4 runs. v3 files, repos and uploads are never touched.

Keys come only from environment variables (never pass them on the command line):
  ADAPTION_API_KEY   (or key.txt next to this file)  - status, launch_9b, download
  HF_TOKEN           (or `hf auth login`)            - publish_hf
  KAGGLE_API_TOKEN   (or ~/.kaggle/access_token)     - push_eval_notebook, results

Subcommands
  python finish_v4.py status              live status, iterations and win rate of the 4B and 9B runs
  python finish_v4.py launch_9b           (re)launch the 9B run if it is not in release_v4/v4_runs.json yet
  python finish_v4.py download            download finished adapters to release_v4/adapter_4b and adapter_9b
  python finish_v4.py publish_hf          upload v4 adapters + v4 dataset to NEW Hugging Face repos (-v4 suffix)
  python finish_v4.py push_eval_notebook  write kaggle/kyc_judge_v4_verify.ipynb and run it on a Kaggle T4
  python finish_v4.py results             print the v3-vs-v4 table from the finished Kaggle run
"""
import io, json, os, pathlib, sys, tarfile, time

ROOT = pathlib.Path(__file__).resolve().parent
RUNS = ROOT / "release_v4" / "v4_runs.json"
HF_USER, KAGGLE_USER = "AryanM121", "aryanmashalkar"
V3_ADAPTER = f"{HF_USER}/kyc-name-match-judge-qwen3.5-4b"
V3_DATASET = f"{HF_USER}/indian-kyc-name-pairs"
V4_ADAPTER = {"4b": f"{HF_USER}/kyc-name-match-judge-qwen3.5-4b-v4", "9b": f"{HF_USER}/kyc-name-match-judge-qwen3.5-9b-v4"}
V4_DATASET = f"{HF_USER}/indian-kyc-name-pairs-v4"
KERNEL_SLUG = "kyc-name-match-judge-v4-verify"
BASES = {"4b": "Qwen/Qwen3.5-4B", "9b": "Qwen/Qwen3.5-9B"}


def runs():
    return json.loads(RUNS.read_text())


def save_runs(d):
    RUNS.write_text(json.dumps(d, indent=2))


def adaption():
    sys.path.insert(0, str(ROOT))
    from adaption_client import client
    return client


def cmd_status():
    c, d = adaption(), runs()
    print("dataset", d["dataset_name"], d["dataset_id"])
    for k, v in d["runs"].items():
        if not v.get("run_id"):
            print(f"{k}: not launched ({v.get('error', '')[:80]})"); continue
        r = c.autoscientist.get(v["run_id"])
        print(f"{k}: {v['run_id']} status={r.status} iterations={r.iterations_completed} "
              f"best_win_rate={r.best_win_rate} download_ready={r.download_available} error={r.error}")


def cmd_launch_9b():
    c, d = adaption(), runs()
    if d["runs"].get("9b", {}).get("run_id"):
        print("9b already launched:", d["runs"]["9b"]["run_id"]); return
    r = c.autoscientist.create(dataset_id=d["dataset_id"], model=BASES["9b"], max_iterations=2,
                               augmentation_domain_rows=0, augmentation_general_rows=0)
    d["runs"]["9b"] = {"run_id": r.id, "model": BASES["9b"], "max_iterations": 2, "status_at_launch": str(r.status),
                       "launched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    save_runs(d); print("9b launched:", r.id, r.status)


def cmd_download():
    import zstandard
    c, d = adaption(), runs()
    for k, v in d["runs"].items():
        if not v.get("run_id"): continue
        r = c.autoscientist.get(v["run_id"])
        if not r.download_available:
            print(f"{k}: not ready ({r.status})"); continue
        out = ROOT / "release_v4" / f"adapter_{k}"
        if (out / "adapter_model.safetensors").exists():
            print(f"{k}: already downloaded -> {out}"); continue
        raw = c.autoscientist.download(v["run_id"], timeout=1800).read()
        data = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read() if raw[:4] == b"\x28\xb5\x2f\xfd" else raw
        out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            for m in t.getmembers():
                if m.isfile() and ".." not in m.name and not m.name.startswith("/"):
                    m.name = pathlib.Path(m.name).name  # flatten
                    t.extract(m, out)
        v["best_win_rate"] = r.best_win_rate; v["iterations_completed"] = r.iterations_completed
        print(f"{k}: saved to {out} ({sorted(p.name for p in out.iterdir())})")
    save_runs(d)


def cmd_publish_hf():
    from huggingface_hub import HfApi
    api, d = HfApi(), runs()
    api.create_repo(V4_DATASET, repo_type="dataset", exist_ok=True)
    files = {"data/v4/train_v4.jsonl": "train_v4.jsonl", "data/v4/test_ood_india.jsonl": "test_ood_india.jsonl",
             "data/v4/build_audit.json": "build_audit.json", "data/test.jsonl": "test.jsonl", "data/test_v2.jsonl": "test_v2.jsonl",
             "data/v3/test_xscript.jsonl": "test_xscript.jsonl", "data/train.jsonl": "train_v1.jsonl",
             "evaluate.py": "evaluate.py", "make_data.py": "make_data.py", "make_data_v2.py": "make_data_v2.py",
             "make_data_v4.py": "make_data_v4.py", "release_v4/near_identical_audit_v4.json": "near_identical_audit_v4.json",
             "release_v4/DATASET_CARD_v4.md": "README.md"}
    for src, dst in files.items():
        if (ROOT / src).exists():
            api.upload_file(path_or_fileobj=str(ROOT / src), path_in_repo=dst, repo_id=V4_DATASET, repo_type="dataset")
    print("dataset:", f"https://huggingface.co/datasets/{V4_DATASET}")
    for k, repo in V4_ADAPTER.items():
        a = ROOT / "release_v4" / f"adapter_{k}"
        if not (a / "adapter_model.safetensors").exists():
            print(f"{k}: no adapter downloaded, skipped"); continue
        api.create_repo(repo, exist_ok=True)
        card = ROOT / "release_v4" / f"MODEL_CARD_v4_{k}.md"
        api.upload_folder(folder_path=str(a), repo_id=repo, allow_patterns=["*.json", "*.safetensors", "*.jinja"])
        if card.exists(): api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=repo)
        print(f"{k}: https://huggingface.co/{repo}")


NB_CELLS = [
("markdown", """# KYC Name-Mismatch Judge v4 vs v3: verify on a T4

v4 is the same task retrained with **AutoScientist by Adaption** on `train_v4` (10,886 rows): the v3 data plus near-identical surname twins, lowercase honorifics, South Indian initial-first twins, OCR / S/O-W/O-D/O noise, and pairs in **five Indian scripts** (Devanagari, Tamil, Telugu, Bengali, Gujarati).

This notebook loads v3 and v4 with `AutoModelForImageTextToText`, asserts every LoRA layer is attached, and scores both on four held-out sets: `test_v1`, `test_v2`, `cross_script`, and the new **150-pair out-of-distribution India test** (fresh names, 5 buckets). It then benchmarks v4 in 4-bit NF4 (and the 9B v4 in NF4 when published)."""),
("code", """HF_USER = "%s"
V3_ADAPTER, V3_DATASET = "%s", "%s"
V4_ADAPTERS = %s
V4_DATASET = "%s"
!pip -q install -U "transformers>=5.0" "peft>=0.17" accelerate huggingface_hub bitsandbytes matplotlib 2>&1 | grep -v "dependency\\|requires\\|incompatible" || true""" ),
("code", """import json, time, sys, gc, collections, torch
from huggingface_hub import hf_hub_download, HfApi
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
files = {n: hf_hub_download(V4_DATASET, n, repo_type="dataset") for n in
         ["test.jsonl", "test_v2.jsonl", "test_xscript.jsonl", "test_ood_india.jsonl", "evaluate.py", "make_data.py"]}
sys.path.insert(0, files["evaluate.py"].rsplit("/", 1)[0])
from evaluate import parse, metrics
from make_data import POLICY
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
TESTS = {"test_v1": load(files["test.jsonl"]), "test_v2": load(files["test_v2.jsonl"]),
         "cross_script": load(files["test_xscript.jsonl"]), "ood_india": load(files["test_ood_india.jsonl"])}
api = HfApi()
AVAILABLE = {k: r for k, r in V4_ADAPTERS.items() if api.repo_exists(r)}
print({k: len(v) for k, v in TESTS.items()}, "| v4 adapters published:", AVAILABLE)
RESULTS = {}"""),
("code", """BASES = {"4b": "Qwen/Qwen3.5-4B", "9b": "Qwen/Qwen3.5-9B"}
def load_model(base, adapter, nf4=False):
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    kw = dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
              bnb_4bit_compute_dtype=torch.float16)) if nf4 else dict(dtype=torch.float16)
    m = AutoModelForImageTextToText.from_pretrained(base, device_map="cuda", **kw)
    m = PeftModel.from_pretrained(m, adapter).eval()
    n = sum(1 for k, _ in m.named_modules() if k.endswith("lora_A.default"))
    active = sum(1 for k, p in m.named_parameters() if "lora_B" in k and p.abs().sum() > 0)
    assert n > 0 and n == active, f"adapter not applied: {n} attached, {active} active"
    print(f"{adapter} on {base} ({'NF4' if nf4 else 'fp16'}): {n} LoRA layers attached and active, "
          f"{torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
    return m

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", padding_side="left")
def prompts(rows):
    return [tok.apply_chat_template([{"role": "user", "content": r.get("prompt") or f"{POLICY}\\n\\nName A: {r['name_a']}\\nName B: {r['name_b']}"}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
@torch.inference_mode()
def run(m, rows, batch=16):
    out = []
    for i in range(0, len(rows), batch):
        x = tok(prompts(rows[i:i + batch]), return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        y = m.generate(**x, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        out += [tok.decode(o[x["input_ids"].shape[1]:], skip_special_tokens=True) for o in y]
    return out
def score(m, tag, batch=16):
    res = {}
    for name, gold in TESTS.items():
        t = time.time(); pred = [parse(o) for o in run(m, gold, batch)]; dt = time.time() - t
        a = metrics(gold, pred)
        res[name] = dict(macro_f1=a["macro_f1"], false_accept=a["false_accept_rate"], valid_json=a["valid_json"], pairs_per_sec=round(len(gold)/dt, 2))
        if name == "ood_india":
            res[name]["by_bucket"] = {b: metrics([g for g in gold if g["bucket"] == b], [p for g, p in zip(gold, pred) if g["bucket"] == b])["macro_f1"]
                                      for b in sorted({g["bucket"] for g in gold})}
            res[name]["errors"] = [dict(a=g["name_a"], b=g["name_b"], gold=f"{g['decision']}/{g['reason']}", got=f"{p[0]}/{p[1]}")
                                   for g, p in zip(gold, pred) if p[0] != g["decision"]]
        print(f"[{tag}] {name:13}", {k: v for k, v in res[name].items() if k != "errors"})
    res["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    return res"""),
("markdown", "## 1. v3 (the published model) on all four sets, fp16"),
("code", """m = load_model(BASES["4b"], V3_ADAPTER); RESULTS["v3_fp16"] = score(m, "v3 fp16"); del m"""),
("markdown", "## 2. v4 4B, fp16 and 4-bit NF4"),
("code", """if "4b" in AVAILABLE:
    m = load_model(BASES["4b"], AVAILABLE["4b"]); RESULTS["v4_4b_fp16"] = score(m, "v4-4B fp16"); del m
    m = load_model(BASES["4b"], AVAILABLE["4b"], nf4=True); RESULTS["v4_4b_nf4"] = score(m, "v4-4B NF4"); del m
else: print("v4 4B adapter is not published yet")"""),
("markdown", "## 3. v4 9B in 4-bit NF4 (if published)"),
("code", """if "9b" in AVAILABLE:
    tok = AutoTokenizer.from_pretrained(BASES["9b"], padding_side="left")
    m = load_model(BASES["9b"], AVAILABLE["9b"], nf4=True); RESULTS["v4_9b_nf4"] = score(m, "v4-9B NF4", batch=8); del m
else: print("v4 9B adapter is not published; skipped")"""),
("markdown", "## 4. v3 vs v4"),
("code", """from IPython.display import Markdown, display
cols = [k for k in RESULTS]
rows = ["| set | metric | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
for n in TESTS:
    for k, lab in [("macro_f1", "macro-F1"), ("false_accept", "false-accept %"), ("valid_json", "valid JSON %")]:
        rows.append(f"| {n} | {lab} | " + " | ".join(str(RESULTS[c][n][k]) for c in cols) + " |")
rows.append("| all | peak VRAM GiB | " + " | ".join(str(RESULTS[c]["peak_vram_gib"]) for c in cols) + " |")
display(Markdown("\\n".join(rows)))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), dpi=150)
w = 0.8 / len(cols); xs = range(len(TESTS))
for i, c in enumerate(cols):
    for j, (k, a) in enumerate([("macro_f1", ax[0]), ("false_accept", ax[1])]):
        v = [RESULTS[c][n][k] for n in TESTS]; b = a.bar([x + i*w for x in xs], v, w, label=c)
        a.bar_label(b, fmt="%.1f", fontsize=7)
for a, t in zip(ax, ["Macro-F1 % (higher is better)", "False-accept % (lower is better)"]):
    a.set_xticks([x + w*(len(cols)-1)/2 for x in xs]); a.set_xticklabels(list(TESTS)); a.set_title(t); a.spines[["top", "right"]].set_visible(False)
ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig("/kaggle/working/v3_vs_v4.png")
json.dump(RESULTS, open("/kaggle/working/v4_results.json", "w"), indent=1, ensure_ascii=False)
print("V4_RESULTS_JSON=" + json.dumps(RESULTS, ensure_ascii=False))"""),
]


def build_notebook():
    cells = []
    for kind, src in NB_CELLS:
        if kind == "code" and src.startswith("HF_USER"):
            src = src % (HF_USER, V3_ADAPTER, V3_DATASET, json.dumps(V4_ADAPTER), V4_DATASET)
        c = {"cell_type": kind, "metadata": {}, "source": src}
        if kind == "code": c.update(execution_count=None, outputs=[])
        cells.append(c)
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    p = ROOT / "kaggle" / "kyc_judge_v4_verify.ipynb"
    p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return p


def kaggle():
    from kagglesdk import KaggleClient
    return KaggleClient()


def cmd_push_eval_notebook():
    p = build_notebook(); print("wrote", p)
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    req = ApiSaveKernelRequest()
    req.slug = f"{KAGGLE_USER}/{KERNEL_SLUG}"; req.new_title = "KYC Name-Match Judge v4 verify"
    req.text = p.read_text(encoding="utf-8"); req.language = "python"; req.kernel_type = "notebook"
    req.is_private = False; req.enable_gpu = True; req.enable_internet = True; req.machine_shape = "NvidiaTeslaT4"
    with kaggle() as k:
        r = k.kernels.kernels_api_client.save_kernel(req)
    print("pushed:", getattr(r, "url", None) or f"https://www.kaggle.com/code/{KAGGLE_USER}/{KERNEL_SLUG}", getattr(r, "error", "") or "")
    print("It runs on a T4 now; check with: python finish_v4.py results")


def cmd_results():
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest
    with kaggle() as k:
        s = ApiGetKernelSessionStatusRequest(); s.user_name = KAGGLE_USER; s.kernel_slug = KERNEL_SLUG
        st = k.kernels.kernels_api_client.get_kernel_session_status(s); print("kernel status:", st.status, st.failure_message or "")
        o = ApiListKernelSessionOutputRequest(); o.user_name = KAGGLE_USER; o.kernel_slug = KERNEL_SLUG
        log = k.kernels.kernels_api_client.list_kernel_session_output(o).log or ""
    text = "".join(e.get("data", "") for e in json.loads(log)) if log.strip().startswith("[") else log
    line = next((l for l in text.splitlines() if l.startswith("V4_RESULTS_JSON=")), None)
    if not line: print("no results yet"); return
    res = json.loads(line.split("=", 1)[1]); out = ROOT / "release_v4" / "t4_results_v4.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False)); print("saved", out)
    for c, r in res.items():
        print(c, {n: (r[n]["macro_f1"], r[n]["false_accept"]) for n in ["test_v1", "test_v2", "cross_script", "ood_india"]}, r["peak_vram_gib"], "GiB")


if __name__ == "__main__":
    cmds = {n[4:]: f for n, f in globals().items() if n.startswith("cmd_")}
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        print(__doc__); sys.exit(1)
    cmds[sys.argv[1]]()
