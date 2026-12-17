"""Build the v3 model card (HF + Kaggle), the GitHub README and the dataset card from result files.
Numbers come from release_v3/results.json, release_v3/analysis.json and release_v3/t4_results.json (Kaggle notebook output)."""
import json, pathlib, re
R = pathlib.Path(__file__).parent
res = json.load(open(R / "release_v3/results.json")); an = json.load(open(R / "release_v3/analysis.json")); t4 = json.load(open(R / "release_v3/t4_results.json"))
base = (R / "release_v3/README_card_base.md").read_text(encoding="utf-8")
gh_base = (R / "release_v3/README_github_base.md").read_text(encoding="utf-8")
show = (R / "release_v3/showcase.md").read_text(encoding="utf-8")
RAW = "https://raw.githubusercontent.com/AryanMashalkar/kyc-name-match-judge/main/"
NB = "https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-verify-scores-on-t4"
L = dict(hf="https://huggingface.co/AryanM121/kyc-name-match-judge-qwen3.5-4b", hfd="https://huggingface.co/datasets/AryanM121/indian-kyc-name-pairs",
         km="https://www.kaggle.com/models/aryanmashalkar/kyc-name-match-judge", kd="https://www.kaggle.com/datasets/aryanmashalkar/indian-kyc-name-pairs",
         gh="https://github.com/AryanMashalkar/kyc-name-match-judge", nb=NB)
SETS = [("test_v1 (440)", "test_v1"), ("test_v2 (440)", "test_v2"), ("cross-script (330)", "cross_script")]
v3 = res["Tuned Qwen3.5-4B v3"]; fb, nb = t4["fp16"]["bench"], t4["nf4"]["bench"]
def f(x): return "n/a" if x is None else f"{x:.1f}"

def master():
    rows = ["| Method | Run on | test_v1 F1 / FAR | test_v2 F1 / FAR | Cross-script F1 / FAR | Valid JSON | Peak VRAM | Latency, 1 pair |",
            "|---|---|---|---|---|---|---|---|"]
    names = [("Classical fuzzy (Levenshtein + token sort)", "Classical fuzzy"), ("Untrained Qwen3.5-4B, few-shot", "Untrained Qwen3.5-4B (few-shot)"),
             ("Tuned Qwen3.5-2B v1", "Tuned 2B v1"), ("Tuned Qwen3.5-4B v2", "Tuned 4B v2"), ("Tuned Qwen3.5-4B v3", "**Tuned 4B v3**")]
    for k, n in names:
        vj = [res[k][s]["valid_json"] for s, _ in SETS]
        vjs = "n/a" if vj[0] is None else f"{min(vj):.0f}%"
        cells = [f"{f(res[k][s]['macro_f1'])} / {f(res[k][s]['false_accept'])}%" for s, _ in SETS]
        if "v3" in k: cells = [f"**{c}**" for c in cells]
        rows.append(f"| {n} | CPU, bf16 | " + " | ".join(cells) + f" | {vjs} | n/a | n/a |")
    for tag, n in [("fp16", "Tuned 4B v3"), ("nf4", "Tuned 4B v3, **4-bit NF4**")]:
        cells = [f"{t4[tag][k]['macro_f1']} / {t4[tag][k]['false_accept']}%" for _, k in SETS]
        vj = min(t4[tag][k]["valid_json"] for _, k in SETS); b = t4[tag]["bench"]
        rows.append(f"| {n} | [Kaggle T4]({NB}), {'fp16' if tag=='fp16' else 'NF4 + fp16 compute'} | " + " | ".join(cells) + f" | {vj:.0f}% | {b['peak_vram_gib']} GiB | {b['p50_ms']} ms (p50) |")
    return "\n".join(rows)

def badges(rel):
    b = [("Macro--F1", f"{v3['test_v1 (440)']['macro_f1']}%25", "338ced"), ("Cross--script F1", f"{v3['cross-script (330)']['macro_f1']}%25", "338ced"),
         ("False accept test_v1", f"{v3['test_v1 (440)']['false_accept']}%25", "00a888"), ("Valid JSON", "100%25", "00a888"),
         ("On--prem", f"1×T4 {fb['peak_vram_gib']} GiB fp16 / {nb['peak_vram_gib']} GiB 4--bit", "9887ef"), ("License", "Apache 2.0", "555555")]
    s = " ".join(f"![{a}](https://img.shields.io/badge/{a.replace(' ', '%20')}-{v.replace(' ', '%20')}-{c})" for a, v, c in b)
    s += f" [![HF](https://img.shields.io/badge/Hugging%20Face-model-ffcc4d)]({L['hf']}) [![Kaggle](https://img.shields.io/badge/Kaggle-model-20beff)]({L['km']}) [![Notebook](https://img.shields.io/badge/Kaggle-T4%20notebook-20beff)]({NB})"
    return s

def body(img):
    xs = v3["cross-script (330)"]; u = res["Untrained Qwen3.5-4B, few-shot"]["cross-script (330)"]
    head = f"""![Benchmark: macro-F1 and false-accept rate]({img}assets/benchmark_hero.png)

{{BADGES}}

**Links:** [Model on Hugging Face]({L['hf']}) · [Dataset on Hugging Face]({L['hfd']}) · [Model on Kaggle]({L['km']}) · [Dataset on Kaggle]({L['kd']}) · [Executed Kaggle T4 notebook]({NB}) · [GitHub]({L['gh']})

> **In 15 seconds.** Indian banks must check that the name on a PAN card ("Laxmi Tewari") matches the Aadhaar ("लक्ष्मी तिवारी") and the account form ("Lakshmi Tiwari"). Fuzzy matching can't read Devanagari, and a general LLM API means sending customer names abroad. This is a 4B open model with a 170 MB adapter, trained with Adaption's AutoScientist. It runs inside the bank's own network on one free-tier T4: **{fb['peak_vram_gib']} GiB of GPU memory in fp16, or {nb['peak_vram_gib']} GiB in 4-bit**. It reaches **{v3['test_v1 (440)']['macro_f1']} / {v3['test_v2 (440)']['macro_f1']} / {xs['macro_f1']} macro-F1** on three held-out test sets, and cuts cross-script false accepts from **{u['false_accept']}% to {xs['false_accept']}%**.

@@SPLIT@@## Master comparison

FAR = false-accept rate, the share of not-SAME pairs called SAME. That is the costly error in KYC. The CPU rows are the reference evaluation. The Kaggle rows were rerun independently in the [public notebook]({NB}) on a {fb['gpu']}, where fp16 and NF4 change a handful of answers.

{{MASTER}}

Throughput at batch size 8 on the T4: {fb['pairs_per_sec_batch8']} pairs/s in fp16 and {nb['pairs_per_sec_batch8']} pairs/s in 4-bit NF4. p95 latency for one pair: {fb['p95_ms']} ms in fp16 and {nb['p95_ms']} ms in NF4.

**The 4-bit trade-off, measured.** NF4 halves GPU memory ({fb['peak_vram_gib']} → {nb['peak_vram_gib']} GiB) but costs about 4 macro-F1 points. Almost all of the extra errors are INITIALS pairs called INITIAL_CONFLICT, which turns NEEDS_PROOF into DIFFERENT. That is the safe direction for KYC: the customer is sent to manual review, not wrongly accepted. False accepts stay at or below fp16 on two of the three sets. Our recommendation is fp16/bf16 on a 16 GB GPU, with NF4 for constrained hardware. All 128 LoRA layers are attached in both modes (asserted in the notebook).

![AutoScientist progression and on-prem efficiency]({img}assets/ablation_and_efficiency.png)

> **Critical catch: Qwen3.5-4B silently drops all 128 LoRA layers under `AutoModelForCausalLM`.** The checkpoint is `Qwen3_5ForConditionalGeneration` (vision-language), so the adapter's weights live under `model.language_model.layers.*`. Loaded with `AutoModelForCausalLM`, PEFT only prints a "missing adapter keys" warning and you are silently evaluating the untrained base model. Our scripts, demo app and notebook load with `AutoModelForImageTextToText` and refuse to run unless the adapter is attached:
> ```python
> model = PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.float16), ADAPTER)
> assert sum(n.endswith("lora_A.default") for n, _ in model.named_modules()) == 128, "adapter not applied"
> ```

## Side by side: 12 hard KYC pairs (10 wins, 2 honest failures)

Every cell is a recorded output from our evaluation runs. `showcase_v3.py` picks the rows, and the [notebook]({NB}) regenerates the v3 column live. The last two rows are real v3 failures, kept in on purpose.

{{SHOW}}
![Confusion matrices for v3]({img}assets/error_analysis_matrix.png)
"""
    return head.replace("{BADGES}", badges(img == "")).replace("{MASTER}", master()).replace("{SHOW}", show)

def stack(img):
    return f"""## Adaption stack: what was used, and where

| Adaption tool | What we did | Evidence |
|---|---|---|
| **AutoScientist** | 3 runs: v1 on Qwen3.5-2B (1 iteration), v2 and v3 on Qwen3.5-4B (3 iterations each). AutoScientist chose LoRA rank, learning rate, epochs and schedule. | Run IDs and hyperparameters in the Training table below, read from the Adaption API and the adapters' `adapter_config.json` |
| **Hosted LLM (Qwen3.5-397B on Adaption)** | Generated the cross-script name lexicon: 526 raw rows, 217 kept after validation | `cleaning_audit.json` |
| **Adaptive Data: Invent** | Same lexicon request (157 rows returned). Audited and rejected: code fences, and place names such as "Karnataka" given as people | `cleaning_audit_adaptive_data_invent.json` |
| **Adaptive Data: rewrite pilot** | 200-row pilot on v1 data: 34 completions wrapped in code fences and 8 labels changed, so it was not used. Labels stay set by construction | `data/adapt_pilot_200.csv` |
| **Visualize** | Audited label balance, cross-script coverage, the initials boundary and lookalike traps. This found the missing near-identical surname contrast pairs behind our main false accept | "Adaption Visualize insights" below, with screenshots in `assets/` |

## Adaption Visualize insights

We loaded the v3 training data into **Adaption Visualize** (dataset `kyc-name-match-train-v3`; Visualize's view holds 5,000 of its 8,100 rows) and used it to audit class balance, the initials boundary and lookalike traps. The screenshots are Visualize's own output.

### 1. Label balance and cross-script coverage
![Visualize: labels by script pairing]({img}assets/visualize_1.png)

- Balanced classes: SAME **1,863**, DIFFERENT **1,658**, NEEDS_PROOF **1,479**.
- **1,509 cross-script rows (30.2%)**. Cross-script pairs are most common on the risky labels: NEEDS_PROOF 33.1%, DIFFERENT 32.7%, SAME 25.7%.

### 2. The INITIALS vs INITIAL_CONFLICT boundary
![Visualize: initials analysis]({img}assets/visualize_2.jpg)

- Near 50/50 contrast: NEEDS_PROOF / INITIALS **738 rows (50.5%)** vs DIFFERENT / INITIAL_CONFLICT **722 rows (49.5%)**. 913 rows abbreviate the first name and 547 the middle name.
- The rule is the same across scripts. A matching initial (`K Devi Patil` vs `कार्तिक देवी पाटिल`) goes to NEEDS_PROOF, and a conflicting one (`Anil G Kapoor` vs `अनिल विनोद कपूर`) is INITIAL_CONFLICT.

### 3. Near-identical false-accept traps, and the surname gap
![Visualize: near-identical lookalike traps]({img}assets/visualize_3.jpg)

- **335 of 5,000 rows (6.7%)** are DIFFERENT pairs only 1 or 2 characters apart (223 one-character, 112 two-character), such as `Ramesh Malhotra` vs `Rakesh Malhotra` and `Sita Malhotra` vs `Gita Malhotra`. That is 20.2% of all DIFFERENT rows.
- Of those 335, **329** are GIVEN_NAME_MISMATCH, 4 MIDDLE_NAME_MISMATCH, 2 INITIAL_CONFLICT, and **none differ only in the surname**.
- **What this explains.** Our policy labels a surname change NEEDS_PROOF, not DIFFERENT. We checked the full 8,100-row set with `near_identical_audit.py`: among pairs at most 2 characters apart, **744 are SAME / SPELLING_VARIANT and 0 are NEEDS_PROOF / SURNAME_MISMATCH**. So the model has seen many "small edit means same person" examples and no "small surname edit means needs proof" examples. That matches its main remaining false accept (Shah vs Sharma called a spelling variant), and it is the target for v4 data: near-identical surname contrast pairs.
"""

def audit_md():
    a = an["dataset_audit"]
    rows = ["| Split | Rows | SAME / NEEDS_PROOF / DIFFERENT | Cross-script pairs | Pairs also in train | Full names also in train |", "|---|---|---|---|---|---|"]
    for k, n in [("train_v3", "train_v3"), ("test_v1", "test_v1"), ("test_v2", "test_v2"), ("cross_script", "cross-script")]:
        s = a[k]; d = s["decision"]
        rows.append(f"| {n} | {s['n']:,} | {d.get('SAME',0)} / {d.get('NEEDS_PROOF',0)} / {d.get('DIFFERENT',0)} | {s['cross_script']} | "
                    + ("n/a | n/a |" if k == "train_v3" else f"{s['exact_pair_overlap_with_train']} | {s['normalized_full_name_overlap_with_train']} |"))
    return "\n".join(rows)

# ---- model card (HF + Kaggle) ----
card = base
card = re.sub(r"### Reproduced independently on a free Kaggle T4.*?(?=## Where fuzzy)", "", card, flags=re.S)
card = re.sub(r"## Where fuzzy matching and the base model fail.*?(?=## Why a small model)", "", card, flags=re.S)
intro_end = card.index("## Why a small model")
def build_card(img):
    top, rest = body(img).split("@@SPLIT@@")
    k = card.index("Trained with **AutoScientist by Adaption**.") + len("Trained with **AutoScientist by Adaption**.")
    c = card[:k] + "\n\n" + top + card[k:intro_end] + rest + "\n" + card[intro_end:]
    c = c.replace("## Training\n", stack(img) + "\n## Training\n", 1)
    c = re.sub(r"## Visual analysis \(Adaption Visualize\).*?(?=## Errors that remain)", "", c, flags=re.S)
    c = c.replace("## Data cleaning audit\n", "## Data cleaning audit\n\nMeasured leakage and balance (from `analysis_v3.py`; names normalised for case, dots and spacing):\n\n" + audit_md() + "\n\n", 1)
    return c
hf_card = build_card(RAW)
(R / "release_v3/README.md").write_text(hf_card, encoding="utf-8")
kag = hf_card.split("---", 2)[2].lstrip() if hf_card.startswith("---") else hf_card
(R / "release_v3/KAGGLE_MODEL_CARD.md").write_text(kag, encoding="utf-8")

# ---- GitHub README ----
gh = build_card("").split("---", 2)[2].lstrip()
repo = gh_base[gh_base.index("## Repository"):]
repo = repo.replace("| `master_table.py` | Builds the ablation table from `preds/` |",
                    "| `master_table.py` | Builds the ablation table from `preds/` |\n| `analysis_v3.py`, `showcase_v3.py`, `make_charts.py`, `build_cards.py` | Error analysis, showcase table, charts and these cards, all from saved outputs |\n| `kaggle/kyc_judge_verify.ipynb` | The public T4 notebook: adapter check, scores, 4-bit benchmark, confusion matrices, audit |")
gh = gh.replace("## Credits", repo + "\n## Credits", 1) if "## Credits" in gh else gh + "\n" + repo
(R / "README.md").write_text(gh, encoding="utf-8")

# ---- dataset card ----
dc = (R / "release_v3/DATASET_CARD.md").read_text(encoding="utf-8")
dc = re.sub(r"\n## Measured audit.*?(?=\n## Limitations)", "", dc, flags=re.S)
dc = dc.replace("\n## Limitations", "\n## Measured audit\n\nComputed by `analysis_v3.py` (also included). Names are normalised for case, dots and spacing before the overlap check.\n\n" + audit_md()
                + f"\n\nEach test set is balanced across its reasons (about 40 rows per reason in test_v1 and test_v2, and 36 or 37 in cross-script). `showcase_12.jsonl` holds the 12 pairs shown in the model card with recorded outputs, and `analysis.json` lists every remaining v3 error.\n\nLinks: [model]({L['hf']}) · [Kaggle dataset]({L['kd']}) · [executed T4 notebook]({NB}) · [GitHub]({L['gh']})\n\n## Limitations", 1)
(R / "release_v3/DATASET_CARD.md").write_text(dc, encoding="utf-8")
print("cards built:", len(hf_card), len(gh), len(dc))
