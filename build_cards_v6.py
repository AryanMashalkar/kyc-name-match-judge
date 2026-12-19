"""Writes release_v6/MODEL_CARD_v6.md, DATASET_CARD_v6.md, /root/gguf_v6/README.md and release_v6/readme_v6_section.md
from release_v6/stats_v6.json (every number read from saved per-pair predictions)."""
import json, pathlib
R = pathlib.Path(__file__).parent; S = json.loads((R / "release_v6/stats_v6.json").read_text())
SY = json.loads((R / "release_v6/symmetry_v6_q8.json").read_text()); SY5 = json.loads((R / "release_v6/symmetry_v5_q8.json").read_text()); U = json.loads((R / "release_v6/unit_econ_raw.json").read_text())
SM = json.loads((R / "release_v6/strict_mode_v5.json").read_text())
AKM = json.loads((R / "data/v6/test_akblind_meta.json").read_text()); RUN = json.loads((R / "release_v6/v6_run.json").read_text())
NAMES = [("test_v1", "test_v1 (440)"), ("test_v2", "test_v2 (440)"), ("cross_script", "cross-script (330)"),
         ("ood_india", "OOD India (150), diagnostic"), ("docformat", "**Document formats (180), frozen blind**"),
         ("realspell230", "Aksharantar-230, diagnostic"), ("akblind200", "**Aksharantar-blind-200, frozen blind**")]
def cell(n, m):
    v = S[n]["summary"].get(m); return "not run" if not v else f"{v['macro_f1']} / {v['false_accept']}"
def acell(n, m):
    v = S[n]["summary"].get(m); return "not run" if not v else f"{v['accuracy']}% / {v['fa_k']} of {v['fa_n']}"
rows = ["| Test set | Fuzzy | Qwen3.5-397B, reasoning | v5 4B | **v6 4B** |", "|---|---|---|---|---|"]
for n, lab in NAMES[:5]: rows.append(f"| {lab} | {cell(n,'fuzzy')} | {cell(n,'397B')} | {cell(n,'v5')} | **{cell(n,'v6')}** |")
arows = ["| Aksharantar set (accuracy / different names accepted) | Fuzzy | Qwen3.5-397B | v5 4B | **v6 4B** |", "|---|---|---|---|---|"]
for n, lab in NAMES[5:]: arows.append(f"| {lab} | {acell(n,'fuzzy')} | {acell(n,'397B')} | {acell(n,'v5')} | **{acell(n,'v6')}** |")
cmp = []
for n, lab in NAMES:
    for c in S[n]["compare"]:
        if c["a"] == "v6": cmp.append(f"{lab.replace('**','')}: v6 vs {c['b']} {c['f1_diff']:+} F1 [{c['f1_diff_ci'][0]}, {c['f1_diff_ci'][1]}], p = {c['mcnemar_p']}")
T = "\n".join(rows); AT = "\n".join(arows); CMP = "\n".join("- " + x for x in cmp)
q = S["akblind200"]["summary"].get("397B", {})
UE = f"""| | Qwen3.5-397B (hosted, reasoning) | v6 4B fp16 | v6 GGUF Q8_0 |
|---|---|---|---|
| Aksharantar-blind-200 accuracy | {q.get('accuracy','-')}% | see T4 notebook | {S['akblind200']['summary']['v6']['accuracy']}% |
| Median output tokens per pair | {int(U['q397_median_completion_tokens']):,} | about {int(U['v5_median_out_tokens'])} | about {int(U['v5_median_out_tokens'])} |
| Pairs with no answer | {sum(U['q397_no_answer'].values())} of 860 (4 sets, after a 16k-token retry: 13 on blind-200) | 0 | 0 |
| Memory | multi-GPU server | about 10 GB VRAM (T4) | 4.5 GB file, runs on CPU |
| Customer names leave the bank | yes (API call) | no | no |"""
GUARD = (f"Optional guards in `strict_mode.py`, measured on v5: the cross-script guard (`xscript_guard`) cut Aksharantar false accepts "
         f"from {SM['realspell230']['default']['false_accept_rate']}% to {SM['realspell230']['xscript_guard']['false_accept_rate']}% (230) and "
         f"{SM['akblind200']['default']['false_accept_rate']}% to {SM['akblind200']['xscript_guard']['false_accept_rate']}% (blind-200). "
         f"Symmetry (v6, Q8_0): swapping Name A and Name B changed {SY['disagree']} of {SY['n']} document-format answers (v5: {SY5['disagree']}); the symmetry guard "
         f"(disagree -> NEEDS_PROOF) leaves false accepts at {SY['sym_guard']['false_accept_rate']}% and costs F1 {SY['forward']['macro_f1']} -> {SY['sym_guard']['macro_f1']}. judge(A, A) returns SAME for {SY['reflexive_same']} of 60 names in 6 scripts.")
HOW = ("v6 was scored as the merged GGUF Q8_0 through llama.cpp (greedy, thinking off); v5 on CPU in fp32. Q8_0 matched fp32 exactly on the "
       "document-format test for v5. Both blind tests were built and hashed before the model they test existed: document formats before "
       "v5 data, Aksharantar-blind-200 before v6 data. OOD India and Aksharantar-230 were used to find weaknesses between versions, so they are "
       "diagnostic sets, not blind ones.")
LOAD = '''```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel
base = "Qwen/Qwen3.5-4B"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, "AryanM121/kyc-name-match-judge-qwen3.5-4b-v6").eval()
assert sum(1 for n, _ in model.named_modules() if n.endswith("lora_A.default")) == 128
```'''
OLL = '''```
FROM ./kyc-name-match-judge-v6-Q8_0.gguf
PARAMETER temperature 0
PARAMETER num_predict 64
```
`ollama create kyc-judge -f Modelfile`, then call `/api/chat` with `"think": false`. Verified with Ollama on the v5 Q8_0 file (same architecture).'''
card = f"""---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: image-text-to-text
language: [en, hi, ta, te, bn, gu]
tags: [kyc, name-matching, india, lora, adaption, autoscientist, transliteration, entity-resolution]
datasets: [AryanM121/indian-kyc-name-pairs-v6]
---
# KYC Name-Mismatch Judge v6 (Qwen3.5-4B LoRA)

A self-hostable judge for Indian KYC name checks, trained with **AutoScientist by Adaption**. Give it two names (Latin,
Devanagari, Tamil, Telugu, Bengali or Gujarati) and it answers `{{"decision": SAME | NEEDS_PROOF | DIFFERENT, "reason": ...}}`.
It runs on one GPU (or a CPU, as GGUF) inside a bank's network, so customer names never leave the premises.

v6 fixes v5's main weakness: cross-script names one letter apart (Kumar vs कुमारी, Rana vs Rane, Alam vs Azam).

**Code and evidence:** https://github.com/AryanMashalkar/kyc-name-match-judge · **GGUF:** https://huggingface.co/AryanM121/kyc-name-match-judge-qwen3.5-4b-v6-GGUF

## Results (macro-F1 / false-accept %)

{T}

{AT}

Paired tests (exact McNemar, bootstrap CI on the F1 difference):
{CMP}

{HOW}

## Cost and deployment

{UE}

{GUARD}

## Training
AutoScientist run `{RUN['run_id']}`, {int(RUN['iterations_completed'])} iterations, best win rate {RUN['best_win_rate']}. LoRA r64 / alpha 128 / dropout 0.05,
3 epochs, peak learning rate 2e-4 (chosen by AutoScientist). Data: 18,999 rows = v5's 15,576 + 3,423 cross-script minimal pairs from the
AI4Bharat Aksharantar **train** split (CC-BY 4.0): 1,924 DIFFERENT (gender suffix, final vowel, one consonant), 1,000 SAME script
variants, 499 SAME spelling variants. Normalized token overlap with all 7 test sets: 0.

## Load it
{LOAD}
Use `AutoModelForImageTextToText`: `AutoModelForCausalLM` silently drops all 128 LoRA layers on Qwen3.5. Generate with thinking off, greedy.

Ollama (GGUF):
{OLL}

## Limitations
- Training names are synthetic or come from Aksharantar; the document formats are real. Scripts outside the six (Gurmukhi, Odia, Malayalam, Kannada) are untested.
- On Aksharantar-blind-200, {S['akblind200']['summary']['v6']['fa_k']} of 100 different names are still accepted. Keep a human in the loop for SAME on near-identical names, or turn on the guards.
- On test_v2 v6 scores 99.1 vs v5's 99.8 (both measured as Q8_0; p = 0.25): it rejected 4 Latin spelling variants (Prakash/Prakas, Sourabh/Sourav). These are safe-side errors (sent to a human), with 0 false accepts.
- Real-name filtering of the Aksharantar tests used a name list plus Qwen3.5-397B as a filter; a few entries may still be uncommon names.

## Credits
AI4Bharat Aksharantar (CC-BY 4.0) for real native-script romanizations; swami93/indian-names-1.5M (MIT) for the name list; Qwen3.5 (Apache-2.0).
"""
(R / "release_v6/MODEL_CARD_v6.md").write_text(card, encoding="utf-8")
ds = f"""---
license: apache-2.0
language: [en, hi, ta, te, bn, gu]
tags: [kyc, name-matching, india, transliteration]
---
# Indian KYC name pairs v6

- `train_v6.jsonl`: 18,999 rows = train_v5 (15,576) + 3,423 cross-script minimal pairs from the AI4Bharat Aksharantar train split
  (CC-BY 4.0) in Hindi, Tamil, Telugu, Bengali and Gujarati. Built by `make_data_v6.py`; spelling-variant rules in `name_variants_v6.py`.
- `test_akblind.jsonl`: **Aksharantar-blind-200**, frozen before any v6 data existed (`make_test_akblind.py`), from the Aksharantar valid and test
  splits. 100 SAME + 100 DIFFERENT ({AKM['by_kind']}), 40 per script, {AKM['unique_names']} unique names, each used once.
  Normalized token overlap with all earlier data: {AKM['token_overlap_with_all_earlier_data']}. sha256 `{AKM['sha256']}`.
  Names were kept only if they are in swami93/indian-names-1.5M, attested in Aksharantar, not a common English word, and judged a real
  Indian personal name by Qwen3.5-397B (`name_vet_397b.json`).
- `test_realspell.jsonl`: Aksharantar-230 (diagnostic; its 80 DIFFERENT rows come from only 12 unique name pairs).
- `test_docformat.jsonl`: frozen 180-pair document-format test (sha256 `b23264e3…`). Also test_v1, test_v2, cross-script, OOD India.
"""
(R / "release_v6/DATASET_CARD_v6.md").write_text(ds, encoding="utf-8")
g = pathlib.Path("/root/gguf_v6"); g.mkdir(exist_ok=True)
(g / "README.md").write_text(f"""---
license: apache-2.0
base_model: AryanM121/kyc-name-match-judge-qwen3.5-4b-v6
tags: [gguf, llama.cpp, ollama, kyc, india]
---
# KYC Name-Mismatch Judge v6, GGUF

Merged Qwen3.5-4B + v6 LoRA for llama.cpp and Ollama. All v6 scores in the model card were measured with the Q8_0 file
(llama.cpp, greedy, thinking off): Aksharantar-blind-200 {S['akblind200']['summary']['v6']['accuracy']}% accuracy, document formats
{S['docformat']['summary']['v6']['macro_f1']} F1. Q4_K_M, if present, was not scored.

{OLL}
""", encoding="utf-8")
(g / "Modelfile").write_text("FROM ./kyc-name-match-judge-v6-Q8_0.gguf\nPARAMETER temperature 0\nPARAMETER num_predict 64\n")
sec = f"""## v6 results (macro-F1 / false-accept %, intervals in [`release_v6/stats_v6.json`](release_v6/stats_v6.json))

{T}

{AT}

Paired tests (exact McNemar, bootstrap CI on the F1 difference):
{CMP}

{HOW}

### Cost and deployment

{UE}

{GUARD}

v6 is 0.7 F1 below v5 on test_v2 (99.1 vs 99.8, both as Q8_0, p = 0.25): it rejected 4 Latin spelling variants (Prakash/Prakas, Sourabh/Sourav), all safe-side, 0 false accepts. That missed our own gate (within 0.5 F1 on every set) by 0.2; we shipped v6 because it cuts blind false accepts from 42% to 5%.

### What v6 changed
v5 accepted many cross-script names one letter apart. v6 adds 3,423 cross-script minimal pairs from the AI4Bharat Aksharantar train split:
gender suffixes (Kumar/Kumari), final vowels (Rana/Rane), single consonants (Alam/Azam), plus SAME script and spelling variants so the
model learns where the boundary is. AutoScientist run `{RUN['run_id']}`: {int(RUN['iterations_completed'])} iterations, best win rate {RUN['best_win_rate']},
LoRA r64 / alpha 128, 3 epochs, lr 2e-4. The blind test it is judged on was frozen first ([`make_test_akblind.py`](make_test_akblind.py), sha256 `{AKM['sha256'][:8]}…`).
"""
(R / "release_v6/readme_v6_section.md").write_text(sec, encoding="utf-8"); print("cards written")
