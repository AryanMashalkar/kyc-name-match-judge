---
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
Devanagari, Tamil, Telugu, Bengali or Gujarati) and it answers `{"decision": SAME | NEEDS_PROOF | DIFFERENT, "reason": ...}`.
It runs on one GPU (or a CPU, as GGUF) inside a bank's network, so customer names never leave the premises.

v6 fixes v5's main weakness: cross-script names one letter apart (Kumar vs कुमारी, Rana vs Rane, Alam vs Azam).

**Code and evidence:** https://github.com/AryanMashalkar/kyc-name-match-judge · **GGUF:** https://huggingface.co/AryanM121/kyc-name-match-judge-qwen3.5-4b-v6-GGUF

## Results (macro-F1 / false-accept %)

| Test set | Fuzzy | Qwen3.5-397B, reasoning | v5 4B | **v6 4B** |
|---|---|---|---|---|
| test_v1 (440) | 54.3 / 11.2 | not run | 99.2 / 0.0 | **100.0 / 0.0** |
| test_v2 (440) | 54.2 / 13.3 | not run | 99.8 / 0.0 | **99.1 / 0.0** |
| cross-script (330) | 16.4 / 0.0 | 96.1 / 0.5 | 98.2 / 1.4 | **98.8 / 0.0** |
| OOD India (150), diagnostic | 45.7 / 21.0 | 85.9 / 14.0 | 88.7 / 15.0 | **94.1 / 3.0** |
| **Document formats (180), frozen blind** | 45.0 / 30.0 | 97.8 / 2.5 | 98.3 / 1.7 | **100.0 / 0.0** |

| Aksharantar set (accuracy / different names accepted) | Fuzzy | Qwen3.5-397B | v5 4B | **v6 4B** |
|---|---|---|---|---|
| Aksharantar-230, diagnostic | 34.8% / 0 of 80 | not run | 81.7% / 37 of 80 | **95.7% / 8 of 80** |
| **Aksharantar-blind-200, frozen blind** | 50.0% / 0 of 100 | 73.5% / 40 of 100 | 76.0% / 42 of 100 | **94.0% / 5 of 100** |

Paired tests (exact McNemar, bootstrap CI on the F1 difference):
- test_v1 (440): v6 vs v5 +0.8 F1 [0.0, 1.9], p = 0.25
- test_v2 (440): v6 vs v5 -0.7 F1 [-1.5, 0.0], p = 0.25
- cross-script (330): v6 vs v5 +0.6 F1 [-1.0, 2.5], p = 0.727
- cross-script (330): v6 vs 397B +2.7 F1 [0.8, 4.8], p = 0.000311
- OOD India (150), diagnostic: v6 vs v5 +5.4 F1 [-0.1, 10.8], p = 0.0963
- OOD India (150), diagnostic: v6 vs 397B +8.2 F1 [1.6, 14.4], p = 0.0146
- Document formats (180), frozen blind: v6 vs v5 +1.7 F1 [0.0, 4.0], p = 0.25
- Document formats (180), frozen blind: v6 vs 397B +2.2 F1 [0.5, 5.0], p = 0.125
- Aksharantar-230, diagnostic: v6 vs v5 +12.1 F1 [8.4, 16.1], p = 4.66e-10
- Aksharantar-blind-200, frozen blind: v6 vs v5 +12.4 F1 [8.5, 16.6], p = 4.41e-08
- Aksharantar-blind-200, frozen blind: v6 vs 397B +13.6 F1 [9.4, 18.0], p = 1.31e-08

v6 was scored as the merged GGUF Q8_0 through llama.cpp (greedy, thinking off); v5 on CPU in fp32. Q8_0 matched fp32 exactly on the document-format test for v5. Both blind tests were built and hashed before the model they test existed: document formats before v5 data, Aksharantar-blind-200 before v6 data. OOD India and Aksharantar-230 were used to find weaknesses between versions, so they are diagnostic sets, not blind ones.

## Kaggle T4 check (one executed notebook: [kyc-name-match-judge-v6-verify](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-v6-verify))

| Model | test_v1 | test_v2 | cross-script | OOD | docformat | Aksharantar-230 (acc / FA) | Blind-200 (acc / FA) | VRAM |
|---|---|---|---|---|---|---|---|---|
| **v6 4B fp16** | 100.0/0.0 | 99.1/0.0 | 98.8/0.0 | 94.1/3.0 | 100.0/0.0 | 95.7% / 8 of 80 | 94.0% / 5 of 100 | 10.1 GB |
| v6 4B NF4 | 99.7/0.0 | 98.7/0.0 | 97.9/0.5 | 95.4/4.0 | 99.4/0.0 | 96.5% / 4 of 80 | 93.0% / 5 of 100 | 4.7 GB |
| v5 4B fp16 | 99.2/0.0 | 99.8/0.0 | 98.2/1.4 | 88.7/15.0 | 98.3/1.7 | 82.6% / 36 of 80 | 76.5% / 41 of 100 | 10.1 GB |

v6 fp16 on the T4 matches the GGUF Q8_0 scores above on every set. Per-pair answers: `release_v6/t4_preds_*.jsonl`.

## Cost and deployment

| | Qwen3.5-397B (hosted, reasoning) | v6 4B fp16 | v6 GGUF Q8_0 |
|---|---|---|---|
| Aksharantar-blind-200 accuracy | 73.5% | 94.0% (T4) | 94.0% |
| Median output tokens per pair | 2,148 | about 19 | about 19 |
| Pairs with no answer | 99 of 860 (4 sets, after a 16k-token retry: 13 on blind-200) | 0 | 0 |
| Memory | multi-GPU server | about 10 GB VRAM (T4) | 4.5 GB file, runs on CPU |
| Customer names leave the bank | yes (API call) | no | no |

Optional guards in `strict_mode.py`, measured on v5: the cross-script guard (`xscript_guard`) cut Aksharantar false accepts from 46.2% to 21.2% (230) and 42.0% to 17.0% (blind-200). Symmetry (v6, Q8_0): swapping Name A and Name B changed 2 of 180 document-format answers (v5: 6); v6 already has 0 false accepts there, so the symmetry guard (disagree -> NEEDS_PROOF) only costs F1 (100.0 -> 98.9). judge(A, A) returns SAME for 60 of 60 names in 6 scripts.

## Training
AutoScientist run `f8868b6a-738b-4901-a5ba-5679773191ed`, 3 iterations, best win rate 0.6243. LoRA r64 / alpha 128 / dropout 0.05,
3 epochs, peak learning rate 2e-4 (chosen by AutoScientist). Data: 18,999 rows = v5's 15,576 + 3,423 cross-script minimal pairs from the
AI4Bharat Aksharantar **train** split (CC-BY 4.0): 1,924 DIFFERENT (gender suffix, final vowel, one consonant), 1,000 SAME script
variants, 499 SAME spelling variants. Normalized token overlap with all 7 test sets: 0.

## Load it
```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel
base = "Qwen/Qwen3.5-4B"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, "AryanM121/kyc-name-match-judge-qwen3.5-4b-v6").eval()
assert sum(1 for n, _ in model.named_modules() if n.endswith("lora_A.default")) == 128
```
Use `AutoModelForImageTextToText`: `AutoModelForCausalLM` silently drops all 128 LoRA layers on Qwen3.5. Generate with thinking off, greedy.

Ollama (GGUF):
```
FROM ./kyc-name-match-judge-v6-Q8_0.gguf
PARAMETER temperature 0
PARAMETER num_predict 64
```
`ollama create kyc-judge -f Modelfile`, then call `/api/chat` with `"think": false`. Verified with Ollama on the v5 Q8_0 file (same architecture).

## Limitations
- Training names are synthetic or come from Aksharantar; the document formats are real. Scripts outside the six (Gurmukhi, Odia, Malayalam, Kannada) are untested.
- On Aksharantar-blind-200, 5 of 100 different names are still accepted. Keep a human in the loop for SAME on near-identical names, or turn on the guards.
- On test_v2 v6 scores 99.1 vs v5's 99.8 (both measured as Q8_0; p = 0.25): it rejected 4 Latin spelling variants (Prakash/Prakas, Sourabh/Sourav). These are safe-side errors (sent to a human), with 0 false accepts.
- Real-name filtering of the Aksharantar tests used a name list plus Qwen3.5-397B as a filter; a few entries may still be uncommon names.

## Credits
AI4Bharat Aksharantar (CC-BY 4.0) for real native-script romanizations; swami93/indian-names-1.5M (MIT) for the name list; Qwen3.5 (Apache-2.0).
