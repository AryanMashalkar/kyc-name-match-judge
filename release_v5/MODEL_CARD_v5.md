---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: image-text-to-text
language: [en, hi, ta, te, bn, gu]
tags: [kyc, name-matching, india, lora, adaption, autoscientist, transliteration, entity-resolution]
datasets: [AryanM121/indian-kyc-name-pairs-v5]
---
# KYC Name-Mismatch Judge v5 (Qwen3.5-4B LoRA)

A self-hostable judge for Indian KYC name checks, trained with **AutoScientist by Adaption**. Give it two names (Latin,
Devanagari, Tamil, Telugu, Bengali or Gujarati) and it answers `{"decision": SAME | NEEDS_PROOF | DIFFERENT, "reason": ...}`.
It runs on one GPU inside a bank's network, so customer names never leave the premises.

![benchmark](https://raw.githubusercontent.com/AryanMashalkar/kyc-name-match-judge/main/assets/benchmark_v5.png)

**Evidence page (every test pair, every model's answer):** https://aryanmashalkar.github.io/kyc-name-match-judge/ ·
**Code:** https://github.com/AryanMashalkar/kyc-name-match-judge

## Results (macro-F1 / false-accept %)

| Test set | Fuzzy | Untrained 4B | Qwen3.5-397B, reasoning | v4 4B | **v5 4B** |
|---|---|---|---|---|---|
| test_v1 (440) | 54.3 / 11.2 | 75.7 / 5.8 | not run | 98.4 / 0.0 | **99.2 / 0.0** |
| test_v2 (440) | 54.2 / 13.3 | 72.7 / 7.1 | not run | 99.5 / 0.0 | **99.8 / 0.0** |
| cross-script (330) | 16.4 / 0.0 | 43.9 / 32.4 | 96.1 / 0.5 | 97.9 / 0.9 | **98.2** / 1.4 |
| OOD India (150) | 45.7 / 21.0 | not run | 85.9 / 14.0 | 78.6 / 27.0 | **88.7** / 15.0 |
| Document formats (180, frozen) | 45.0 / 30.0 | not run | 97.8 / 2.5 | 92.2 / 11.7 | **98.3 / 1.7** |

Exact McNemar tests: v5 beats v4 on OOD (+10.1 F1, 95% CI 4.6 to 16.1, p = 0.004) and document formats (+6.1, CI 1.6 to 10.8,
p = 0.013); it beats the 397B on cross-script (p = 0.002) and ties it on OOD (p = 0.41) and document formats (p = 1.0).
v4 and v5 were scored on CPU from saved per-pair answers; the 397B used its default reasoning (median about 1,600 to 2,300
thinking tokens per pair), and a pair with no final answer counts as wrong. The document-format test was built and hashed
before any v5 training data existed.

## Training
AutoScientist run `bb1caa44-20f0-47ea-a22f-4626de99d6af`, 3 iterations, best win rate 0.640. LoRA r64 / alpha 128 /
dropout 0.05, 2 epochs, peak learning rate 2e-4 (chosen by AutoScientist). Data: 15,576 rows = v4's 10,886 + 4,690 rows aimed
at v4's last weakness (one-letter given-name lookalikes under titles, relation tags, OCR noise, merged spaces and other
scripts), each with a same-noise SAME contrast. Token overlap with all five test sets: 0.

## Load it
```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel
base = "Qwen/Qwen3.5-4B"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, "AryanM121/kyc-name-match-judge-qwen3.5-4b-v5").eval()
assert sum(1 for n, _ in model.named_modules() if n.endswith("lora_A.default")) == 128
```
Use `AutoModelForImageTextToText`: `AutoModelForCausalLM` silently drops all 128 LoRA layers on Qwen3.5. The prompt is the
policy text in the dataset's `prompt` field; generate with thinking off and greedy decoding.

### Real spellings (built after training, v5 never saw them)
230 real names with their real romanizations from AI4Bharat Aksharantar (Hindi, Tamil, Telugu, Bengali, Gujarati).
v5: 81.7% accuracy; 148 of 150 real matches accepted; but 37 of 80 (46%) different names one letter apart are
accepted, mostly cross-script gender-suffix or final-vowel pairs (Kumar vs कुमारी, Rana vs Rane). Fuzzy matching: 34.8%.

## Limitations
Names are synthetic; the document formats are real. On the OOD test 15% of not-same pairs are still accepted, and 46% of real cross-script names one letter apart,
so use it as a human-in-the-loop triage aid. An optional high-security mode (`strict_mode.py` on GitHub) routes spelling variants to review.
