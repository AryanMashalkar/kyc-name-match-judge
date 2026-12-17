---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: text-generation
language: [en, hi, mr, ta, te, bn, gu]
datasets: [AryanM121/indian-kyc-name-pairs-v4]
tags: [kyc, india, name-matching, cross-script, lora, adaption, autoscientist]
---
# KYC Name-Mismatch Judge v4 (Qwen3.5-4B LoRA)

A self-hostable LoRA judge for Indian KYC name checks. It compares two names (Latin, Devanagari, Tamil, Telugu, Bengali or Gujarati script) and answers `{"decision": SAME | NEEDS_PROOF | DIFFERENT, "reason": ...}`. It runs inside a bank's own network, in 4.6 GB of GPU memory at 4-bit, so customer names never leave the premises.

Trained with **AutoScientist by Adaption**: run `2833ceab-b9a5-4294-91e4-3fb8c5486052`, 3 iterations, best win rate 0.656 (v3: 0.627), LoRA r32 / alpha 64 / dropout 0.05, 3 epochs. The training data is [`indian-kyc-name-pairs-v4`](https://huggingface.co/datasets/AryanM121/indian-kyc-name-pairs-v4): 10,886 rows. v3 stays published at [AryanM121/kyc-name-match-judge-qwen3.5-4b](https://huggingface.co/AryanM121/kyc-name-match-judge-qwen3.5-4b).

![v4 benchmark](https://raw.githubusercontent.com/AryanMashalkar/kyc-name-match-judge/main/assets/benchmark_v4.png)

## Results (macro-F1 / false-accept %, Kaggle T4, every number from one executed notebook)

| Test set | Classical fuzzy | Untrained 4B (few-shot) | v3 fp16 | **v4 fp16** | v4 4-bit NF4 |
|---|---|---|---|---|---|
| test_v1 (440) | 54.3 / 11.2 | 75.7 / 5.8 | 97.8 / 0.0 | **98.4 / 0.0** | 95.7 / 0.0 |
| test_v2 (440, harder) | 54.2 / 13.3 | 72.7 / 7.1 | 97.9 / 1.2 | **99.5 / 0.0** | 97.9 / 0.0 |
| cross-script (330) | 16.4 / 0.0 | 43.9 / 32.4 | 94.2 / 2.3 | **97.6 / 0.9** | 96.0 / 0.5 |
| OOD India (150, new) | 45.7 / 21.0 | not run | 70.0 / 29.0 | **78.6 / 27.0** | 78.8 / 26.0 |

Valid JSON is 100% for every row. Peak GPU memory is 9.91 GiB in fp16 and **4.57 GiB in 4-bit**. The fuzzy and untrained-4B numbers come from our earlier CPU evaluation runs ([GitHub](https://github.com/AryanMashalkar/kyc-name-match-judge)). Notebook: [kyc-name-match-judge-v4-verify](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-v4-verify).

**OOD India by bucket (macro-F1, v3 → v4):** adversarial lookalikes 37.6 → **72.5**, relation prefixes + lowercase titles 54.9 → **67.5**, OCR noise 54.9 → **64.9**, South Indian initials 100.0 → 100.0, multi-script 86.1 → 82.2 (lower in fp16; 89.8 in 4-bit).

## The loop that produced v4
1. **Adaption Visualize** on v3's training data pointed us at near-identical name traps. Our follow-up audit (`near_identical_audit.py`) then counted 744 near-identical `SAME / SPELLING_VARIANT` pairs and **0** near-identical `NEEDS_PROOF / SURNAME_MISMATCH` pairs. That explains v3's Shah/Sharma errors on test_v2.
2. v4 data adds **226** near-identical surname traps (Patel/Patil, Mehta/Mehra, Gupta/Gupte and more), keeping Shah, Sharma and Singh out of training so the test stays honest. It also adds lowercase honorifics, S/O-W/O-D/O prefixes, PAN/Aadhaar OCR noise, South Indian initial-first twins, and pairs in Tamil, Telugu, Bengali and Gujarati. Every non-Latin row is converted deterministically and checked against its Unicode block.
3. **AutoScientist** retrained on it. On test_v2, false-accepts went from 1.2% to **0.0%** and macro-F1 from 97.9 to **99.5**.

Leakage: normalized full-name overlap of train_v4 with every test set is 0, 0, 0, 0.

## Optional high-security mode (no retraining)
A bank that prefers manual review over any false accept can send every Latin-script `SAME / SPELLING_VARIANT` to a reviewer (`strict_mode.py` on GitHub, measured on saved v4 predictions). OOD India false-accepts drop from 27.0% to **10.0%**. The cost is lower macro-F1 (test_v1 98.4 → 90.4, test_v2 99.5 → 91.3, OOD 78.6 → 67.6), because about 1 in 5 genuine matches goes to a human. The default setting is the published one.

## Load it (use AutoModelForImageTextToText)
```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
base = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-4B", dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(base, "AryanM121/kyc-name-match-judge-qwen3.5-4b-v4").eval()
assert sum(n.endswith("lora_A.default") for n, _ in model.named_modules()) == 128  # all LoRA layers attached
```
Qwen3.5-4B is a vision-language checkpoint. With `AutoModelForCausalLM`, PEFT finds none of the 128 target modules and silently runs the untrained base model.

## Limitations
- One-letter given-name lookalikes (Tejas/Tejal, Pranav/Pranay) and OCR-noised versions of them are still sometimes accepted as spelling variants. OOD false-accepts are 27%, so keep a human review step for SAME on near-identical names.
- The data is synthetic and built from rules, not real KYC records. The OOD test was built alongside the v4 data, so it targets what v4 adds.
- Multi-script OOD F1 fell from 86.1 to 82.2 in fp16, though it rose to 89.8 in 4-bit.

Code, data builder and every prediction file: [GitHub](https://github.com/AryanMashalkar/kyc-name-match-judge) · Kaggle: [model](https://www.kaggle.com/models/aryanmashalkar/kyc-name-match-judge-v4) · [dataset](https://www.kaggle.com/datasets/aryanmashalkar/indian-kyc-name-pairs-v4)
