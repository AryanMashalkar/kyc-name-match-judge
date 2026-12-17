---
base_model: Qwen/Qwen3.5-4B
library_name: peft
license: apache-2.0
language: [en, hi]
tags: [lora, kyc, name-matching, india, transliteration, adaption, autoscientist]
---

# KYC name-mismatch judge (Qwen3.5-4B LoRA)

Trained with **AutoScientist by Adaption**.

A small model that compares two Indian person names, as found on two KYC documents, and answers with one decision and one reason as JSON:

```json
{"decision": "NEEDS_PROOF", "reason": "INITIALS"}
```

| Decision | Reasons |
|---|---|
| SAME | EXACT, HONORIFIC, REORDERED, SPELLING_VARIANT, SCRIPT_VARIANT |
| NEEDS_PROOF | INITIALS, MISSING_PART, SURNAME_MISMATCH |
| DIFFERENT | GIVEN_NAME_MISMATCH, MIDDLE_NAME_MISMATCH, INITIAL_CONFLICT |

It handles Latin and Devanagari spellings, honorifics (Shri, Smt, Kum, श्री), reordered parts, initials (with or without dots), lookalike names (Amit/Sumit, Seema/Reema) and common transliteration variants (Laxmi/Lakshmi, Saurav/Sourav).

## Results

The main test set has 440 held-out pairs, 172 of them marked hard (another script, initials or lookalikes). No given name, middle name, surname or lookalike pair in the test set appears in training.

- **Macro-F1** is taken over the three decisions.
- **False-accept** is the share of not-SAME pairs that a method calls SAME, which is the costly error in KYC.

| Method | Macro-F1 | Accuracy | False-accept | Reason acc. | Valid JSON | Hard macro-F1 |
|---|---|---|---|---|---|---|
| Levenshtein + token sort (thresholds tuned on train) | 54.3 | 55.7 | 11.2 | n/a | n/a | 27.3 |
| Qwen3.5-2B base, zero-shot | 43.8 | 45.2 | 0.0 | 14.5 | 78.6 | 54.7 |
| Qwen3.5-2B base, few-shot | 66.5 | 70.9 | 19.2 | 47.5 | 100.0 | 63.5 |
| Qwen3.5-2B LoRA v1 (1,650 rows) | 70.5 | 75.0 | 6.7 | 65.5 | 100.0 | 67.6 |
| Qwen3.5-4B base, few-shot | 75.7 | 80.2 | 5.8 | 75.9 | 100.0 | 68.0 |
| **This model: Qwen3.5-4B LoRA v2 (5,000 rows)** | **96.2** | **96.8** | **0.4** | **96.6** | **100.0** | **92.3** |

Against its own base model given the same examples in the prompt, macro-F1 rises from 75.7 to 96.2 (+20.5 points, +27% relative), and false accepts fall from 5.8% to 0.4%.

The second test set, `test_v2` (440 pairs, initials written with dots or joined, e.g. `K.Venkatesh`), gives these results. v2 was trained with this kind of noise, but on different names; v1 never saw it.

| Model | Macro-F1 | Accuracy | False-accept | Hard macro-F1 |
|---|---|---|---|---|
| Qwen3.5-2B LoRA v1 | 68.5 | 72.7 | 8.3 | 67.8 |
| **This model (v2)** | **95.7** | **96.4** | **1.2** | **92.4** |

All numbers use `evaluate.py`, greedy decoding and no thinking, and were run on CPU in bf16.

## How it was trained

- **Data.** 5,000 synthetic pairs from `make_data_v2.py`, balanced across the 11 reasons. Each pair is built to match a label chosen first, so labels are correct by construction. See the dataset card.
- **Training.** AutoScientist by Adaption ran 3 iterations on Qwen3.5-4B. It chose a LoRA with r=32 and alpha=64 on all attention and MLP projections, 3 epochs, lr 4e-5 with cosine decay, and warmup 0.1. The best iteration's win rate against the base model was 0.63.
- **What changed from v1.** Moving from 2B to 4B, and growing the data 3x with more names, fixed labels and noisier initials, took macro-F1 from 70.5 to 96.2.

## Errors that remain

13 of the 14 errors on the main test set confuse INITIALS (the initial matches, so NEEDS_PROOF) with INITIAL_CONFLICT (it doesn't, so DIFFERENT). There is one false accept: "Seema Lal Reddy" vs "REEMA LAL REDDY" was called SAME as a spelling variant.

## Limitations

- The data is synthetic. Real KYC names include South Indian initial-first names, single-word names, other Indic scripts (Tamil, Telugu, Bengali), OCR noise and spellings not on our lists. Expect lower scores on real data.
- The labels follow one policy, and a bank's own rules may differ, for example on surname changes after marriage.
- Use it to send pairs to a human for review, not to approve an identity by itself.

## Use

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
base = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-4B", dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, "<this repo>").eval()

prompt = POLICY + "\n\nName A: Lakshmi K Reddy\nName B: Laxmi Kumar Reddy"   # POLICY from make_data.py
text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                               add_generation_prompt=True, enable_thinking=False)
x = tok(text, return_tensors="pt")
out = model.generate(**x, max_new_tokens=40, do_sample=False)
print(tok.decode(out[0][x["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Credits

Trained with AutoScientist by Adaption. Base model Qwen3.5-4B by the Qwen team (Apache 2.0).
