---
base_model: Qwen/Qwen3.5-2B
library_name: peft
license: apache-2.0
language: [en, hi]
tags: [lora, kyc, name-matching, india, adaption]
---

# KYC name-mismatch judge (Qwen3.5-2B LoRA)

A small model that compares two Indian person names, as found on KYC documents, and answers with one decision and one reason as JSON:

```json
{"decision": "NEEDS_PROOF", "reason": "INITIALS"}
```

| Decision | Reasons |
|---|---|
| SAME | EXACT, HONORIFIC, REORDERED, SPELLING_VARIANT, SCRIPT_VARIANT |
| NEEDS_PROOF | INITIALS, MISSING_PART, SURNAME_MISMATCH |
| DIFFERENT | GIVEN_NAME_MISMATCH, MIDDLE_NAME_MISMATCH, INITIAL_CONFLICT |

It handles Latin and Devanagari spellings, honorifics (Shri, Smt, Kum, श्री), reordered parts, initials and common transliteration variants (Laxmi/Lakshmi, Saurav/Sourav).

## How it was trained

- Base: `Qwen/Qwen3.5-2B`, LoRA r=16, alpha=32, all attention and MLP projections, 1 epoch, lr 5e-5 cosine.
- Training was run with Adaption's AutoScientist (1 iteration, no augmentation). It reported a win rate of 0.753 against the base model (target 0.70).
- Data: 1,650 synthetic name pairs from `make_data.py`. Labels follow from how each pair is built, so they are exact by construction. Given names, surnames and lookalike pairs used in the test set never appear in training.

## Results (440 held-out test pairs, 172 marked hard)

Macro-F1 is over the three decisions. False-accept rate is the share of not-SAME pairs that the model calls SAME, which is the costly error in KYC.

| Method | Macro-F1 | Accuracy | False-accept | Reason acc. | Valid JSON | Hard macro-F1 |
|---|---|---|---|---|---|---|
| Levenshtein + token sort (tuned on train) | 54.3 | 55.7 | 11.2 | n/a | n/a | 27.3 |
| Qwen3.5-2B base, zero-shot | 43.8 | 45.2 | 0.0 | 14.5 | 78.6 | 54.7 |
| Qwen3.5-2B base, few-shot | 66.5 | 70.9 | 19.2 | 47.5 | 100.0 | 63.5 |
| **This model** | **70.5** | **75.0** | **6.7** | **65.5** | **100.0** | **67.6** |

Scored with `evaluate.py`, greedy decoding, no thinking.

## Limitations

- The data is synthetic. Real KYC names include South Indian initial-first names, single-word names, other Indic scripts (Tamil, Telugu, Bengali), OCR noise and spelling variants not on our list. Expect lower scores on those.
- The commonest errors are DIFFERENT pairs (mostly middle-name mismatches) called NEEDS_PROOF (45 of 120), and NEEDS_PROOF pairs (initials, surname mismatch) called DIFFERENT (40 of 120). Both are on the cautious side. The model calls about 1 in 15 not-SAME pairs SAME.
- Use it to triage pairs for a human, not to approve an identity by itself.

## Use

```python
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
model = PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-2B"), "<this repo>")
```

Use the policy prompt from `make_data.py` (`POLICY`), followed by `Name A: ...` and `Name B: ...`, and `enable_thinking=False` in the chat template.
