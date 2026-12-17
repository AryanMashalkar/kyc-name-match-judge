---
license: cc-by-4.0
language: [en, hi]
task_categories: [text-classification]
tags: [kyc, name-matching, india, synthetic, transliteration]
size_categories: [1K<n<10K]
---

# Indian KYC name-pair judgments (synthetic)

Pairs of Indian person names as they might appear on two KYC documents, each labelled with a decision and a reason. Built for training and testing small models that decide whether two names belong to the same person.

The model trained on it, a Qwen3.5-4B LoRA, was trained with AutoScientist by Adaption. It scores 96.2 macro-F1 on `test.jsonl`.

## Labels

| Decision | Reason | Meaning |
|---|---|---|
| SAME | EXACT | identical ignoring case and punctuation |
| SAME | HONORIFIC | only a title differs (Shri, Smt, Kum, Dr, श्री) |
| SAME | REORDERED | same parts, new order |
| SAME | SPELLING_VARIANT | accepted alternate spelling (Laxmi/Lakshmi) |
| SAME | SCRIPT_VARIANT | same name in Devanagari and Latin |
| NEEDS_PROOF | INITIALS | a part is only a matching initial |
| NEEDS_PROOF | MISSING_PART | a part is absent |
| NEEDS_PROOF | SURNAME_MISMATCH | given name matches, surname differs |
| DIFFERENT | GIVEN_NAME_MISMATCH | different given name, including lookalikes (Amit/Sumit) |
| DIFFERENT | MIDDLE_NAME_MISMATCH | different middle name |
| DIFFERENT | INITIAL_CONFLICT | an initial does not match the full part |

## Files

| File | Rows | Notes |
|---|---|---|
| `train_v2.jsonl` | 5,000 | the training set for the released model |
| `test.jsonl` | 440 | main test set, 172 marked hard |
| `test_v2.jsonl` | 440 | second test set with initials written with dots or joined (`K.Venkatesh`) |
| `train.jsonl` | 1,650 | v1 training set, kept for reference |

Each row has `name_a`, `name_b`, `decision`, `reason`, `hard`, and the full `prompt` and `completion` used for training.

## How it was made

`make_data.py` and `make_data_v2.py` build every pair from lists of given names, middle names and surnames, each with Latin spelling variants and a Devanagari form. A label is chosen first, and the pair is then built to match it, so labels are correct by construction. The classes are balanced (about 455 rows per reason in train).

Test names never appear in training. Given names, surnames, middle names and lookalike pairs are split before any pair is built, and the scripts assert that no test name reaches training.

Fixes in v2: v1 labelled 38 training pairs and 5 test pairs written in two scripts as EXACT. They are now SCRIPT_VARIANT, and v2 never produces that case.

## Limitations

- Synthetic. Real documents add OCR errors, other Indic scripts, single-word names, South Indian naming patterns (initial for father's or village name), and spellings not on these lists.
- Labels follow one policy. A real institution's KYC rules may draw lines differently, for example on SURNAME_MISMATCH after marriage.
- Honorifics are added without regard to gender (for example "Smt" before a male name). That is fine for name matching but is not realistic.
