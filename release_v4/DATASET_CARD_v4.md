---
license: apache-2.0
language: [en, hi, mr, ta, te, bn, gu]
task_categories: [text-classification]
tags: [kyc, india, name-matching, cross-script, adaption, autoscientist]
pretty_name: Indian KYC name pairs v4
---
# Indian KYC name pairs, v4

The training set for KYC Name-Mismatch Judge v4, plus a new 150-pair out-of-distribution test. The v3 dataset is unchanged at [AryanM121/indian-kyc-name-pairs](https://huggingface.co/datasets/AryanM121/indian-kyc-name-pairs).

| file | rows | what |
|---|---|---|
| train_v4.jsonl | 10886 | v3's 8,100 rows + 2786 new rows |
| test_ood_india.jsonl | 150 | fresh names, 5 buckets x 30, 50 per decision |
| test.jsonl, test_v2.jsonl, test_xscript.jsonl | 440, 440, 330 | the v3 held-out sets, unchanged |

Decisions in train_v4: {'NEEDS_PROOF': 3501, 'DIFFERENT': 3299, 'SAME': 4086}.

## What v4 adds
- **Near-identical surname twins** (`NEEDS_PROOF / SURNAME_MISMATCH`), e.g. Patel/Patil, Mehta/Mehra, Gupta/Gupte, Nair/Naik. Pairs at most 2 edits apart with this label went from 0 in v3 to 226 in v4. Surnames that appear in any test set (including Shah, Sharma, Singh) were excluded, so the v3 Shah/Sharma errors stay a real generalisation test.
- Accepted surname spellings, lowercase honorifics (`smt.`, `shri`, `dr.`), relation prefixes (`S/O`, `W/O`, `D/O`, `C/O`; treated like a title when the rest of the name is identical), PAN/Aadhaar OCR noise (0/O, 1/I/l, spacing).
- Middle-initial and South Indian initial-first twins (`INITIALS` vs `INITIAL_CONFLICT`).
- Pairs in **five Indian scripts**: Devanagari, Tamil, Telugu, Bengali, Gujarati. Converted deterministically from Devanagari with `indic_transliteration`; every character is asserted to be in the target Unicode block.

## Leakage
Normalised full-name overlap of train_v4 with each test set: {"train_v4_vs_test_v1": 0, "train_v4_vs_test_v2": 0, "train_v4_vs_cross_script": 0, "train_v4_vs_ood": 0, "pairs_train_v4_in_ood": 0}.

## Build
`python make_data_v4.py` (seeded; needs make_data.py and make_data_v2.py). Labels are set by construction. Audit: `build_audit.json`, `near_identical_audit_v4.json`.
