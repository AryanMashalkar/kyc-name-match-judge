---
license: apache-2.0
language: [en, hi, ta, te, bn, gu]
tags: [kyc, name-matching, india, transliteration]
---
# Indian KYC name pairs v6

- `train_v6.jsonl`: 18,999 rows = train_v5 (15,576) + 3,423 cross-script minimal pairs from the AI4Bharat Aksharantar train split
  (CC-BY 4.0) in Hindi, Tamil, Telugu, Bengali and Gujarati. Built by `make_data_v6.py`; spelling-variant rules in `name_variants_v6.py`.
- `test_akblind.jsonl`: **Aksharantar-blind-200**, frozen before any v6 data existed (`make_test_akblind.py`), from the Aksharantar valid and test
  splits. 100 SAME + 100 DIFFERENT ({'same': 100, 'consonant': 35, 'gender_suffix': 35, 'final_vowel': 30}), 40 per script, 300 unique names, each used once.
  Normalized token overlap with all earlier data: 0. sha256 `e90c1ce3aaefeccb688bfc40048daacdfed28b3e09a1ade305b78d7e25bd5a23`.
  Names were kept only if they are in swami93/indian-names-1.5M, attested in Aksharantar, not a common English word, and judged a real
  Indian personal name by Qwen3.5-397B (`name_vet_397b.json`).
- `test_realspell.jsonl`: Aksharantar-230 (diagnostic; its 80 DIFFERENT rows come from only 12 unique name pairs).
- `test_docformat.jsonl`: frozen 180-pair document-format test (sha256 `b23264e3…`). Also test_v1, test_v2, cross-script, OOD India.
