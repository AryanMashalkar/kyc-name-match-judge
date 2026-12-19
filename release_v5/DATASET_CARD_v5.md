---
license: apache-2.0
language: [en, hi, ta, te, bn, gu]
tags: [kyc, name-matching, india, transliteration, synthetic]
---
# Indian KYC name pairs v5

- `train_v5.jsonl`: 15,576 rows = train_v4 (10,886) + 4,690 new rows (2,158 one-letter given-name lookalikes under document
  noise, 2,036 same-noise SAME contrasts, 496 noisy surname lookalikes). Built by `make_data_v5.py`.
- `test_docformat.jsonl`: a **frozen** 180-pair document-format test (PAN capitals, passport "SURNAME, GIVEN", the Aadhaar
  regional-script line, bank-form titles and initials, married-name changes), built by `make_test_docformat.py` **before**
  any v5 data existed. sha256 `b23264e3ddbde7e9d81f75113aba0f42df4fd5eb4861a9c26aec287b509423e4`.
- Token overlap between the new training rows and all five test sets: 0 (`build_audit_v5.json`).
- All names are synthetic; the document formats are real ones. Also included: test_v1, test_v2, cross-script and OOD India sets.
- `test_realspell.jsonl`: 230 pairs of **real spellings** in Hindi, Tamil, Telugu, Bengali and Gujarati, from the test split of
  [AI4Bharat Aksharantar](https://huggingface.co/datasets/ai4bharat/Aksharantar) (source AK-NEI, manually transliterated Indian
  named entities, CC-BY 4.0). SAME = a native-script name and its human romanization; DIFFERENT = a native-script name and the
  romanization of a different real name one letter away. Built by `make_test_realspell.py` after v5 was trained; v5 never saw it.
  Attribution: Madhani et al., "Aksharantar: Open Indic-language Transliteration datasets and models", AI4Bharat.
