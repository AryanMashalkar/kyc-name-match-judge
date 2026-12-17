---
base_model: Qwen/Qwen3.5-4B
library_name: peft
license: apache-2.0
language: [en, hi, mr]
pipeline_tag: text-generation
tags: [lora, peft, kyc, name-matching, india, devanagari, transliteration, adaption, autoscientist]
datasets: [AryanM121/indian-kyc-name-pairs]
---

# KYC name-mismatch judge v3 (Qwen3.5-4B LoRA)

Trained with **AutoScientist by Adaption**.

Indian KYC often has to check that the name on one document matches the name on another, for example a PAN card in English and an Aadhaar or voter ID in Hindi or Marathi Devanagari. String similarity fails at this. "सौरव जोशी" and "Sourav Joshi" share no characters, while "Seema" and "Reema" differ by one letter and are two different people.

This model reads two names and answers with one decision and one reason as JSON:

```json
{"decision": "NEEDS_PROOF", "reason": "INITIALS"}
```

| Decision | Reasons |
|---|---|
| SAME | EXACT, HONORIFIC, REORDERED, SPELLING_VARIANT, SCRIPT_VARIANT |
| NEEDS_PROOF | INITIALS, MISSING_PART, SURNAME_MISMATCH |
| DIFFERENT | GIVEN_NAME_MISMATCH, MIDDLE_NAME_MISMATCH, INITIAL_CONFLICT |

NEEDS_PROOF means a human should ask for a supporting document. The model is a triage aid that routes pairs to a reviewer. It does not approve identities on its own.

### Reproduced independently on a free Kaggle T4 ([notebook](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-verify-scores-on-t4))

| Test set | Macro-F1 | Hard F1 | False accept | Valid JSON |
|---|---|---|---|---|
| test_v1 (440) | 97.8 | 95.8 | 0.0% | 100% |
| test_v2 (440) | 97.9 | 97.2 | 1.2% | 100% |
| Cross-script (330) | 94.2 | 94.2 | 2.3% | 100% |

fp16 on a T4, versus bf16 on CPU for the main table, so a few answers differ. All 128 LoRA layers are active. Peak GPU memory is 9.9 GiB, and one KYC check takes about 1.9 s (p50) / 2.0 s (p95) at batch size 1, or about 3 pairs per second batched.

## Where fuzzy matching and the base model fail, and v3 gets it right

These are five real pairs from our held-out test sets, with real outputs. v3's answer is correct in all five (decision and reason). Base 4B is the untrained model given examples in the prompt.

| Name A | Name B | Fuzzy match | Base Qwen3.5-4B | **v3** |
|---|---|---|---|---|
| Seema Lal Reddy | REEMA LAL REDDY | SAME ❌ | SAME ❌ (spelling variant) | **DIFFERENT** (given-name mismatch): one letter, two different people |
| Mansoor Almeida | मंसूर ढिल्लों | DIFFERENT ❌ | SAME ❌ (script variant) | **NEEDS_PROOF** (surname mismatch) |
| Laxmi Tewari | Lakshmi Tiwari | NEEDS_PROOF ❌ | DIFFERENT ❌ | **SAME** (spelling variant) |
| फारूकी बोमन कृष्ण | Boman Krishan Farooqi | DIFFERENT ❌ | DIFFERENT ❌ | **SAME** (reordered, across scripts) |
| Lakshmi K Reddy | Lakshmi Kumar Reddy | SAME ❌ | DIFFERENT ❌ | **NEEDS_PROOF** (initials) |

In the first two rows the base model accepts the wrong person. That is the costly error in KYC. On the cross-script test set, the base model does this for 32.4% of not-SAME pairs; v3 does it for 2.3%.

## Why a small model you can run yourself

KYC names are personal data. India's Digital Personal Data Protection Act, 2023 governs how they are processed, and RBI-regulated entities already work under data-localisation expectations, such as RBI's 2018 directive that payment system data be stored only in India. A 4B model with a 170 MB adapter runs on a single on-premises GPU, or on CPU in a few seconds per pair. Names never have to leave the institution's own infrastructure. That is the deployment this model is built for. (This is design framing, not legal advice.)

## Results

All three test sets are held out by name. No given name, middle name, surname or lookalike pair in any test set appears in any training set, and the build scripts assert this.

- **test_v1** (440 pairs): the original test set.
- **test_v2** (440 pairs): new names, with initials written with dots or joined, as in `K.Venkatesh`.
- **cross-script** (330 pairs): one side always in Devanagari, built from a held-out part of a new name lexicon (Marathi, Punjabi, Bengali, South Indian, Muslim and Parsi names).

The table shows, for each test set, macro-F1 / hard-pair macro-F1 / false-accept rate / valid-JSON rate. Macro-F1 is over the three decisions. False-accept is the share of not-SAME pairs that a method calls SAME, which is the costly error in KYC.

| Method | test_v1 (440) F1 / hard F1 / false-accept / valid JSON | test_v2 (440) F1 / hard F1 / false-accept / valid JSON | cross-script (330) F1 / hard F1 / false-accept / valid JSON |
|---|---|---|---|
| Classical fuzzy (Levenshtein + token sort) | 54.3 / 27.3 / 11.2 / n/a | 54.2 / 27.9 / 13.3 / n/a | 16.4 / 16.4 / 0.0 / n/a |
| Untrained Qwen3.5-4B, few-shot | 75.7 / 68.0 / 5.8 / 100.0 | 72.7 / 65.4 / 7.1 / 100.0 | 43.9 / 43.9 / 32.4 / 100.0 |
| Tuned Qwen3.5-2B v1 | 70.5 / 67.6 / 6.7 / 100.0 | 68.5 / 67.8 / 8.3 / 100.0 | 51.7 / 51.7 / 43.4 / 100.0 |
| Tuned Qwen3.5-4B v2 | 96.2 / 92.3 / 0.4 / 100.0 | 95.7 / 92.4 / 1.2 / 100.0 | 91.7 / 91.7 / 2.3 / 100.0 |
| Tuned Qwen3.5-4B v3 | 98.1 / 96.4 / 0.0 / 100.0 | 97.9 / 97.2 / 1.2 / 100.0 | 94.5 / 94.5 / 2.3 / 100.0 |

**Summary.** v3 is the best model on every test set: 98.1 / 97.9 / 94.5 macro-F1 on test_v1 / test_v2 / cross-script, compared with 96.2 / 95.7 / 91.7 for v2.

The untrained Qwen3.5-4B, given the same examples in the prompt, scores 75.7 / 72.7 / 43.9 on the three sets. Against that base, macro-F1 rises by 22.4 points on test_v1 (+30% relative), 25.2 on test_v2 (+35%) and 50.6 on cross-script (+115%). The cross-script false-accept rate falls from 32.4% to 2.3%. On test_v1, v3 makes no false accepts at all (v2 made one).

All numbers are from `master_table.py` (which uses `evaluate.py`), with greedy decoding and thinking off, run on CPU in bf16. The classical baseline's thresholds are tuned on the training set. It cannot read Devanagari, which is why it collapses on the cross-script slice.

## What changed from v2 to v3

v2 made 14 errors on test_v1. 13 of them confused INITIALS (the initial matches, so NEEDS_PROOF) with INITIAL_CONFLICT (it doesn't, so DIFFERENT), and the one false accept was Seema / Reema. v3 adds 3,100 targeted rows to v2's 5,000:

| Added slice | Rows | Purpose |
|---|---|---|
| Initials contrast twins | 1,459 | The same full name paired once with a matching initial and once with a conflicting one, in Latin and Devanagari, with `K.`, `K. ` and `K` spellings |
| One-letter lookalikes | 482 | Different people one letter apart (Rajan/Ranjan, Gita/Sita, Rohit/Mohit), including across scripts |
| One-letter spellings | 380 | Accepted spellings one letter apart (Anita/Anitha, Pande/Pandey), so a single-letter edit alone does not decide the answer |
| Cross-script | 780 | New names from the cleaned lexicon, one side in Devanagari, across all reasons that can cross scripts |

## Training

| | v1 | v2 | v3 |
|---|---|---|---|
| AutoScientist run ID | `ec972603-10b2-4a3c-8e5e-05117031a542` | `e4fbb281-f47f-4f45-8c9b-b79461b75a8f` | `a4e61e01-ea8d-40e6-ac8b-e1c7e49ff4ed` |
| Adaption dataset ID | `4bf08d80-8fee-4d82-98bc-d51def1df9de` | `b2051ee0-529f-4377-8a42-8b23265e297e` | `53895e0b-20b8-4f62-9bc0-8ddf845b550e` |
| Base model | Qwen3.5-2B | Qwen3.5-4B | Qwen3.5-4B |
| Training rows | 1,650 | 5,000 | 8,100 |
| Iterations run | 1 | 3 | 3 |
| Best win rate vs base | 0.753 | 0.630 | 0.627 |
| LoRA r / alpha / dropout | 16 / 32 / 0 | 32 / 64 / 0 | 32 / 64 / 0.05 |
| Target modules | q,k,v,o,gate,up,down | q,k,v,o,gate,up,down | q,k,v,o,gate,up,down |
| Epochs / LR / schedule | 1 / 5e-5 / cosine | 3 / 4e-5 / cosine, warmup 0.1 | 3 / 5e-5 / cosine, warmup 0.1, weight decay 0.01 |

AutoScientist chose the hyperparameters. The win rate is AutoScientist's own comparison against the untrained base model, and it is not the same thing as the scores above.

## Data cleaning audit

The cross-script names came from Qwen3.5-397B, hosted on Adaption and called through the Adaption API. They were then validated automatically by `make_data_v3.py` (full counts in `cleaning_audit.json`):

| Check | Rows |
|---|---|
| Raw rows from the generator | 526 |
| Wrapped in code fences (stripped, then parsed) | 0 |
| Not valid JSON | 0 |
| Missing or malformed fields | 26 |
| Devanagari field not in Devanagari | 3 |
| Latin field not plain ASCII letters | 2 |
| Latin and Devanagari don't match when transliterated (similarity < 0.7) | 12 |
| Duplicates | 28 |
| Already in our v1/v2 name pools (dropped so test names can't leak) | 238 |
| **Kept** | **217** |
| Rows whose 'variants' field was discarded | 495 |
| Name leaks into test_v1 / test_v2 / cross-script | 0 / 0 / 0 |

We also ran Adaption's Adaptive Data **Invent** with the same request (400 rows asked, 157 returned, about 40 credits, dataset `bcf226d8-2597-4ec7-9dfb-a3953831f5d7`). It was too slow for our timeline, and it needed the same cleaning. 27 of the 157 rows were wrapped in code fences. 66 named people already in our pools. After the format checks above, 68 survived, but several of those were place names given as person names ("Karnataka", "Rajasthan", "Sikkim", "Telangana"). Format checks can't catch that, so this output was not used. The audit is in `cleaning_audit_adaptive_data_invent.json`.

Labels are never taken from a generator. Each pair is built to match a label chosen first, so a generator can only supply names, not decisions. Earlier we piloted Adaption's Adaptive Data rewrite on 200 v1 rows. It wrapped 34 completions in code fences and changed 8 labels, so that output was not used. v2 also fixed 38 v1 rows where a pair written in two scripts had been labelled EXACT; those are now SCRIPT_VARIANT.

## Visual analysis (Adaption Visualize)

<!-- AUTHOR: insert Adaption Visualize screenshots and findings here -->

_Screenshots and notes from Adaption's Visualize view of the training data go here._

## Errors that remain

Across the three test sets (1,210 pairs) v3 makes 33 decision errors:

- **INITIALS vs INITIAL_CONFLICT** is still the largest group, but v3 halved it on test_v1 (6 errors, down from 13). Most remaining cases have a middle-name initial, such as "Fatima L Shah" vs "Fatima Lal Shah", which should be NEEDS_PROOF but is called DIFFERENT. The other direction occurs on cross-script pairs, such as "M Avinash Virk" vs "बसवराज अविनाश वीरक".
- **False accepts** (8 of 1,210 pairs):
  - On test_v2, 3 surnames that share a first letter were called spelling variants (Shah/Sharma, Shah/Singh). This is a side effect of the new one-letter-spelling rows. They teach that a small edit can be the same person, and the model over-applies that to short surnames.
  - On cross-script, the lookalike Varun/तरुण was called SAME 3 times, and 2 different surnames were called SAME (Zaidi/देसाई, Dar/दावर).
  - test_v1 has none.
- One honorific written in lower case ("smt. seema reddy") was read as an initial.

Every prediction is in `preds/` for inspection.

## Limitations

- The data is synthetic. Real documents add OCR errors, scripts other than Devanagari (Tamil, Telugu, Bengali, Gurmukhi), South Indian initial-first conventions and spellings outside our lists.
- The labels follow one written policy (in `make_data.py`), and an institution's own rules may draw lines differently, for example on surname changes after marriage.
- The Devanagari forms in the cross-script lexicon were machine-generated and filtered automatically, not checked by a native speaker.

## How to load it

Load the base model with **`AutoModelForImageTextToText`**. Qwen3.5-4B's checkpoint is `Qwen3_5ForConditionalGeneration`, and the adapter's weights sit under `model.language_model.*`. If you load with `AutoModelForCausalLM`, PEFT only warns about "missing adapter keys" and runs the untrained base model. We checked this: all 128 LoRA layers are dropped.

Verified on 17 Dec 2026 by running this exact code on CPU against the published adapter; the comments are its real outputs.

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel

BASE, ADAPTER = "Qwen/Qwen3.5-4B", "AryanM121/kyc-name-match-judge-qwen3.5-4b"
tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16)   # not AutoModelForCausalLM
model = PeftModel.from_pretrained(base, ADAPTER).eval()
assert any(p.abs().sum() > 0 for n, p in model.named_parameters() if "lora_B" in n), "adapter not applied"

POLICY = """You verify names for Indian KYC. Compare the two names and reply with JSON only: {"decision": D, "reason": R}.
SAME: EXACT (identical ignoring case/punctuation), HONORIFIC (only a title differs), REORDERED (same parts, new order), SPELLING_VARIANT (accepted alternate spelling), SCRIPT_VARIANT (same name in another script).
NEEDS_PROOF: INITIALS (a part is only an initial that matches), MISSING_PART (a part is absent), SURNAME_MISMATCH (given name matches, surname differs).
DIFFERENT: GIVEN_NAME_MISMATCH, MIDDLE_NAME_MISMATCH, INITIAL_CONFLICT (an initial does not match the full part)."""

def judge(a, b):
    text = tok.apply_chat_template([{"role": "user", "content": f"{POLICY}\n\nName A: {a}\nName B: {b}"}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    x = tok(text, return_tensors="pt")
    y = model.generate(**x, max_new_tokens=40, do_sample=False)
    return tok.decode(y[0][x["input_ids"].shape[1]:], skip_special_tokens=True)

print(judge("Laxmi Tewari", "Lakshmi Tiwari"))      # {"decision": "SAME", "reason": "SPELLING_VARIANT"}
print(judge("Seema Lal Reddy", "REEMA LAL REDDY"))  # {"decision": "DIFFERENT", "reason": "GIVEN_NAME_MISMATCH"}
```

To check the scores yourself, open the [Kaggle notebook](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-verify-scores-on-t4) and click Run All on a free T4. To try it locally, run `space/app.py` from the [GitHub repo](https://github.com/AryanMashalkar/kyc-name-match-judge).

## Credits

Trained with AutoScientist by Adaption. Base model Qwen3.5-4B by the Qwen team (Apache 2.0). The adapter, data and code are released under Apache 2.0 (code and model) and CC BY 4.0 (dataset).
