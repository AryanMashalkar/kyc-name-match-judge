# KYC name-mismatch judge v6 (Qwen3.5-4B LoRA)

Trained with **AutoScientist by Adaption**. **v6 is the current release.** It fixes v5's main weakness, cross-script names one letter apart (Kumar vs कुमारी, Rana vs Rane): on a frozen blind test of 200 real Aksharantar names it accepts 5 of 100 different names, where v5 accepted 42 and Qwen3.5-397B with reasoning accepted 40. It runs on one GPU, or on a CPU as GGUF, and answers in about 19 tokens.

**v6 links:** [model on Hugging Face](https://huggingface.co/AryanM121/kyc-name-match-judge-qwen3.5-4b-v6) · [model on Kaggle](https://www.kaggle.com/models/aryanmashalkar/kyc-name-match-judge-v6) · [dataset (HF)](https://huggingface.co/datasets/AryanM121/indian-kyc-name-pairs-v6) · [dataset (Kaggle)](https://www.kaggle.com/datasets/aryanmashalkar/indian-kyc-name-pairs-v6) · [GGUF Q8_0](https://huggingface.co/AryanM121/kyc-name-match-judge-qwen3.5-4b-v6-GGUF) · [Kaggle T4 notebook](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-v6-verify)

**v5 links:** [model on Hugging Face](https://huggingface.co/AryanM121/kyc-name-match-judge-qwen3.5-4b-v5) · [model on Kaggle](https://www.kaggle.com/models/aryanmashalkar/kyc-name-match-judge-v5) · [dataset (HF)](https://huggingface.co/datasets/AryanM121/indian-kyc-name-pairs-v5) · [dataset (Kaggle)](https://www.kaggle.com/datasets/aryanmashalkar/indian-kyc-name-pairs-v5) · [GGUF](https://huggingface.co/AryanM121/kyc-name-match-judge-qwen3.5-4b-GGUF) · [9B v4](https://huggingface.co/AryanM121/kyc-name-match-judge-qwen3.5-9b-v4) · [Kaggle T4 notebook](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-v5-verify)

**[Open the evidence page](https://aryanmashalkar.github.io/kyc-name-match-judge/)**: every test pair, every model's answer, filters for errors and disagreements, and 95% intervals.

![v6 benchmark: false accepts on the four hardest sets](assets/benchmark_v6.png)

## v6 results (macro-F1 / false-accept %, intervals in [`release_v6/stats_v6.json`](release_v6/stats_v6.json))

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

### Kaggle T4 check (one executed notebook: [kyc-name-match-judge-v6-verify](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-v6-verify))

| Model | test_v1 | test_v2 | cross-script | OOD | docformat | Aksharantar-230 (acc / FA) | Blind-200 (acc / FA) | VRAM |
|---|---|---|---|---|---|---|---|---|
| **v6 4B fp16** | 100.0/0.0 | 99.1/0.0 | 98.8/0.0 | 94.1/3.0 | 100.0/0.0 | 95.7% / 8 of 80 | 94.0% / 5 of 100 | 10.1 GB |
| v6 4B NF4 | 99.7/0.0 | 98.7/0.0 | 97.9/0.5 | 95.4/4.0 | 99.4/0.0 | 96.5% / 4 of 80 | 93.0% / 5 of 100 | 4.7 GB |
| v5 4B fp16 | 99.2/0.0 | 99.8/0.0 | 98.2/1.4 | 88.7/15.0 | 98.3/1.7 | 82.6% / 36 of 80 | 76.5% / 41 of 100 | 10.1 GB |

v6 fp16 on the T4 matches the GGUF Q8_0 scores above on every set. Per-pair answers: `release_v6/t4_preds_*.jsonl`.

### Cost and deployment

| | Qwen3.5-397B (hosted, reasoning) | v6 4B fp16 | v6 GGUF Q8_0 |
|---|---|---|---|
| Aksharantar-blind-200 accuracy | 73.5% | 94.0% (T4) | 94.0% |
| Median output tokens per pair | 2,148 | about 19 | about 19 |
| Pairs with no answer | 99 of 860 (4 sets, after a 16k-token retry: 13 on blind-200) | 0 | 0 |
| Memory | multi-GPU server | about 10 GB VRAM (T4) | 4.5 GB file, runs on CPU |
| Customer names leave the bank | yes (API call) | no | no |

Optional guards in `strict_mode.py`, measured on v5: the cross-script guard (`xscript_guard`) cut Aksharantar false accepts from 46.2% to 21.2% (230) and 42.0% to 17.0% (blind-200); on v6 it cuts them from 10.0% to 3.8% (230) and from 5 to 3 of 100 (blind-200). Symmetry (v6, Q8_0): swapping Name A and Name B changed 2 of 180 document-format answers (v5: 6); v6 already has 0 false accepts there, so the symmetry guard (disagree -> NEEDS_PROOF) only costs F1 (100.0 -> 98.9). judge(A, A) returns SAME for 60 of 60 names in 6 scripts.

v6 is 0.7 F1 below v5 on test_v2 (99.1 vs 99.8, both as Q8_0, p = 0.25): it rejected 4 Latin spelling variants (Prakash/Prakas, Sourabh/Sourav), all safe-side, 0 false accepts. That missed our own gate (within 0.5 F1 on every set) by 0.2; we shipped v6 because it cuts blind false accepts from 42% to 5%.

### Run it with Ollama (GGUF Q8_0)
```
FROM ./kyc-name-match-judge-v6-Q8_0.gguf
PARAMETER temperature 0
PARAMETER num_predict 64
```
`ollama create kyc-judge -f Modelfile`, then call `/api/chat` with `"think": false` and the policy prompt from the dataset's `prompt` field. Verified with Ollama on the v5 Q8_0 file (same architecture; 6 of 6 sample pairs right). The file is on [Hugging Face](https://huggingface.co/AryanM121/kyc-name-match-judge-qwen3.5-4b-v6-GGUF).

### What v6 changed
v5 accepted many cross-script names one letter apart. v6 adds 3,423 cross-script minimal pairs from the AI4Bharat Aksharantar train split:
gender suffixes (Kumar/Kumari), final vowels (Rana/Rane), single consonants (Alam/Azam), plus SAME script and spelling variants so the
model learns where the boundary is. AutoScientist run `f8868b6a-738b-4901-a5ba-5679773191ed`: 3 iterations, best win rate 0.6243,
LoRA r64 / alpha 128, 3 epochs, lr 2e-4. The blind test it is judged on was frozen first ([`make_test_akblind.py`](make_test_akblind.py), sha256 `e90c1ce3…`).

### Credits for v6 data
AI4Bharat **Aksharantar** (CC-BY 4.0) supplied the real native-script names and romanizations for the v6 training pairs (train split) and both Aksharantar tests (valid and test splits). swami93/indian-names-1.5M (MIT) supplied the first-name list.

<details>
<summary><b>v5 release (previous version): results, frozen document-format test, real-spelling check</b></summary>

## v5 results (macro-F1 / false-accept %, with 95% intervals in [`release_v5/stats_ci_v5.json`](release_v5/stats_ci_v5.json))

| Test set | Fuzzy | Untrained 4B | Qwen3.5-397B, reasoning | v4 4B | **v5 4B** |
|---|---|---|---|---|---|
| test_v1 (440) | 54.3 / 11.2 | 75.7 / 5.8 | not run | 98.4 / 0.0 | **99.2 / 0.0** |
| test_v2 (440, harder) | 54.2 / 13.3 | 72.7 / 7.1 | not run | 99.5 / 0.0 | **99.8 / 0.0** |
| cross-script (330) | 16.4 / 0.0 | 43.9 / 32.4 | 96.1 / 0.5 | 97.9 / 0.9 | **98.2** / 1.4 |
| OOD India (150) | 45.7 / 21.0 | not run | 85.9 / 14.0 | 78.6 / 27.0 | **88.7** / 15.0 |
| **Document formats (180, frozen)** | 45.0 / 30.0 | not run | 97.8 / 2.5 | 92.2 / 11.7 | **98.3 / 1.7** |

Paired tests (exact McNemar, bootstrap CI on the F1 difference):
- **v5 vs v4:** OOD +10.1 F1 [4.6, 16.1], p = 0.004; document formats +6.1 [1.6, 10.8], p = 0.013; the other three sets are a tie at the top.
- **v5 vs Qwen3.5-397B:** cross-script +2.1 [0.0, 4.1], p = 0.002; OOD +2.8 [-3.5, 8.9], p = 0.41; document formats +0.5 [-1.2, 2.4], p = 1.0. In short: a tie on the two hardest sets, better on cross-script.
- **v5 vs untrained 4B / fuzzy:** p < 1e-20 on every set where both ran.

How these were measured: v4 and v5 on CPU (fp32) from saved per-pair answers in [`release_v5/`](release_v5) and [`release_v4/`](release_v4). The 397B ([`frontier_baseline.py`](frontier_baseline.py)) used the same policy and few-shot prompt as the untrained-4B baseline, with its default reasoning: median 1,634 tokens per pair on document formats and 2,322 on OOD. Pairs that used up a 4,000-token cap without answering were asked again with 16,000; any still without an answer count as wrong (about 7% of cross-script). The 397B was not run on test_v1/test_v2 because the hosted model returns about 5 answers a minute.

### The frozen document-format test
[`make_test_docformat.py`](make_test_docformat.py) builds 180 pairs written the way Indian KYC documents print names: PAN in capitals, passport `SURNAME, GIVEN`, the Aadhaar regional-script line, bank forms with titles and initials, married-name changes, middle-name and initial conflicts, and one-letter lookalikes. It was **built and hashed before any v5 training data existed** (sha256 `b23264e3…`, [`data/v5/test_docformat_meta.json`](data/v5/test_docformat_meta.json)). Names are synthetic and never appear in any training data; the formats are real.

### What v5 changed
v4 lost points on one thing: one-letter given-name lookalikes (Tejas/Tejal, Ankit/Ankita) accepted as spelling variants, especially behind titles, relation tags, OCR noise or another script. It got 7 of 20 such pairs on the document-format test. [`make_data_v5.py`](make_data_v5.py) adds 4,690 rows: 2,158 lookalikes under that noise, 2,036 SAME rows with the same noise (so the model learns that noise is not the signal), and 496 noisy surname lookalikes. Token overlap with all five test sets: 0 ([`data/v5/build_audit_v5.json`](data/v5/build_audit_v5.json)). v5 gets 18 of 20 on those lookalike pairs (the 397B also gets 18).

AutoScientist run `bb1caa44-20f0-47ea-a22f-4626de99d6af` on 15,576 rows: 3 iterations, best win rate 0.640, LoRA r64 / alpha 128 / dropout 0.05, 2 epochs, peak learning rate 2e-4 (all chosen by AutoScientist).

### Real spellings, not synthetic ones (a known weakness)
To check v5 on spellings real people use, [`make_test_realspell.py`](make_test_realspell.py) takes real names and their real romanizations from AI4Bharat Aksharantar (test split, CC licensed) in Hindi, Tamil, Telugu, Bengali and Gujarati: 230 pairs, 46 per script. SAME = a name in its script vs its real romanization; DIFFERENT = the same native name vs the romanization of a different real name one letter away (pure spelling variants such as Sekhar/Shekhar are excluded). Built after v5 was trained; token overlap with v5 training data is 0.

| | Accuracy | Different names accepted | Real matches not accepted |
|---|---|---|---|
| Fuzzy matching | 34.8% | 0 of 80 | 150 of 150 |
| **v5 4B** | **81.7%** | **37 of 80 (46%)** | 2 of 150 (1.3%) |

v5 is reliable on real matches across scripts, but it still accepts many **cross-script names that differ only by a gender suffix or final vowel** (Kumar vs कुमारी, Maheshwar vs Maheshwari, Rana vs Rane, Alam vs Azam). For those a human must check, or use the high-security mode below, which routes every cross-script pair to review. Per-pair answers: [`release_v5/preds_v5_realspell.jsonl`](release_v5/preds_v5_realspell.jsonl).

### Model family and formats
- **v5 4B LoRA** (release). **v4 4B LoRA** (previous release, published). **v4 9B LoRA**: run `8e858177-b563-44e9-80e1-08d13e5ac9be`, 1 iteration, win rate 0.524.
- **GGUF for llama.cpp / Ollama:** v5 merged and exported as Q4_K_M (2.7 GB) and Q8_0 (4.5 GB). v4 Q4_K_M lost 4 to 5 F1 points on the hard sets (document formats 87.9, OOD 73.9, cross-script 96.9), so Q8_0 is the recommended file. v5 Q8_0 measured through llama.cpp: document formats 98.3 / 1.7 (same as fp32), OOD 87.4 / 16.0. v5 Q4_K_M was not scored.

Load the LoRA with `AutoModelForImageTextToText` (AutoModelForCausalLM silently drops all 128 LoRA layers on Qwen3.5; see below).


</details>

<details>
<summary><b>v4 release (previous version): results, the Visualize loop, high-security mode</b></summary>

## Results (macro-F1 / false-accept %, Kaggle T4, every number from one executed notebook)

| Test set | Classical fuzzy | Untrained 4B (few-shot) | v3 fp16 | v4 fp16 | v4 4-bit NF4 |
|---|---|---|---|---|---|
| test_v1 (440) | 54.3 / 11.2 | 75.7 / 5.8 | 97.8 / 0.0 | **98.4 / 0.0** | 95.7 / 0.0 |
| test_v2 (440, harder) | 54.2 / 13.3 | 72.7 / 7.1 | 97.9 / 1.2 | **99.5 / 0.0** | 97.9 / 0.0 |
| cross-script (330) | 16.4 / 0.0 | 43.9 / 32.4 | 94.2 / 2.3 | **97.6 / 0.9** | 96.0 / 0.5 |
| OOD India (150, new) | 45.7 / 21.0 | not run | 70.0 / 29.0 | **78.6 / 27.0** | 78.0 / 26.0 |

Valid JSON is 100% for every row. Peak GPU memory is 9.91 GiB in fp16 and **4.57 GiB in 4-bit**. The fuzzy and untrained-4B numbers come from our earlier CPU evaluation runs ([GitHub](https://github.com/AryanMashalkar/kyc-name-match-judge)). Notebook: [kyc-name-match-judge-v4-verify](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-v4-verify).

**OOD India by bucket (macro-F1, v3 → v4):** adversarial lookalikes 37.6 → **72.5**, relation prefixes + lowercase titles 54.9 → **67.5**, OCR noise 54.9 → **64.9**, South Indian initials 100.0 → 100.0, multi-script 86.1 → 82.2 (lower in fp16; 89.8 in 4-bit).

## The loop that produced v4
1. **Adaption Visualize** on v3's training data pointed us at near-identical name traps. Our follow-up audit (`near_identical_audit.py`) then counted 744 near-identical `SAME / SPELLING_VARIANT` pairs and **0** near-identical `NEEDS_PROOF / SURNAME_MISMATCH` pairs. That explains v3's Shah/Sharma errors on test_v2.
2. v4 data adds **226** near-identical surname traps (Patel/Patil, Mehta/Mehra, Gupta/Gupte and more), keeping Shah, Sharma and Singh out of training so the test stays honest. It also adds lowercase honorifics, S/O-W/O-D/O prefixes, PAN/Aadhaar OCR noise, South Indian initial-first twins, and pairs in Tamil, Telugu, Bengali and Gujarati. Every non-Latin row is converted deterministically and checked against its Unicode block.
3. **AutoScientist** retrained on it. On test_v2, false-accepts went from 1.2% to **0.0%** and macro-F1 from 97.9 to **99.5**.

Leakage: normalized full-name overlap of train_v4 with every test set is 0, 0, 0, 0.


## Side by side: the same 12 hard pairs, v3 vs v4

These are the 12 pairs from the v3 showcase, rerun with v4 (`release_v4/preds_v4_showcase12.jsonl`; the v4 column was run on CPU in bf16). v4 gets 10 of 12 right, the same count as v3, but with different misses. It **fixes the Shah / Sharma surname false accept** that v3 got wrong (Tushar Baburao Shah vs Tushar Baburao Sharma, now NEEDS_PROOF). Its new miss is the safe kind: it sends a genuine spelling variant (Sumit Kumar Tewari / Tiwari) to review instead of accepting it. The cross-script lookalike Varun / तरुण is still a false accept, so both versions miss it.

| Name A | Name B | Truth | Fuzzy | Base 4B | v3 | **Tuned v4** |
|---|---|---|---|---|---|---|
| बसवराज साराभाई | Basavaraj Sarabhai | SAME / SCRIPT_VARIANT | ❌ DIFFERENT | ✅ SAME | ✅ SAME | ✅ SAME / SCRIPT_VARIANT |
| सविता व्यास | Savita Sarabhai | NEEDS_PROOF / SURNAME_MISMATCH | ❌ DIFFERENT | ❌ DIFFERENT | ✅ NEEDS_PROOF | ✅ NEEDS_PROOF / SURNAME_MISMATCH |
| श्री. बोमन व्यास | Boman Vyas | SAME / HONORIFIC | ❌ DIFFERENT | ✅ SAME | ✅ SAME | ✅ SAME / HONORIFIC |
| मंजुनाथ रतन सैनी | T Ratan Saini | DIFFERENT / INITIAL_CONFLICT | ✅ DIFFERENT | ❌ NEEDS_PROOF | ✅ DIFFERENT | ✅ DIFFERENT / INITIAL_CONFLICT |
| Amit Lal Joshi | amit l. joshi | NEEDS_PROOF / INITIALS | ❌ SAME | ❌ SAME | ✅ NEEDS_PROOF | ✅ NEEDS_PROOF / INITIALS |
| Lakshmi G. Sharma | Lakshmi Baburao Sharma | DIFFERENT / INITIAL_CONFLICT | ❌ NEEDS_PROOF | ❌ NEEDS_PROOF | ✅ DIFFERENT | ✅ DIFFERENT / INITIAL_CONFLICT |
| Seema Lal Reddy | REEMA LAL REDDY | DIFFERENT / GIVEN_NAME_MISMATCH | ❌ SAME | ❌ SAME | ✅ DIFFERENT | ✅ DIFFERENT / GIVEN_NAME_MISMATCH |
| Sumit Kumar Tewari | Sumit Kumar Tiwari | SAME / SPELLING_VARIANT | ✅ SAME | ❌ DIFFERENT | ✅ SAME | ❌ NEEDS_PROOF / SURNAME_MISMATCH |
| तिवारी संगीता कुमार | Sangeeta Kumar Tiwari | SAME / REORDERED | ❌ DIFFERENT | ❌ DIFFERENT | ✅ SAME | ✅ SAME / REORDERED |
| Amit Kumar Kamble | Amit Baburao Kamble | DIFFERENT / MIDDLE_NAME_MISMATCH | ✅ DIFFERENT | ❌ SAME | ✅ DIFFERENT | ✅ DIFFERENT / MIDDLE_NAME_MISMATCH |
| Tushar Baburao Shah | Tushar Baburao Sharma | NEEDS_PROOF / SURNAME_MISMATCH | ❌ SAME | ❌ DIFFERENT | ❌ SAME | ✅ NEEDS_PROOF / SURNAME_MISMATCH |
| VARUN KRISHAN SOLANKI | तरुण कृष्ण सोलंकी | DIFFERENT / GIVEN_NAME_MISMATCH | ✅ DIFFERENT | ❌ SAME | ❌ SAME | ❌ SAME / SCRIPT_VARIANT |

## Adaption Visualize on the v4 data

Visualize works on a 5,000-row sample of the 10,886-row `train_v4`, so its counts are smaller than the full-file audit.

![Rows by writing script and decision](assets/visualize_v4_scripts.jpg)

In the sample, Latin script has 3,132 rows and Devanagari 1,365. Tamil, Telugu, Bengali and Gujarati have 113 to 142 rows each, with NEEDS_PROOF the largest decision in each of those four scripts.

![Near-identical surname traps](assets/visualize_v4_surnames.jpg)

v3's data had **0** near-identical `NEEDS_PROOF / SURNAME_MISMATCH` pairs. In the v4 sample, Visualize finds **137** such pairs at 1 to 3 characters apart (for example nandini gupta / nandini gupte and BHAVESH GOPAL JANI / BHAVESH GOPAL JAIN). Our full-file audit counts 226 at up to 2 edits. All of them are Latin, because a name in two different scripts is never a few characters apart.


## Optional high-security mode (no retraining)

Most of v4's remaining OOD false-accepts are Latin lookalikes such as Tejas/Tejal that it calls `SAME / SPELLING_VARIANT`. A bank that prefers more manual review over any false accept can send every Latin `SPELLING_VARIANT` to a reviewer (`strict_mode.py`, measured on the saved v4 predictions):

| Test set | Default macro-F1 / false-accept % | Strict mode |
|---|---|---|
| test_v1 | 98.4 / 0.0 | 90.4 / 0.0 |
| test_v2 | 99.5 / 0.0 | 91.3 / 0.0 |
| OOD India | 78.6 / 27.0 | 67.6 / **10.0** |

Strict mode cuts OOD false-accepts from 27% to 10%. The cost is that about 1 in 5 genuine SAME pairs goes to a human, which lowers macro-F1. The default stays the published setting. Strict mode is a deployment choice, not a different model.


---

</details>

<details>
<summary><b>v3 release (previous version): full write-up, click to expand</b></summary>



Trained with **AutoScientist by Adaption**.

![Benchmark: macro-F1 and false-accept rate](assets/benchmark_hero.png)

![Macro--F1](https://img.shields.io/badge/Macro--F1-98.1%25-338ced) ![Cross--script F1](https://img.shields.io/badge/Cross--script%20F1-94.5%25-338ced) ![False accept test_v1](https://img.shields.io/badge/False%20accept%20test_v1-0.0%25-00a888) ![Valid JSON](https://img.shields.io/badge/Valid%20JSON-100%25-00a888) ![On--prem](https://img.shields.io/badge/On--prem-1×T4%209.91%20GiB%20fp16%20/%204.57%20GiB%204--bit-9887ef) ![License](https://img.shields.io/badge/License-Apache%202.0-555555) [![HF](https://img.shields.io/badge/Hugging%20Face-model-ffcc4d)](https://huggingface.co/AryanM121/kyc-name-match-judge-qwen3.5-4b) [![Kaggle](https://img.shields.io/badge/Kaggle-model-20beff)](https://www.kaggle.com/models/aryanmashalkar/kyc-name-match-judge) [![Notebook](https://img.shields.io/badge/Kaggle-T4%20notebook-20beff)](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-verify-scores-on-t4)

**Links:** [Model on Hugging Face](https://huggingface.co/AryanM121/kyc-name-match-judge-qwen3.5-4b) · [Dataset on Hugging Face](https://huggingface.co/datasets/AryanM121/indian-kyc-name-pairs) · [Model on Kaggle](https://www.kaggle.com/models/aryanmashalkar/kyc-name-match-judge) · [Dataset on Kaggle](https://www.kaggle.com/datasets/aryanmashalkar/indian-kyc-name-pairs) · [Executed Kaggle T4 notebook](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-verify-scores-on-t4) · [GitHub](https://github.com/AryanMashalkar/kyc-name-match-judge)

> **In 15 seconds.** Indian banks must check that the name on a PAN card ("Laxmi Tewari") matches the Aadhaar ("लक्ष्मी तिवारी") and the account form ("Lakshmi Tiwari"). Fuzzy matching can't read Devanagari, and a general LLM API means sending customer names abroad. This is a 4B open model with a 170 MB adapter, trained with Adaption's AutoScientist. It runs inside the bank's own network on one free-tier T4: **9.91 GiB of GPU memory in fp16, or 4.57 GiB in 4-bit**. It reaches **98.1 / 97.9 / 94.5 macro-F1** on three held-out test sets, and cuts cross-script false accepts from **32.4% to 2.3%**.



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

## Master comparison

FAR = false-accept rate, the share of not-SAME pairs called SAME. That is the costly error in KYC. The CPU rows are the reference evaluation. The Kaggle rows were rerun independently in the [public notebook](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-verify-scores-on-t4) on a Tesla T4, where fp16 and NF4 change a handful of answers.

| Method | Run on | test_v1 F1 / FAR | test_v2 F1 / FAR | Cross-script F1 / FAR | Valid JSON | Peak VRAM | Latency, 1 pair |
|---|---|---|---|---|---|---|---|
| Classical fuzzy | CPU, bf16 | 54.3 / 11.2% | 54.2 / 13.3% | 16.4 / 0.0% | n/a | n/a | n/a |
| Untrained Qwen3.5-4B (few-shot) | CPU, bf16 | 75.7 / 5.8% | 72.7 / 7.1% | 43.9 / 32.4% | 100% | n/a | n/a |
| Tuned 2B v1 | CPU, bf16 | 70.5 / 6.7% | 68.5 / 8.3% | 51.7 / 43.4% | 100% | n/a | n/a |
| Tuned 4B v2 | CPU, bf16 | 96.2 / 0.4% | 95.7 / 1.2% | 91.7 / 2.3% | 100% | n/a | n/a |
| **Tuned 4B v3** | CPU, bf16 | **98.1 / 0.0%** | **97.9 / 1.2%** | **94.5 / 2.3%** | 100% | n/a | n/a |
| Tuned 4B v3 | [Kaggle T4](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-verify-scores-on-t4), fp16 | 97.8 / 0.0% | 97.9 / 1.2% | 94.2 / 2.3% | 100% | 9.91 GiB | 1806 ms (p50) |
| Tuned 4B v3, **4-bit NF4** | [Kaggle T4](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-verify-scores-on-t4), NF4 + fp16 compute | 93.6 / 0.0% | 94.0 / 1.7% | 89.5 / 1.8% | 100% | 4.57 GiB | 2479 ms (p50) |

Throughput at batch size 8 on the T4: 2.48 pairs/s in fp16 and 1.81 pairs/s in 4-bit NF4. p95 latency for one pair: 1924 ms in fp16 and 2666 ms in NF4.

**The 4-bit trade-off, measured.** NF4 halves GPU memory (9.91 → 4.57 GiB) but costs about 4 macro-F1 points. Almost all of the extra errors are INITIALS pairs called INITIAL_CONFLICT, which turns NEEDS_PROOF into DIFFERENT. That is the safe direction for KYC: the customer is sent to manual review, not wrongly accepted. False accepts stay at or below fp16 on two of the three sets. Our recommendation is fp16/bf16 on a 16 GB GPU, with NF4 for constrained hardware. All 128 LoRA layers are attached in both modes (asserted in the notebook).

![AutoScientist progression and on-prem efficiency](assets/ablation_and_efficiency.png)

> **Critical catch: Qwen3.5-4B silently drops all 128 LoRA layers under `AutoModelForCausalLM`.** The checkpoint is `Qwen3_5ForConditionalGeneration` (vision-language), so the adapter's weights live under `model.language_model.layers.*`. Loaded with `AutoModelForCausalLM`, PEFT only prints a "missing adapter keys" warning and you are silently evaluating the untrained base model. Our scripts, demo app and notebook load with `AutoModelForImageTextToText` and refuse to run unless the adapter is attached:
> ```python
> model = PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.float16), ADAPTER)
> assert sum(n.endswith("lora_A.default") for n, _ in model.named_modules()) == 128, "adapter not applied"
> ```

## Side by side (v3): 12 hard KYC pairs (10 wins, 2 honest failures)

Every cell is a recorded output from our evaluation runs. `showcase_v3.py` picks the rows, and the [notebook](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-verify-scores-on-t4) regenerates the v3 column live. The last two rows are real v3 failures, kept in on purpose.

| Name A | Name B | Truth | Fuzzy | Base 4B | **Tuned v3** |
|---|---|---|---|---|---|
| बसवराज साराभाई | Basavaraj Sarabhai | SAME / SCRIPT_VARIANT | ❌ DIFFERENT | ✅ SAME | ✅ SAME / SCRIPT_VARIANT |
| सविता व्यास | Savita Sarabhai | NEEDS_PROOF / SURNAME_MISMATCH | ❌ DIFFERENT | ❌ DIFFERENT | ✅ NEEDS_PROOF / SURNAME_MISMATCH |
| श्री. बोमन व्यास | Boman Vyas | SAME / HONORIFIC | ❌ DIFFERENT | ✅ SAME | ✅ SAME / HONORIFIC |
| मंजुनाथ रतन सैनी | T Ratan Saini | DIFFERENT / INITIAL_CONFLICT | ✅ DIFFERENT | ❌ NEEDS_PROOF | ✅ DIFFERENT / INITIAL_CONFLICT |
| Amit Lal Joshi | amit l. joshi | NEEDS_PROOF / INITIALS | ❌ SAME | ❌ SAME | ✅ NEEDS_PROOF / INITIALS |
| Lakshmi G. Sharma | Lakshmi Baburao Sharma | DIFFERENT / INITIAL_CONFLICT | ❌ NEEDS_PROOF | ❌ NEEDS_PROOF | ✅ DIFFERENT / INITIAL_CONFLICT |
| Seema Lal Reddy | REEMA LAL REDDY | DIFFERENT / GIVEN_NAME_MISMATCH | ❌ SAME | ❌ SAME | ✅ DIFFERENT / GIVEN_NAME_MISMATCH |
| Sumit Kumar Tewari | Sumit Kumar Tiwari | SAME / SPELLING_VARIANT | ✅ SAME | ❌ DIFFERENT | ✅ SAME / SPELLING_VARIANT |
| तिवारी संगीता कुमार | Sangeeta Kumar Tiwari | SAME / REORDERED | ❌ DIFFERENT | ❌ DIFFERENT | ✅ SAME / REORDERED |
| Amit Kumar Kamble | Amit Baburao Kamble | DIFFERENT / MIDDLE_NAME_MISMATCH | ✅ DIFFERENT | ❌ SAME | ✅ DIFFERENT / MIDDLE_NAME_MISMATCH |
| Tushar Baburao Shah | Tushar Baburao Sharma | NEEDS_PROOF / SURNAME_MISMATCH | ❌ SAME | ❌ DIFFERENT | ❌ SAME / SPELLING_VARIANT |
| VARUN KRISHAN SOLANKI | तरुण कृष्ण सोलंकी | DIFFERENT / GIVEN_NAME_MISMATCH | ✅ DIFFERENT | ❌ SAME | ❌ SAME / SCRIPT_VARIANT |

![Confusion matrices for v3](assets/error_analysis_matrix.png)

## Out-of-distribution India stress test (v3 results; v4 results are at the top)

We built a fourth held-out set, `data/v4/test_ood_india.jsonl`: 150 pairs with fresh names, in 5 buckets of 30 and 50 rows per decision. It covers Tamil, Telugu, Bengali and Gujarati script, South Indian initials, S/O–W/O–D/O prefixes with lowercase titles, PAN/Aadhaar OCR noise, and near-identical surname and given-name traps. v3 was never trained on these scripts or patterns, so this is a hard test for it.

| Bucket (30 pairs each) | Classical fuzzy F1 | **v3 F1** | v3 false-accept % |
|---|---|---|---|
| South Indian initials | 73.1 | **96.7** | 0.0 |
| Multi-script (Tamil/Telugu/Bengali/Gujarati/Devanagari) | 16.7 | **86.1** | 20.0 |
| OCR noise | 47.6 | **54.9** | 30.0 |
| Relation prefixes + lowercase titles | 35.6 | **54.9** | 15.0 |
| Adversarial lookalikes | 31.3 | **44.2** | 75.0 |
| **All 150** | 45.7 (FA 21.0%) | **69.7** | 28.0 |

This shows v3's limits: one-letter given-name and surname lookalikes (Tejas/Tejal, Sood/Sodhi, Mane/Mani) get accepted as spelling variants. v4 (`train_v4`, 10,886 rows) targets these gaps. Near-identical `NEEDS_PROOF / SURNAME_MISMATCH` training pairs go from 0 to 226, with Shah, Sharma and Singh held out. v4 (run `2833ceab-b9a5-4294-91e4-3fb8c5486052`) beat v3 here and on every other test set. See the top of this page. Note that this test was built alongside the v4 data, so it targets what v4 adds. The per-row v3 outputs are in `release_v4/preds_v3_ood.jsonl`, and every error is listed in `release_v4/ood_v3.json`. One OOD row has an odd relation prefix (a name listed as its own S/O).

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

## Adaption stack: what was used, and where

| Adaption tool | What we did | Evidence |
|---|---|---|
| **AutoScientist** | 3 runs: v1 on Qwen3.5-2B (1 iteration), v2 and v3 on Qwen3.5-4B (3 iterations each). AutoScientist chose LoRA rank, learning rate, epochs and schedule. | Run IDs and hyperparameters in the Training table below, read from the Adaption API and the adapters' `adapter_config.json` |
| **Hosted LLM (Qwen3.5-397B on Adaption)** | Generated the cross-script name lexicon: 526 raw rows, 217 kept after validation | `cleaning_audit.json` |
| **Adaptive Data: Invent** | Same lexicon request (157 rows returned). Audited and rejected: code fences, and place names such as "Karnataka" given as people | `cleaning_audit_adaptive_data_invent.json` |
| **Adaptive Data: rewrite pilot** | 200-row pilot on v1 data: 34 completions wrapped in code fences and 8 labels changed, so it was not used. Labels stay set by construction | `data/adapt_pilot_200.csv` |
| **Visualize** | Audited label balance, cross-script coverage, the initials boundary and lookalike traps. This found the missing near-identical surname contrast pairs behind our main false accept | "Adaption Visualize insights" below, with screenshots in `assets/` |

## Adaption Visualize insights

We loaded the v3 training data into **Adaption Visualize** (dataset `kyc-name-match-train-v3`; Visualize's view holds 5,000 of its 8,100 rows) and used it to audit class balance, the initials boundary and lookalike traps. The screenshots are Visualize's own output.

### 1. Label balance and cross-script coverage
![Visualize: labels by script pairing](assets/visualize_1.png)

- Balanced classes: SAME **1,863**, DIFFERENT **1,658**, NEEDS_PROOF **1,479**.
- **1,509 cross-script rows (30.2%)**. Cross-script pairs are most common on the risky labels: NEEDS_PROOF 33.1%, DIFFERENT 32.7%, SAME 25.7%.

### 2. The INITIALS vs INITIAL_CONFLICT boundary
![Visualize: initials analysis](assets/visualize_2.jpg)

- Near 50/50 contrast: NEEDS_PROOF / INITIALS **738 rows (50.5%)** vs DIFFERENT / INITIAL_CONFLICT **722 rows (49.5%)**. 913 rows abbreviate the first name and 547 the middle name.
- The rule is the same across scripts. A matching initial (`K Devi Patil` vs `कार्तिक देवी पाटिल`) goes to NEEDS_PROOF, and a conflicting one (`Anil G Kapoor` vs `अनिल विनोद कपूर`) is INITIAL_CONFLICT.

### 3. Near-identical false-accept traps, and the surname gap
![Visualize: near-identical lookalike traps](assets/visualize_3.jpg)

- **335 of 5,000 rows (6.7%)** are DIFFERENT pairs only 1 or 2 characters apart (223 one-character, 112 two-character), such as `Ramesh Malhotra` vs `Rakesh Malhotra` and `Sita Malhotra` vs `Gita Malhotra`. That is 20.2% of all DIFFERENT rows.
- Of those 335, **329** are GIVEN_NAME_MISMATCH, 4 MIDDLE_NAME_MISMATCH, 2 INITIAL_CONFLICT, and **none differ only in the surname**.
- **What this explains.** Our policy labels a surname change NEEDS_PROOF, not DIFFERENT. We checked the full 8,100-row set with `near_identical_audit.py`: among pairs at most 2 characters apart, **744 are SAME / SPELLING_VARIANT and 0 are NEEDS_PROOF / SURNAME_MISMATCH**. So the model has seen many "small edit means same person" examples and no "small surname edit means needs proof" examples. That matches its main remaining false accept (Shah vs Sharma called a spelling variant), and it is the target for v4 data: near-identical surname contrast pairs.


</details>

## Training

| | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| AutoScientist run ID | `ac972b83-18b2-4a3c-8a5e-05117831a542` | `a4fbb281-f47f-4f45-8c9b-b79461b75a0f` | `a4e61e01-ea8d-48e6-ac8b-e1c7e49ff4ed` | `2833ceab-b9a5-4294-91e4-3fb8c5486052` |
| Adaption dataset ID | `4bf00d80-8fee-4d82-90bc-d51def1df9de` | `b2051ee8-529f-4377-8a42-8b23265e297e` | `53895e0b-20b8-4f62-9bc0-8ddf845b550e` | `f46a5768-923e-4586-afa4-02ac8c0610d3` |
| Base model | Qwen3.5-2B | Qwen3.5-4B | Qwen3.5-4B | Qwen3.5-4B |
| Training rows | 1,650 | 5,000 | 8,100 | 10,886 |
| Iterations run | 1 | 3 | 3 | 3 |
| Best win rate vs base | 0.753 | 0.630 | 0.627 | 0.656 |
| LoRA r / alpha / dropout | 16 / 32 / 0 | 32 / 64 / 0 | 32 / 64 / 0.05 | 32 / 64 / 0.05 |
| Target modules | `q,k,v,o,gate,up,down` | `q,k,v,o,gate,up,down` | `q,k,v,o,gate,up,down` | `q,k,v,o,gate,up,down` |
| Epochs / LR / schedule | 1 / 5e-5 / cosine | 3 / 4e-5 / cosine, warmup 0.1 | 3 / 5e-5 / cosine, warmup 0.1, weight decay 0.01 | 3 / 1e-4 peak / chosen by AutoScientist |

AutoScientist chose the hyperparameters. The win rate is AutoScientist's own comparison against the untrained base model, and it is not the same thing as the scores above.

## Data cleaning audit

**v6 data:** `train_v6` has 18,999 rows (v5 + 3,423 Aksharantar train-split minimal pairs); normalized token overlap with all 7 test sets is 0 ([`data/v6/build_audit_v6.json`](data/v6/build_audit_v6.json)).

**v4 data:** `train_v4` has 10,886 rows (SAME 4,086 / NEEDS_PROOF 3,501 / DIFFERENT 3,299; 3,983 cross-script pairs in 6 scripts). Normalized full-name overlap with test_v1, test_v2, cross-script and OOD India is 0 / 0 / 0 / 0 (`data/v4/build_audit.json`). Every Tamil, Telugu, Bengali and Gujarati name is converted deterministically from Devanagari and checked against its Unicode block. The v3 audit below still applies to the 8,100 rows v4 inherits.

Measured leakage and balance (from `analysis_v3.py`; names normalised for case, dots and spacing):

| Split | Rows | SAME / NEEDS_PROOF / DIFFERENT | Cross-script pairs | Pairs also in train | Full names also in train |
|---|---|---|---|---|---|
| train_v3 | 8,100 | 3045 / 2353 / 2702 | 2676 | n/a | n/a |
| test_v1 | 440 | 200 / 120 / 120 | 88 | 0 | 0 |
| test_v2 | 440 | 200 / 120 / 120 | 89 | 0 | 0 |
| cross-script | 330 | 111 / 111 / 108 | 330 | 0 | 0 |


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

## Errors that remain

**v6:** 0 errors on test_v1 and document formats; 4 on test_v2 (Latin spelling variants rejected, 0 false accepts); 5 false accepts of 100 on Aksharantar-blind-200 and 8 of 80 on Aksharantar-230 (per-pair answers in [`release_v6/`](release_v6)).

**v4:** 6 errors on test_v1 and 2 on test_v2 (CPU run, `release_v4/preds_v4_t1.jsonl`, `preds_v4_t2.jsonl`), and **none of them is a false accept**. Most are the middle-initial boundary ("Fatima L Shah" vs "Fatima Lal Shah" called INITIAL_CONFLICT instead of INITIALS). The other 2 are safe misses: Tewari/Tiwari is sent to review instead of accepted. On OOD India, v4 makes 30 errors in 150. 27 of them are false accepts, mostly one-letter given-name lookalikes (Tejas/Tejal, Pranav/Pranay) and OCR-noised versions of them. All are listed in `release_v4/ood_v4.json`, and the optional high-security mode above targets them.

**v3 (previous version):** across the three test sets (1,210 pairs) v3 makes 33 decision errors:

- **INITIALS vs INITIAL_CONFLICT** is still the largest group, but v3 halved it on test_v1 (6 errors, down from 13). Most remaining cases have a middle-name initial, such as "Fatima L Shah" vs "Fatima Lal Shah", which should be NEEDS_PROOF but is called DIFFERENT. The other direction occurs on cross-script pairs, such as "M Avinash Virk" vs "बसवराज अविनाश वीरक".
- **False accepts** (8 of 1,210 pairs):
  - On test_v2, 3 surnames that share a first letter were called spelling variants (Shah/Sharma, Shah/Singh). This is a side effect of the new one-letter-spelling rows. They teach that a small edit can be the same person, and the model over-applies that to short surnames.
  - On cross-script, the lookalike Varun/तरुण was called SAME 3 times, and 2 different surnames were called SAME (Zaidi/देसाई, Dar/दावर).
  - test_v1 has none.
- One honorific written in lower case ("smt. seema reddy") was read as an initial.

Every prediction is in `preds/` for inspection.

## Limitations

- Most training names are synthetic. v6 adds real native-script names and romanizations from AI4Bharat Aksharantar (Hindi, Tamil, Telugu, Bengali, Gujarati), and both Aksharantar tests use real names, but other scripts (Gurmukhi, Odia, Malayalam, Kannada) are untested and real documents will contain spellings outside our data.
- One-letter lookalikes were the main failure through v5. v6 cuts blind cross-script false accepts from 42% to 5% (Aksharantar-blind-200), but 5 of 100 different names still pass; keep a human check on SAME for near-identical names, or turn on the guards in `strict_mode.py`.
- v6 rejects some Latin spelling variants v5 accepted (Prakash/Prakas, Sourabh/Sourav): test_v2 99.1 vs 99.8.
- The labels follow one written policy (in `make_data.py`), and an institution's own rules may draw lines differently, for example on surname changes after marriage.
- The Devanagari forms in the cross-script lexicon were machine-generated and filtered automatically, not checked by a native speaker.

## How to load it

Load the base model with **`AutoModelForImageTextToText`**. Qwen3.5-4B's checkpoint is `Qwen3_5ForConditionalGeneration`, and the adapter's weights sit under `model.language_model.*`. If you load with `AutoModelForCausalLM`, PEFT only warns about "missing adapter keys" and runs the untrained base model. We checked this: all 128 LoRA layers are dropped.

The comments are real v6 outputs, checked on 19 Dec 2026 with the same prompt on the merged v6 GGUF Q8_0 (llama.cpp, greedy, thinking off); the 128-layer check is the one the v6 T4 notebook passes, and v6 fp16 on the T4 matched Q8_0 on every test set.

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel

BASE, ADAPTER = "Qwen/Qwen3.5-4B", "AryanM121/kyc-name-match-judge-qwen3.5-4b-v6"
tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16)   # not AutoModelForCausalLM
model = PeftModel.from_pretrained(base, ADAPTER).eval()
n = sum(1 for k, _ in model.named_modules() if k.endswith("lora_A.default"))
active = sum(1 for k, p in model.named_parameters() if "lora_B" in k and p.abs().sum() > 0)
assert n == active == 128, f"adapter not applied: {n} attached, {active} active"   # same check as the v6 T4 notebook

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
print(judge("Tushar Shah", "Tushar Sharma"))         # {"decision": "NEEDS_PROOF", "reason": "SURNAME_MISMATCH"}
print(judge("Lakshmi Tiwari", "லக்ஷ்மீ திவாரீ"))   # {"decision": "SAME", "reason": "SCRIPT_VARIANT"}
print(judge("Kumar", "कुमारी"))                     # {"decision": "DIFFERENT", "reason": "GIVEN_NAME_MISMATCH"}  (v6 fix)
```

The example answers above were checked with the v6 Q8_0 GGUF. To check the scores yourself, open the [v6 Kaggle notebook](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-v6-verify) (or the [v3 notebook](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-verify-scores-on-t4)) and click Run All on a free T4. To try it locally, run `space/app.py` from the [GitHub repo](https://github.com/AryanMashalkar/kyc-name-match-judge).

## Repository

| Path | What it does |
|---|---|
| `make_data.py`, `make_data_v2.py`, `make_data_v3.py` | Build the synthetic name pairs (labels are set by construction, and test names are held out) |
| `evaluate.py` | Scoring (macro-F1, false-accept, reason accuracy, valid JSON) and the classical fuzzy baselines |
| `infer_cpu.py` | Runs a base model or base + adapter on a test file (CPU, bf16) |
| `master_table.py` | Builds the ablation table from `preds/` |
| `analysis_v3.py`, `showcase_v3.py`, `make_charts.py`, `build_cards.py` | Error analysis, showcase table, charts and these cards, all from saved outputs |
| `kaggle/kyc_judge_verify.ipynb` | The public T4 notebook: adapter check, scores, 4-bit benchmark, confusion matrices, audit |
| `upload.py`, `launch.py`, `status.py`, `adaption_client.py` | Upload data and run AutoScientist through the Adaption SDK |
| `publish_hf.py`, `publish_kaggle.py` | Publish model and dataset (dry run unless `--yes`) |
| `space/` | Gradio demo app (runs locally with `python space/app.py`; Hugging Face hosts Gradio Spaces only on paid plans) |
| `data/` | Train and test sets (`data/v3/` for v3) |
| `preds/` | Model outputs behind every number in the cards |
| `release/` | v2 cards (fallback), `release_v3/` v3 cards and results |

## Reproduce

```bash
pip install adaption transformers peft torch indic_transliteration
python make_data.py && python make_data_v2.py
python make_data_v3.py data/v3/lexicon_raw_chat.csv
export ADAPTION_API_KEY=...            # your own key; key.txt is git-ignored
python infer_cpu.py --model Qwen/Qwen3.5-4B --adapter <adapter dir> --out preds/x.jsonl
python evaluate.py preds/x.jsonl
```

Load the adapter with `AutoModelForImageTextToText`, not `AutoModelForCausalLM`. With the latter, PEFT silently drops every LoRA layer (see the model card).

## License

Code and model: Apache 2.0. Dataset: CC BY 4.0.

## Credits

Trained with AutoScientist by Adaption. Base model Qwen3.5-4B by the Qwen team (Apache 2.0). The adapter, data and code are released under Apache 2.0 (code and model) and CC BY 4.0 (dataset).
