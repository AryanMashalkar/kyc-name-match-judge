---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
language: [en, hi, ta, te, bn, gu]
tags: [kyc, name-matching, india, lora, adaption, autoscientist, transliteration]
datasets: [AryanM121/indian-kyc-name-pairs-v5]
---
# KYC Name-Mismatch Judge v5 (Qwen3.5-4B LoRA)

v5 retrains the v4 judge with **AutoScientist by Adaption** on 15,576 rows: the v4 data plus 4,690 rows aimed at v4's main
weakness, one-letter given-name lookalikes (Tejas/Tejal, Ankit/Ankita) under document noise (titles, relation tags, OCR,
merged spaces, other scripts), each paired with a same-noise SAME row.

Run `bb1caa44-20f0-47ea-a22f-4626de99d6af`, 3 iterations, best win rate 0.640. LoRA r64 / alpha 128 / dropout 0.05,
2 epochs, peak learning rate 2e-4 (chosen by AutoScientist).

Results on a Kaggle T4 are being added. Until then use the
[v4 model](https://huggingface.co/AryanM121/kyc-name-match-judge-qwen3.5-4b-v4).

Load with `AutoModelForImageTextToText` (AutoModelForCausalLM silently drops all LoRA layers on Qwen3.5).
