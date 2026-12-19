---
license: apache-2.0
base_model: Qwen/Qwen3.5-9B
library_name: peft
tags: [kyc, name-matching, india, lora, adaption, autoscientist]
datasets: [AryanM121/indian-kyc-name-pairs-v4]
---
# KYC Name-Mismatch Judge v4, 9B (Qwen3.5-9B LoRA)

The 9B member of the family: trained with **AutoScientist by Adaption** on the same 10,886-row `train_v4` as the
[4B v4](https://huggingface.co/AryanM121/kyc-name-match-judge-qwen3.5-4b-v4). Run `8e858177-b563-44e9-80e1-08d13e5ac9be`,
1 iteration, best win rate 0.524 (the 4B v4 reached 0.656 in 3 iterations).

T4 results (4-bit NF4) are being added. Load with `AutoModelForImageTextToText`.
