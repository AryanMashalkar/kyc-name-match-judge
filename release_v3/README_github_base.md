# KYC name-mismatch judge

This is a small, self-hostable model that decides whether two Indian names, taken from two KYC documents, belong to the same person. It answers SAME, NEEDS_PROOF or DIFFERENT, with a reason. It handles Latin and Devanagari, honorifics, initials, reordering, spelling variants and one-letter lookalikes.

The model is a Qwen3.5-4B LoRA trained with **AutoScientist by Adaption**, built for the Adaptive Intelligence Challenge.

- Model: [Hugging Face](https://huggingface.co/AryanM121/kyc-name-match-judge-qwen3.5-4b) · [Kaggle](https://www.kaggle.com/models/aryanmashalkar/kyc-name-match-judge)
- Dataset: [Hugging Face](https://huggingface.co/datasets/AryanM121/indian-kyc-name-pairs) · [Kaggle](https://www.kaggle.com/datasets/aryanmashalkar/indian-kyc-name-pairs)
- Run it yourself: [Kaggle notebook on a free T4](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-verify-scores-on-t4) (loads the adapter, checks all 128 LoRA layers are active, reproduces the scores, measures latency and GPU memory)
- Full results, training details and the data-cleaning audit are in the model card: [`release_v3/README.md`](release_v3/README.md)


### Reproduced independently on a free Kaggle T4 ([notebook](https://www.kaggle.com/code/aryanmashalkar/kyc-name-match-judge-verify-scores-on-t4))

| Test set | Macro-F1 | Hard F1 | False accept | Valid JSON |
|---|---|---|---|---|
| test_v1 (440) | 97.8 | 95.8 | 0.0% | 100% |
| test_v2 (440) | 97.9 | 97.2 | 1.2% | 100% |
| Cross-script (330) | 94.2 | 94.2 | 2.3% | 100% |

fp16 on a T4, versus bf16 on CPU for the main table, so a few answers differ. All 128 LoRA layers are active. Peak GPU memory is 9.9 GiB, and one KYC check takes about 1.9 s (p50) / 2.0 s (p95) at batch size 1, or about 3 pairs per second batched.

## Repository

| Path | What it does |
|---|---|
| `make_data.py`, `make_data_v2.py`, `make_data_v3.py` | Build the synthetic name pairs (labels are set by construction, and test names are held out) |
| `evaluate.py` | Scoring (macro-F1, false-accept, reason accuracy, valid JSON) and the classical fuzzy baselines |
| `infer_cpu.py` | Runs a base model or base + adapter on a test file (CPU, bf16) |
| `master_table.py` | Builds the ablation table from `preds/` |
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
