| Method | test_v1 (440) F1 / hard F1 / false-accept / valid JSON | test_v2 (440) F1 / hard F1 / false-accept / valid JSON | cross-script (330) F1 / hard F1 / false-accept / valid JSON |
|---|---|---|---|
| Classical fuzzy (Levenshtein + token sort) | 54.3 / 27.3 / 11.2 / n/a | 54.2 / 27.9 / 13.3 / n/a | 16.4 / 16.4 / 0.0 / n/a |
| Untrained Qwen3.5-4B, few-shot | 75.7 / 68.0 / 5.8 / 100.0 | 72.7 / 65.4 / 7.1 / 100.0 | 43.9 / 43.9 / 32.4 / 100.0 |
| Tuned Qwen3.5-2B v1 | 70.5 / 67.6 / 6.7 / 100.0 | 68.5 / 67.8 / 8.3 / 100.0 | 51.7 / 51.7 / 43.4 / 100.0 |
| Tuned Qwen3.5-4B v2 | 96.2 / 92.3 / 0.4 / 100.0 | 95.7 / 92.4 / 1.2 / 100.0 | 91.7 / 91.7 / 2.3 / 100.0 |
| Tuned Qwen3.5-4B v3 | 98.1 / 96.4 / 0.0 / 100.0 | 97.9 / 97.2 / 1.2 / 100.0 | 94.5 / 94.5 / 2.3 / 100.0 |
