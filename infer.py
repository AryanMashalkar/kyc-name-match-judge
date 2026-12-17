"""Run the base model (optionally + LoRA adapter) on the test set.
python infer.py --out preds_base.jsonl [--few-shot] [--adapter DIR] [--limit N]"""
import argparse, json
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
from evaluate import D, load, parse, report

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
ap.add_argument("--adapter"); ap.add_argument("--out", required=True)
ap.add_argument("--few-shot", action="store_true"); ap.add_argument("--limit", type=int); ap.add_argument("--batch", type=int, default=8)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
model = AutoModelForImageTextToText.from_pretrained(a.model, device_map="cuda", quantization_config=BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4"))
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()

shots = []
if a.few_shot:  # one example per reason, taken from train only
    seen = {}
    for r in load(D / "train.jsonl"): seen.setdefault(r["reason"], r)
    for r in seen.values():
        shots += [{"role": "user", "content": f"Name A: {r['name_a']}\nName B: {r['name_b']}"}, {"role": "assistant", "content": r["completion"]}]

def chat(r):
    if a.few_shot:
        policy = r["prompt"].split("\n\nName A:")[0]
        msgs = [{"role": "system", "content": policy}, *shots, {"role": "user", "content": f"Name A: {r['name_a']}\nName B: {r['name_b']}"}]
    else:
        msgs = [{"role": "user", "content": r["prompt"]}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

test = load(D / "test.jsonl")[: a.limit]
rows = []
for i in range(0, len(test), a.batch):
    batch = test[i:i + a.batch]
    x = tok([chat(r) for r in batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        y = model.generate(**x, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    rows += [{"id": r["id"], "output": tok.decode(o[x["input_ids"].shape[1]:], skip_special_tokens=True)} for r, o in zip(batch, y)]
    print(len(rows), "/", len(test), flush=True)
open(a.out, "w", encoding="utf-8").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
print("sample:", rows[0]["output"][:200])
report(a.out, test, [parse(r["output"]) for r in rows])
