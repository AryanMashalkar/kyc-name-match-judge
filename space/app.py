"""Gradio demo for the KYC name-mismatch judge (Hugging Face Space)."""
import json, re
import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

BASE = "Qwen/Qwen3.5-4B"
ADAPTER = "AryanM121/kyc-name-match-judge-qwen3.5-4b-v4"  # v4 adapter (v3: drop the -v4 suffix)
POLICY = """You verify names for Indian KYC. Compare the two names and reply with JSON only: {"decision": D, "reason": R}.
SAME: EXACT (identical ignoring case/punctuation), HONORIFIC (only a title differs), REORDERED (same parts, new order), SPELLING_VARIANT (accepted alternate spelling), SCRIPT_VARIANT (same name in another script).
NEEDS_PROOF: INITIALS (a part is only an initial that matches), MISSING_PART (a part is absent), SURNAME_MISMATCH (given name matches, surname differs).
DIFFERENT: GIVEN_NAME_MISMATCH, MIDDLE_NAME_MISMATCH, INITIAL_CONFLICT (an initial does not match the full part)."""

tok = AutoTokenizer.from_pretrained(BASE)
# AutoModelForImageTextToText, not AutoModelForCausalLM: the adapter's weights live under
# model.language_model.*, and a CausalLM load silently drops every LoRA layer.
base = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, ADAPTER).eval()
assert any(p.abs().sum() > 0 for n, p in model.named_parameters() if "lora_B" in n), "adapter not applied"

COLOR = {"SAME": "🟢", "NEEDS_PROOF": "🟡", "DIFFERENT": "🔴"}

def judge(a, b):
    if not a.strip() or not b.strip():
        return "Enter both names.", ""
    text = tok.apply_chat_template([{"role": "user", "content": f"{POLICY}\n\nName A: {a.strip()}\nName B: {b.strip()}"}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    x = tok(text, return_tensors="pt")
    with torch.inference_mode():
        y = model.generate(**x, max_new_tokens=40, do_sample=False)
    out = tok.decode(y[0][x["input_ids"].shape[1]:], skip_special_tokens=True)
    m = re.search(r"\{.*?\}", out, re.S)
    try:
        o = json.loads(m.group())
        return f"{COLOR.get(o['decision'], '')} **{o['decision']}** ({o['reason']})", out
    except Exception:
        return "Could not parse the answer.", out

EXAMPLES = [["Lakshmi K Reddy", "Laxmi Kumar Reddy"], ["Seema Lal Reddy", "REEMA LAL REDDY"],
            ["Sourav Joshi", "सौरव जोशी"], ["Smt. Sunita Patil", "SUNITA PATIL"], ["M Shankar Sharma", "Lakshmi Shankar Sharma"]]

with gr.Blocks(title="KYC name-match judge") as demo:
    gr.Markdown("## KYC name-match judge\nTwo names from two documents (Latin or Devanagari). "
                "A triage aid for a human reviewer, not an identity decision. Runs on CPU, so allow a few seconds.")
    with gr.Row():
        a = gr.Textbox(label="Name A (e.g. PAN)")
        b = gr.Textbox(label="Name B (e.g. Aadhaar)")
    btn = gr.Button("Compare", variant="primary")
    verdict = gr.Markdown()
    raw = gr.Textbox(label="Raw model output")
    btn.click(judge, [a, b], [verdict, raw])
    gr.Examples(EXAMPLES, [a, b])

demo.launch()
