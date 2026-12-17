"""Build the three README charts from results files (no hand-typed numbers).
Inputs: release_v3/results.json, release_v3/analysis.json, release_v3/t4_results.json (from the Kaggle notebook)."""
import json, pathlib, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
R = pathlib.Path(__file__).parent; OUT = R / "assets"; OUT.mkdir(exist_ok=True)
res = json.load(open(R / "release_v3/results.json")); an = json.load(open(R / "release_v3/analysis.json"))
t4p = R / "release_v3/t4_results.json"; t4 = json.load(open(t4p)) if t4p.exists() else None
BG, FG, MUTED, GRID = "#191919", "#efefef", "#9c9c9c", "#333333"
C = {"Classical fuzzy (Levenshtein + token sort)": ("Classical fuzzy", "#9c9c9c"), "Untrained Qwen3.5-4B, few-shot": ("Untrained 4B (few-shot)", "#e76624"),
     "Tuned Qwen3.5-2B v1": ("Tuned 2B v1", "#9887ef"), "Tuned Qwen3.5-4B v2": ("Tuned 4B v2", "#00a888"), "Tuned Qwen3.5-4B v3": ("Tuned 4B v3", "#338ced")}
SETS = [("test_v1 (440)", "test_v1"), ("test_v2 (440)", "test_v2"), ("cross-script (330)", "Cross-script")]
FOOT = "KYC Name-Mismatch Judge v3 | Adaption AutoScientist | Qwen3.5-4B LoRA"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": FG, "axes.labelcolor": FG, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "figure.facecolor": BG, "axes.facecolor": BG, "font.size": 11})
def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
def foot(fig, note=""):
    fig.text(0.5, 0.012, FOOT + (f"   ·   {note}" if note else ""), ha="center", color=MUTED, fontsize=9)
def bars(ax, keys, metric, ylabel, title, ymax):
    w = 0.8 / len(keys); x = np.arange(len(SETS))
    for i, k in enumerate(keys):
        vals = [res[k][s][metric] for s, _ in SETS]
        b = ax.bar(x + (i - (len(keys) - 1) / 2) * w, vals, w - 0.02, color=C[k][1], label=C[k][0])
        for r, v in zip(b, vals): ax.text(r.get_x() + r.get_width() / 2, v + ymax * 0.012, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=FG)
    ax.set_xticks(x, [n for _, n in SETS], color=FG); ax.set_ylim(0, ymax); ax.set_ylabel(ylabel); ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=FG); style(ax)

# 1. hero
fig, (a, b) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.65, 1]})
bars(a, list(C), "macro_f1", "Macro-F1 (%)", "A. Macro-F1 on held-out names (higher is better)", 112)
bars(b, ["Classical fuzzy (Levenshtein + token sort)", "Untrained Qwen3.5-4B, few-shot", "Tuned Qwen3.5-4B v3"], "false_accept", "False-accept rate (%)",
     "B. False-accept rate (lower is better)", 38)
h, l = a.get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.995), fontsize=11)
fig.tight_layout(rect=(0, 0.04, 1, 0.92)); foot(fig, "CPU bf16 eval; untrained 4B uses few-shot prompting")
fig.savefig(OUT / "benchmark_hero.png", dpi=300); plt.close(fig)

# 3. error matrices (v3, CPU bf16 predictions)
L = ["SAME", "DIFFERENT", "NEEDS_PROOF"]
fig, axs = plt.subplots(1, 3, figsize=(15, 5.4))
for ax, (k, name) in zip(axs, [("test_v1", "test_v1"), ("test_v2", "test_v2"), ("cross_script", "Cross-script")]):
    cm = np.array([[an["confusion"][k][t][p] for p in L] for t in L]); norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{100 * norm[i, j]:.1f}%", ha="center", va="center", fontsize=11, color=FG if norm[i, j] > 0.5 else "#0b0b0b")
    ax.set_xticks(range(3), L, fontsize=9, color=FG); ax.set_yticks(range(3), L, fontsize=9, color=FG)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True label")
    errs = an["errors"][k]; fa = sum(e["v3"].startswith("SAME") for e in errs)
    ax.set_title(f"{name}: {len(errs)} errors, {fa} false accepts", fontsize=12, fontweight="bold", color=FG)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
import collections
slices = collections.Counter()
for k in an["errors"]:
    for e in an["errors"][k]: slices[f'{e["gold"].split("/")[1]} -> {e["v3"].split("/")[1]}'] += 1
top = [f"{s}: {n}" for s, n in slices.most_common(6)]
txt = f"Remaining v3 errors by slice (true reason -> predicted reason), {sum(slices.values())} rows in total:\n" + "   ".join(top[:3]) + "\n" + "   ".join(top[3:])
fig.suptitle("Tuned 4B v3: confusion matrices on all three held-out test sets", fontsize=14, fontweight="bold", color=FG, y=0.99)
fig.text(0.5, 0.04, txt, ha="center", color=FG, fontsize=9.5)
fig.tight_layout(rect=(0, 0.17, 1, 0.95)); foot(fig, "counts and row-normalised %, CPU bf16 eval")
fig.savefig(OUT / "error_analysis_matrix.png", dpi=300); plt.close(fig)

# 2. ablation + efficiency
fig, (a, b) = plt.subplots(1, 2, figsize=(16.5, 6.2))
vers = [("Tuned Qwen3.5-2B v1", "v1\n2B, 1,650 rows"), ("Tuned Qwen3.5-4B v2", "v2\n4B, 5,000 rows"), ("Tuned Qwen3.5-4B v3", "v3\n4B, 8,100 rows\n+ initials, cross-script")]
x = np.arange(3); w = 0.26
for i, ((s, n), col) in enumerate(zip(SETS, ["#338ced", "#00a888", "#e76624"])):
    v = [res[k][s]["macro_f1"] for k, _ in vers]
    bb = a.bar(x + (i - 1) * w, v, w - 0.03, color=col, label=f"{n} macro-F1")
    for r, vi in zip(bb, v): a.text(r.get_x() + r.get_width() / 2, vi + 1, f"{vi:.1f}", ha="center", fontsize=9, color=FG)
far = lambda s: [res[k][s]["false_accept"] for k, _ in vers]
labels = [f"{l}\nFAR: {a1:.1f}% / {a2:.1f}% / {a3:.1f}%" for (_, l), a1, a2, a3 in zip(vers, far("test_v1 (440)"), far("test_v2 (440)"), far("cross-script (330)"))]
a.set_xticks(x, labels, color=FG, fontsize=9.5); a.set_ylim(0, 118); a.set_ylabel("Macro-F1 (%)"); style(a)
a.set_title("A. AutoScientist runs v1 -> v2 -> v3 (FAR: test_v1 / test_v2 / cross-script)", loc="left", fontsize=11, fontweight="bold", color=FG)
a.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
if t4:
    rows = [("Peak VRAM (GiB)", "peak_vram_gib"), ("Latency p50, 1 pair (s)", "p50_ms"), ("Throughput, batch 8 (pairs/s)", "pairs_per_sec_batch8")]
    xx = np.arange(len(rows)); w = 0.36
    for i, (tag, col, lab) in enumerate([("fp16", "#9887ef", "fp16"), ("nf4", "#338ced", "4-bit NF4")]):
        v = [t4[tag]["bench"][k] / (1000 if k == "p50_ms" else 1) for _, k in rows]
        bb = b.bar(xx + (i - 0.5) * w, v, w - 0.03, color=col, label=lab)
        for r, vi in zip(bb, v): b.text(r.get_x() + r.get_width() / 2, vi + 0.15, f"{vi:.2f}", ha="center", fontsize=9.5, color=FG)
    f1 = " | ".join(f"{n}: {t4['fp16'][k]['macro_f1']} vs {t4['nf4'][k]['macro_f1']}" for (_, n), k in zip(SETS, ["test_v1", "test_v2", "cross_script"]))
    b.set_xticks(xx, [r for r, _ in rows], color=FG); style(b); b.legend(frameon=False)
    b.set_title(f"B. On-prem deployment on one {t4['fp16']['bench']['gpu']}", loc="left", fontsize=12.5, fontweight="bold", color=FG)
    b.text(0.0, -0.17, f"Macro-F1 fp16 vs NF4 -> {f1}", transform=b.transAxes, fontsize=9, color=FG)
fig.tight_layout(rect=(0, 0.05, 1, 1)); foot(fig, "A: CPU bf16 eval; B: measured in the public Kaggle notebook")
fig.savefig(OUT / "ablation_and_efficiency.png", dpi=300); plt.close(fig)
print("charts written", "(with T4 panel)" if t4 else "(T4 panel pending)")
