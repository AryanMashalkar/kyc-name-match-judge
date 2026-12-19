"""assets/benchmark_v6.png: false-accept rate (lower is better) on the four hardest sets, Qwen3.5-397B vs v5 vs v6. Read from release_v6/stats_v6.json."""
import json, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
S = json.load(open("release_v6/stats_v6.json"))
BG, FG, MUTED, GRID = "#191919", "#efefef", "#9c9c9c", "#333333"
sets = [("ood_india", "OOD India\n(diagnostic)"), ("docformat", "Document formats\n(frozen blind)"),
        ("realspell230", "Aksharantar-230\n(diagnostic)"), ("akblind200", "Aksharantar-blind-200\n(frozen blind)")]
models = [("397B", "Qwen3.5-397B (reasoning)", "#9c9c9c"), ("v5", "v5 4B", "#338ced"), ("v6", "v6 4B", "#00a888")]
fig, ax = plt.subplots(figsize=(10, 4.6), dpi=200); fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
w = 0.26
for j, (m, lab, col) in enumerate(models):
    for i, (s, _) in enumerate(sets):
        v = S[s]["summary"].get(m)
        x = i + (j - 1) * w
        if not v: ax.text(x, 1, "not run", ha="center", va="bottom", fontsize=7, color=MUTED, rotation=90); continue
        ax.bar(x, v["false_accept"], w - 0.03, color=col, label=lab if i == 0 or (m == "397B" and s == "ood_india") else None, zorder=3)
        ax.text(x, v["false_accept"] + 0.8, f"{v['false_accept']:g}", ha="center", va="bottom", fontsize=8, color=FG)
ax.set_xticks(range(len(sets))); ax.set_xticklabels([l for _, l in sets], color=FG, fontsize=9)
ax.set_ylabel("Different names accepted as SAME (%)", color=FG, fontsize=9); ax.tick_params(colors=MUTED)
ax.grid(axis="y", color=GRID, zorder=0); [sp.set_visible(False) for sp in ax.spines.values()]
h, l = ax.get_legend_handles_labels(); d = dict(zip(l, h))
ax.legend([d[k] for _, k, _ in models if k in d], [k for _, k, _ in models if k in d], frameon=False, labelcolor=FG, fontsize=9, loc="upper left")
ax.set_title("False accepts on the hardest sets (lower is better)", color=FG, fontsize=12, loc="left")
fig.tight_layout(); fig.savefig("/tmp/gitrepo/assets/benchmark_v6.png", facecolor=BG); print("ok")
