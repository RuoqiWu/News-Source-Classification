"""Figures for the final report. Run: python make_figures.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(axis="y", labelsize=8, colors=TEXT2, length=0)
    ax.tick_params(axis="x", labelsize=8, colors=TEXT, length=0)


# Figure 1: leaderboard accuracy of every submitted model, in submission order
names = ["path\nmodel", "v6", "v7", "v8", "v9", "v10", "v11", "NB-LR\nα=1", "BERT-small"]
acc = [0.574, 0.778, 0.7915, 0.81175, 0.776875, 0.77225, 0.75425, 0.81875, 0.84625]
# TODO: append the scores of NB-LR alpha=10 (trial 4) and the BERT full refit once they are known
fig, ax = plt.subplots(figsize=(7.8, 3.6), dpi=200)
x = list(range(len(names)))
ax.axhline(0.755, color="#9c9c9c", lw=1.5, ls=(0, (4, 3)), zorder=1)
ax.text(len(names) - 0.6, 0.755 - 0.012, "baseline 0.755", color=TEXT2, fontsize=8, ha="right", va="top")
ax.plot(x, acc, color=S1, lw=2, zorder=2)
ax.scatter(x, acc, s=36, color=S1, edgecolor="white", linewidth=2, zorder=3)
for i in (0, 3, 7, len(acc) - 1):
    ax.annotate(f"{acc[i]:.3f}", (i, acc[i]), xytext=(0, 9) if i else (10, 0), textcoords="offset points",
                ha="center" if i else "left", va="bottom" if i else "center", fontsize=8.5,
                color=TEXT, fontweight="bold" if i == len(acc) - 1 else "normal")
ax.set_xticks(x); ax.set_xticklabels(names)
ax.set_ylim(0.55, 0.87); ax.set_ylabel("Leaderboard accuracy", fontsize=8, color=TEXT2)
ax.set_title("Leaderboard accuracy of submitted models", fontsize=10, color=TEXT, loc="left")
style(ax); fig.tight_layout(); fig.savefig("leaderboard_accuracy.png"); plt.close(fig)

# Figure 2: 3-fold CV accuracy of the final NB-LR pipeline (4,378 training rows)
C = [0.03, 0.1, 0.3]
cv = {0.1: [0.77615, 0.77615, 0.77295], 1.0: [0.78849, 0.78940, 0.78780], 10.0: [0.78620, 0.79169, 0.78986]}
fig, ax = plt.subplots(figsize=(6.2, 3.4), dpi=200)
for (s, ys), col in zip(cv.items(), [S3, S2, S1]):
    ax.plot(C, ys, color=col, lw=2, marker="o", ms=6, mec="white", mew=1.5)
    ax.text(C[-1] * 1.12, ys[-1], f"smoothing {s:g}", color=TEXT, fontsize=8, va="center")
ax.annotate("selected\n0.792", (0.1, 0.79169), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8, color=TEXT)
ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(C); ax.set_xticklabels([str(c) for c in C]); ax.set_xlim(0.025, 0.55)
ax.set_xlabel("Inverse regularisation C (log scale)", fontsize=8, color=TEXT2)
ax.set_ylabel("3-fold CV accuracy", fontsize=8, color=TEXT2); ax.set_ylim(0.765, 0.80)
ax.set_title("Hyper-parameter search for the NB-weighted logistic regression", fontsize=10, color=TEXT, loc="left")
style(ax); fig.tight_layout(); fig.savefig("cv_search.png"); plt.close(fig)
