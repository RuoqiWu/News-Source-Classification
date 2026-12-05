import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

versions = ["v3", "v6", "v7", "v8\n(final)", "v9", "v10", "v11"]
acc      = [0.574, 0.778, 0.7915, 0.81175, 0.776875, 0.77225, 0.75425]
baseline = 0.755
TEXT, TEXT2, GRID, S1 = "#191919", "#666666", "#e6e6e6", "#257de0"

fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
x = range(len(versions))
ax.axhline(baseline, color="#9c9c9c", lw=1.5, ls=(0, (4, 3)), zorder=1)
ax.text(len(versions) - 0.55, baseline - 0.012, "baseline 0.755", color=TEXT2, fontsize=8, ha="right", va="top")
ax.plot(x, acc, color=S1, lw=2, zorder=2)
ax.scatter(x, acc, s=36, color=S1, edgecolor="white", linewidth=2, zorder=3)
best = acc.index(max(acc))
ax.annotate(f"{acc[best]:.3f}", (best, acc[best]), xytext=(0, 9), textcoords="offset points",
            ha="center", fontsize=9, color=TEXT, fontweight="bold")
ax.annotate(f"{acc[0]:.3f}", (0, acc[0]), xytext=(8, 0), textcoords="offset points",
            va="center", fontsize=8, color=TEXT2)
ax.set_xticks(list(x)); ax.set_xticklabels(versions, fontsize=8, color=TEXT)
ax.set_ylim(0.55, 0.85); ax.set_ylabel("Leaderboard accuracy (url_val16k)", fontsize=8, color=TEXT2)
ax.tick_params(axis="y", labelsize=8, colors=TEXT2, length=0); ax.tick_params(axis="x", length=0)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#cccccc")
ax.set_title("Leaderboard accuracy by model version", fontsize=10, color=TEXT, loc="left")
fig.tight_layout(); fig.savefig("leaderboard_accuracy.png")
