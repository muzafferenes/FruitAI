import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

out = Path("assets")
out.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})

def bar_chart(labels, values, title, ylabel, filename, highlight):
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#64748b"] * len(labels)
    colors[highlight] = "#0d9488"
    bars = ax.bar(labels, values, color=colors, width=0.6)
    ax.bar_label(bars, fmt="%.1f", padding=5)
    ax.set_title(title, fontweight="bold", pad=18)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(values) * 1.18)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / filename, dpi=180)
    plt.close(fig)

bar_chart(
    ["A (-5)", "B (-10)", "C (-20)", "D (-50)", "E (Dynamic)"],
    [257.65, 286.40, 402.86, 394.20, 399.78],
    "DQN Reward Shaping - Mean Score",
    "Mean score", "dqn_performance.png", 2
)

agents = ["H4", "H6", "H8", "H10", "AH-MPC"]

bar_chart(
    agents, [992, 1347, 1408, 1441, 1354],
    "Adaptive vs Fixed Horizon - Development Evaluation",
    "Mean score", "ahmpc_performance.png", 4
)

bar_chart(
    agents, [27, 37, 49, 57, 30],
    "Planning Latency - Development Evaluation",
    "Mean latency (ms)", "ahmpc_latency.png", 4
)

scores = np.array([
    [304.60, 357.70, 508.60, 426.37, 484.73],
    [373.47, 360.20, 572.10, 677.90, 600.07],
    [83.53, 94.13, 139.50, 110.43, 141.17],
    [399.83, 442.73, 620.13, 620.07, 624.50],
    [232.17, 271.43, 347.60, 340.50, 356.50],
    [152.30, 192.20, 229.20, 189.93, 191.73]
])

fig, ax = plt.subplots(figsize=(9, 6))
im = ax.imshow(scores, cmap="Blues", aspect="auto")
ax.set_xticks(range(5), ["A", "B", "C", "D", "E"])
ax.set_yticks(range(6), [
    "Normal", "High Speed", "Trash Rain",
    "Narrow Basket", "Slow Player", "Chaos"
])

for i in range(6):
    for j in range(5):
        ax.text(j, i, f"{scores[i,j]:.1f}",
                ha="center", va="center",
                color="white" if scores[i,j] > 430 else "black")

ax.set_title("DQN Performance Across Six Scenarios",
             fontweight="bold", pad=18)
fig.colorbar(im, ax=ax, label="Mean score")
fig.tight_layout()
fig.savefig(out / "scenario_heatmap.png", dpi=180)
plt.close(fig)

print("All four charts created successfully.")
