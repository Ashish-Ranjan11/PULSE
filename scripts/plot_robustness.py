import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(
    "benchmarks/stage5_robustness"
)

report = json.loads(
    (ROOT/"metrics.json").read_text()
)

scenarios = list(report["scenarios"])

policies = [
    "pulse_absolute",
    "pulse_advantage",
    "pulse_risk_only",
    "pulse_switch_only",
    "pulse_full",
]

matrix = np.array([
    [
        report["scenarios"][scenario]
        ["comparisons"][policy]
        ["tuned_heuristic"]
        ["relative_cost_reduction_pct"]
        for scenario in scenarios
    ]
    for policy in policies
])

limit = max(
    1, float(np.abs(matrix).max())
)

fig, ax = plt.subplots(figsize=(11, 6))

image = ax.imshow(
    matrix,
    cmap="RdYlGn",
    vmin=-limit,
    vmax=limit,
    aspect="auto"
)

for i in range(len(policies)):
    for j in range(len(scenarios)):

        ax.text(
            j, i,
            f"{matrix[i,j]:+.2f}%",
            ha="center",
            va="center"
        )

ax.set_xticks(range(len(scenarios)))
ax.set_xticklabels(
    scenarios, rotation=20, ha="right"
)

ax.set_yticks(range(len(policies)))
ax.set_yticklabels(policies)

ax.set_title(
    "PULSE Robustness vs Tuned Non-ML Controller"
)

fig.colorbar(
    image,
    ax=ax,
    label="Cost reduction (%)"
)

fig.tight_layout()

fig.savefig(
    ROOT/"robustness_heatmap.png",
    dpi=200
)

plt.close(fig)

print("Robustness heatmap generated.")
