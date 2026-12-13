import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path("benchmarks/stage5")

report = json.loads(
    (ROOT/"closed_loop_metrics.json").read_text()
)

results = report["summary"]

names = sorted(
    results,
    key=lambda n: results[n]["cost"]
)


def bar_chart(metric, title, ylabel):

    values = [
        results[n][metric]
        for n in names
    ]

    fig, ax = plt.subplots(figsize=(12, 6))

    bars = ax.bar(names, values)

    ax.bar_label(
        bars, fmt="%.2f", padding=3
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)

    ax.tick_params(
        axis="x", rotation=45
    )

    ax.grid(axis="y", alpha=.2)

    ax.set_ylim(
        0, max(values)*1.20
    )

    fig.tight_layout()

    fig.savefig(
        ROOT/f"{metric}.png",
        dpi=180
    )

    plt.close(fig)


for metric, title, label in [

    ("cost", "Closed-loop policy cost", "Combined cost"),

    ("mean_aoi_ms", "Mean information age", "AoI (ms)"),

    ("p95_aoi_ms", "Tail information age", "P95 AoI (ms)"),

    ("bandwidth_kbps", "Forward bandwidth", "kbps"),

    ("degraded_pct", "Network degradation", "Windows (%)"),

    ("switches_per_min", "Controller stability", "Switches/min"),

]:

    bar_chart(metric, title, label)


fig, ax = plt.subplots(figsize=(11, 7))

for name, r in results.items():

    x = r["bandwidth_kbps"]
    y = r["mean_aoi_ms"]

    ax.scatter(
        x, y,
        marker="D" if name.startswith("pulse") else "o",
        s=75
    )

    ax.annotate(
        name,
        (x, y),
        fontsize=8,
        xytext=(5, 5),
        textcoords="offset points"
    )

ax.set_xlabel("Forward bandwidth (kbps)")
ax.set_ylabel("Mean AoI (ms)")
ax.set_title("Bandwidth–Freshness Trade-off")
ax.grid(alpha=.2)

fig.tight_layout()

fig.savefig(
    ROOT/"bandwidth_freshness.png",
    dpi=180
)

plt.close(fig)

print("Stage 5 research figures generated.")
