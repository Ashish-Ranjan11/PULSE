import csv
import gzip
import json

from collections import defaultdict
from pathlib import Path

from src.telemetry import THRESHOLD_MS


DATA = Path("data/processed/features.csv.gz")

stats = defaultdict(lambda: {
    "samples": 0,
    "positives": 0,
    "current_aoi_sum": 0.0,
    "future_aoi_sum": 0.0,
    "absolute_error": 0.0,
    "squared_error": 0.0,
    "tp": 0,
    "tn": 0,
    "fp": 0,
    "fn": 0,
})


with gzip.open(DATA, "rt") as f:

    for row in csv.DictReader(f):

        split = row["split"]

        # Reserve the test set for final evaluation.
        if split == "test":
            continue

        s = stats[split]

        current = float(row["current_aoi"])
        future = float(row["target_mean_aoi"])

        target = int(row["target_degraded"])
        predicted = int(current >= THRESHOLD_MS)

        s["samples"] += 1
        s["positives"] += target

        s["current_aoi_sum"] += current
        s["future_aoi_sum"] += future

        s["absolute_error"] += abs(current - future)
        s["squared_error"] += (current - future) ** 2

        if target and predicted:
            s["tp"] += 1
        elif not target and not predicted:
            s["tn"] += 1
        elif predicted:
            s["fp"] += 1
        else:
            s["fn"] += 1


def divide(a, b):
    return a / b if b else 0.0


report = {}

for split, s in stats.items():

    n = s["samples"]

    precision = divide(
        s["tp"], s["tp"] + s["fp"]
    )

    recall = divide(
        s["tp"], s["tp"] + s["fn"]
    )

    report[split] = {
        "samples": n,
        "degraded_samples": s["positives"],
        "degraded_pct": 100 * s["positives"] / n,
        "mean_current_aoi": s["current_aoi_sum"] / n,
        "mean_future_aoi": s["future_aoi_sum"] / n,
        "persistence_baseline": {
            "accuracy": (s["tp"] + s["tn"]) / n,
            "precision": precision,
            "recall": recall,
            "f1": divide(
                2 * precision * recall,
                precision + recall
            ),
            "mae_ms": s["absolute_error"] / n,
            "rmse_ms": (s["squared_error"] / n) ** .5,
            "tp": s["tp"],
            "tn": s["tn"],
            "fp": s["fp"],
            "fn": s["fn"],
        }
    }

output = Path("benchmarks/stage3_eda.json")

output.parent.mkdir(
    parents=True,
    exist_ok=True
)

output.write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))

print(f"\nSaved: {output}")
