import argparse
import csv
import math
import statistics
import json

from pathlib import Path
from collections import Counter


p = argparse.ArgumentParser()

p.add_argument(
    "--root", type=Path, required=True
)

a = p.parse_args()

if not (a.root/"server.json").exists():
    raise RuntimeError("Experiment is incomplete")

truth = {}

with (a.root/"truth.csv").open() as f:

    for r in csv.DictReader(f):

        truth[
            int(r["tick"]),
            int(r["player"])
        ] = (
            float(r["x"]),
            float(r["y"])
        )


def error(x, y, target):

    return math.hypot(
        x-target[0],
        y-target[1]
    )


def summarize(values):

    if not values:
        return None

    ordered = sorted(values)

    i = max(
        0, math.ceil(.95*len(ordered))-1
    )

    return {
        "mean_cm":
            100*statistics.mean(values),
        "p95_cm":
            100*ordered[i]
    }


report = {}

for path in sorted(
    a.root.glob("client*.csv")
):

    baseline = []
    interpolated_current = []
    interpolated_delayed = []

    modes = Counter()
    eligible = 0

    with path.open() as f:

        for r in csv.DictReader(f):

            tick = int(r["sample_tick"])
            player = int(r["player"])

            if tick < 450:
                continue

            if player == int(r["observer"]):
                continue

            eligible += 1

            if not r.get("interp_x"):
                continue

            target_tick = int(
                r["interp_target_tick"]
            )

            current = truth.get(
                (tick, player)
            )

            delayed = truth.get(
                (target_tick, player)
            )

            if current is None or delayed is None:
                continue

            x = float(r["interp_x"])
            y = float(r["interp_y"])

            baseline.append(
                error(
                    float(r["estimate_x"]),
                    float(r["estimate_y"]),
                    current
                )
            )

            interpolated_current.append(
                error(x, y, current)
            )

            interpolated_delayed.append(
                error(x, y, delayed)
            )

            modes[r["interp_mode"]] += 1

    result = {
        "eligible_samples": eligible,
        "matched_samples": len(baseline),
        "coverage_pct": (
            100*len(baseline)/eligible
            if eligible else None
        ),
        "reconstruction_modes": dict(modes),
        "dead_reckoning_current":
            summarize(baseline),
        "buffered_render_current":
            summarize(interpolated_current),
        "buffered_render_delayed":
            summarize(interpolated_delayed),
    }

    report[path.name] = result

    print(f"\n===== {path.name} =====")
    print(json.dumps(result, indent=2))

(a.root/"interpolation_metrics.json").write_text(
    json.dumps(report, indent=2)
)

print("\nINTERPOLATION EVALUATION COMPLETE")
