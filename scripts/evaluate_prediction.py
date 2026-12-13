import argparse
import csv
import math
import statistics

from pathlib import Path

p = argparse.ArgumentParser()

p.add_argument(
    "--root",
    type=Path,
    required=True
)

a = p.parse_args()

truth = {}

with (a.root/"truth.csv").open() as f:

    for r in csv.DictReader(f):

        truth[
            int(r["tick"]), int(r["player"])
        ] = tuple(
            float(r[k])
            for k in ("x", "y", "vx", "vy")
        )

for path in sorted(
    a.root.glob("client*.csv")
):

    baseline = []
    predicted = []

    moving_baseline = []
    moving_predicted = []

    with path.open() as f:

        for r in csv.DictReader(f):

            tick = int(r["sample_tick"])
            player = int(r["player"])

            if tick < 450:
                continue

            if player != int(r["observer"]):
                continue

            if not r.get("pred_x"):
                continue

            actual = truth.get((tick, player))

            if actual is None:
                continue

            x, y, vx, vy = actual

            old = math.hypot(
                float(r["estimate_x"])-x,
                float(r["estimate_y"])-y
            )

            new = math.hypot(
                float(r["pred_x"])-x,
                float(r["pred_y"])-y
            )

            baseline.append(old)
            predicted.append(new)

            if math.hypot(vx, vy) > 0.01:
                moving_baseline.append(old)
                moving_predicted.append(new)

    print(f"\n===== {path.name} =====")

    for label, old, new in [
        ("All samples", baseline, predicted),
        ("Moving samples", moving_baseline, moving_predicted)
    ]:

        if not old:

            print(label, ": No eligible samples")
            continue

        before = statistics.mean(old)
        after = statistics.mean(new)

        print(label)
        print("Samples:", len(old))
        print(f"Baseline error: {before*100:.3f} cm")
        print(f"Predicted error: {after*100:.3f} cm")

        if before > 0:

            gain = 100*(before-after)/before

            print(f"Improvement: {gain:+.2f}%")
