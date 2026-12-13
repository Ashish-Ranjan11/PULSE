import argparse
import json

from pathlib import Path

import numpy as np
import pandas as pd

from src.control_network import HZ, REPORT

WARMUP = 450


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--root", type=Path,
        default=Path(
            "benchmarks/stage6c/bot_run"
        )
    )

    a = p.parse_args()

    server = json.loads(
        (a.root/"server.json").read_text()
    )

    truth = pd.read_csv(
        a.root/"truth.csv"
    ).rename(columns={
        "tick": "sample_tick",
        "x": "true_x",
        "y": "true_y"
    })

    decisions = pd.read_csv(
        a.root/"decisions.csv"
    )

    report = {}

    for path in sorted(
        a.root.glob("client*.csv")
    ):

        client = pd.read_csv(path)

        if client.empty:

            print(
                f"{path.name}: no snapshots logged"
            )

            continue

        observers = client.observer.unique()

        if len(observers) != 1:
            raise ValueError("Invalid observer log")

        observer = int(observers[0])

        policy = server["players"][
            str(observer)
        ]["policy"]

        # Evaluate remote players, not self.
        client = client[
            (client.observer != client.player)
            & (client.sample_tick >= WARMUP)
        ].copy()

        if client.empty:
            print(f"{path.name}: no eligible remote samples")
            continue

        merged = client.merge(
            truth[[
                "sample_tick", "player",
                "true_x", "true_y"
            ]],
            on=["sample_tick", "player"],
            how="left",
            validate="many_to_one",
            indicator=True
        )

        matched = merged[
            merged["_merge"] == "both"
        ].copy()

        if matched.empty:
            raise ValueError(
                "No matching ground truth"
            )

        hold = np.hypot(
            matched.hold_x-matched.true_x,
            matched.hold_y-matched.true_y
        )

        dr = np.hypot(
            matched.estimate_x-matched.true_x,
            matched.estimate_y-matched.true_y
        )

        d = decisions[
            decisions.player == observer
        ]

        r = {
            "observer": observer,
            "policy": policy,

            "position_samples": len(matched),

            "unmatched_samples":
                len(merged)-len(matched),

            "unique_sample_ticks":
                int(matched.sample_tick.nunique()),

            "nominal_sample_ticks":
                int(
                    (server["seconds"]*HZ-WARMUP)
                    / REPORT
                ),

            "mean_aoi_ms":
                float(matched.aoi_ms.mean()),

            "p95_aoi_ms":
                float(np.percentile(
                    matched.aoi_ms, 95
                )),

            "hold_mae_m":
                float(hold.mean()),

            "dr_mae_m":
                float(dr.mean()),

            "dr_p95_m":
                float(np.percentile(dr, 95)),

            "decision_p95_ms": (
                float(np.percentile(
                    d.decision_ms, 95
                ))
                if len(d) else None
            ),

            "fallbacks":
                int(d.fallback.sum()),

            "actions": {
                str(k): int(v)
                for k, v in
                d.rate.value_counts().items()
            },
        }

        report[str(observer)] = r

        print(
            f"\nPLAYER {observer} | {policy}"
        )

        print(json.dumps(r, indent=2))

    (a.root/"gameplay_metrics.json").write_text(
        json.dumps(
            report, indent=2,
            allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
