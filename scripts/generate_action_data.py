import argparse
import csv
import gzip
import json
import random

from collections import Counter, defaultdict
from pathlib import Path

from src.control_network import (
    Network,
    make_trace,
    RATES,
    HZ,
    HORIZON,
    MS,
)


def cost(row):

    return (
        row["target_mean_aoi"]
        + .25 * row["target_wire_bps"]/1000
    )


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--sessions", type=int, default=120
    )

    p.add_argument(
        "--seconds", type=int, default=60
    )

    p.add_argument(
        "--seed", type=int, default=51026
    )

    p.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/processed/action_features.csv.gz"
        )
    )

    a = p.parse_args()

    if a.sessions < 10 or a.seconds < 5:
        p.error(
            "At least 10 sessions and 5 seconds required"
        )

    a.output.parent.mkdir(
        parents=True, exist_ok=True
    )

    rng = random.Random(a.seed)

    ids = list(range(a.sessions))

    rng.shuffle(ids)

    splits = {
        sid: (
            "train" if j < int(.7*a.sessions)
            else "validation"
            if j < int(.85*a.sessions)
            else "test"
        )
        for j, sid in enumerate(ids)
    }

    seeds = rng.sample(
        range(2**32), a.sessions
    )

    counts = Counter()
    sums = defaultdict(Counter)
    checkpoints = Counter()

    writer = None

    with gzip.open(
        a.output,
        "wt",
        newline="",
        compresslevel=3
    ) as f:

        for sid, seed in enumerate(seeds):

            split = splits[sid]

            net = Network(
                make_trace(a.seconds, seed)
            )

            policy = random.Random(
                seed ^ 0x51A51A
            )

            # 2.5-second telemetry warm-up.
            net.advance(60, 450)

            while (
                net.t + HORIZON
                <= len(net.trace)
            ):

                feat = net.features()

                rows = []

                for rate in RATES:

                    row = dict(
                        session_id=sid,
                        split=split,
                        time_ms=net.t*MS,
                        **feat,
                        action_hz=rate,
                        **net.outcome(rate)
                    )

                    if writer is None:

                        writer = csv.DictWriter(
                            f,
                            fieldnames=list(row)
                        )

                        writer.writeheader()

                    writer.writerow(row)

                    counts[split] += 1

                    rows.append(row)

                checkpoints[split] += 1

                # Keep test outcomes out of
                # exploratory benchmark summaries.
                if split != "test":

                    for row in rows:

                        s = sums[(
                            split,
                            str(row["action_hz"])
                        )]

                        s.update({
                            "aoi":
                                row["target_mean_aoi"],

                            "kbps":
                                row["target_wire_bps"]/1000,

                            "cost":
                                cost(row),

                            "degraded":
                                row["target_degraded"]
                        })

                    best = min(rows, key=cost)

                    s = sums[(split, "oracle")]

                    s.update({
                        "aoi":
                            best["target_mean_aoi"],

                        "kbps":
                            best["target_wire_bps"]/1000,

                        "cost":
                            cost(best),

                        "degraded":
                            best["target_degraded"]
                    })

                # Explore multiple rate histories.
                net.advance(
                    policy.choice(RATES),
                    HORIZON
                )

            if (
                (sid+1) % 10 == 0
                or sid+1 == a.sessions
            ):

                print(
                    f"Sessions {sid+1}/{a.sessions}",
                    flush=True
                )

    summary = {
        split: {
            name: {
                k: v/checkpoints[split]
                for k, v in s.items()
            }
            for (sp, name), s in sums.items()
            if sp == split
        }
        for split in ("train", "validation")
    }

    meta = {
        "sessions": a.sessions,
        "seconds": a.seconds,
        "seed": a.seed,
        "session_seeds": seeds,
        "session_splits": splits,
        "rows": sum(counts.values()),
        "split_rows": dict(counts),
        "checkpoints": dict(checkpoints),
        "rates": list(RATES),
        "cost_definition":
            "mean_aoi_ms + 0.25 ms per kbps "
            "of offered forward traffic",
        "one_step_summary": summary,
        "model_features": list(feat)+["action_hz"],
    }

    a.output.with_name(
        a.output.name+".manifest.json"
    ).write_text(
        json.dumps(meta, indent=2)
    )

    print(json.dumps({
        k: v for k, v in meta.items()
        if k not in (
            "session_seeds",
            "session_splits"
        )
    }, indent=2))


if __name__ == "__main__":
    main()
