import argparse
import csv
import gzip
import json
import random

from collections import Counter
from pathlib import Path
from src.dynamic_network import FIELDS, PROFILES, simulate_session


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--sessions", type=int, default=200)
    p.add_argument("--count", type=int, default=6000)
    p.add_argument("--hz", type=int, default=60)
    p.add_argument("--seed", type=int, default=2026)

    p.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/dynamic_packets.csv.gz")
    )

    a = p.parse_args()

    if a.sessions < 10 or min(a.count, a.hz) < 1:
        p.error("At least 10 sessions and positive count/hz required")

    a.output.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(a.seed)

    ids = list(range(a.sessions))
    rng.shuffle(ids)

    train_end = int(.7 * a.sessions)
    val_end = int(.85 * a.sessions)

    splits = {
        i: "train" if j < train_end
        else "validation" if j < val_end
        else "test"
        for j, i in enumerate(ids)
    }

    seeds = rng.sample(range(2**32), a.sessions)

    states = Counter()
    drops = Counter()
    lost = 0

    with gzip.open(
        a.output,
        "wt",
        newline="",
        compresslevel=3
    ) as f:

        w = csv.DictWriter(
            f,
            fieldnames=(*FIELDS, "split")
        )

        w.writeheader()

        for i, seed in enumerate(seeds):

            for row in simulate_session(
                i,
                a.count,
                a.hz,
                seed
            ):
                row["split"] = splits[i]

                w.writerow(row)

                states[row["network_state"]] += 1
                lost += row["lost"]

                if row["lost"]:
                    drops[row["drop_reason"]] += 1

            if (i + 1) % 10 == 0 or i + 1 == a.sessions:
                print(f"Sessions: {i+1}/{a.sessions}")

    total = a.sessions * a.count

    manifest = {
        "sessions": a.sessions,
        "packets": total,
        "hz": a.hz,
        "packets_per_session": a.count,
        "master_seed": a.seed,
        "session_seeds": seeds,
        "session_splits": splits,
        "split_counts": dict(Counter(splits.values())),
        "state_counts": dict(states),
        "drop_counts": dict(drops),
        "loss_pct": 100 * lost / total,
        "profiles": PROFILES
    }

    meta = a.output.with_name(
        a.output.name + ".manifest.json"
    )

    meta.write_text(json.dumps(manifest, indent=2))

    print(json.dumps({
        k: manifest[k]
        for k in (
            "packets",
            "split_counts",
            "state_counts",
            "drop_counts",
            "loss_pct"
        )
    }, indent=2))

    print(
        f"Dataset: {a.output} "
        f"({a.output.stat().st_size/1024**2:.2f} MiB)"
    )

    print(f"Manifest: {meta}")


if __name__ == "__main__":
    main()
