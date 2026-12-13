import argparse
import csv
import gzip
import json

from collections import Counter
from itertools import groupby
from pathlib import Path

from src.telemetry import (
    FIELDS,
    FEATURES,
    TARGETS,
    STEP_MS,
    HISTORY_MS,
    HORIZON_MS,
    THRESHOLD_MS,
    build_examples,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "data/raw/dynamic_packets.csv.gz"
        )
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/processed/features.csv.gz"
        )
    )

    args = parser.parse_args()

    meta_path = args.input.with_name(
        args.input.name + ".manifest.json"
    )

    meta = json.loads(meta_path.read_text())

    count = meta["packets_per_session"]
    hz = meta["hz"]

    duration_ms = count * 1000 / hz

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    split_counts = Counter()
    positive_counts = Counter()
    sessions = set()

    with gzip.open(
        args.input, "rt", newline=""
    ) as source, gzip.open(
        args.output, "wt",
        newline="", compresslevel=3
    ) as destination:

        reader = csv.DictReader(source)

        writer = csv.DictWriter(
            destination,
            fieldnames=FIELDS
        )

        writer.writeheader()

        for session_id, group in groupby(
            reader,
            key=lambda r: r["session_id"]
        ):

            rows = list(group)

            if session_id in sessions:
                raise ValueError(
                    "Repeated noncontiguous session"
                )

            sessions.add(session_id)

            if len(rows) != count:
                raise ValueError(
                    f"Incomplete session: {session_id}"
                )

            split = rows[0]["split"]

            if any(
                row["split"] != split
                for row in rows
            ):
                raise ValueError("Session split mismatch")

            if meta["session_splits"][session_id] != split:
                raise ValueError("Manifest split mismatch")

            for example in build_examples(
                rows,
                duration_ms
            ):

                example["session_id"] = session_id
                example["split"] = split

                for key, value in example.items():
                    if isinstance(value, float):
                        example[key] = round(value, 6)

                writer.writerow(example)

                split_counts[split] += 1

                positive_counts[split] += (
                    example["target_degraded"]
                )

            if len(sessions) % 10 == 0:
                print(
                    f"Processed {len(sessions)}"
                    f"/{meta['sessions']} sessions"
                )

    if len(sessions) != meta["sessions"]:
        raise ValueError("Missing sessions")

    summary = {
        "samples": sum(split_counts.values()),
        "sessions": len(sessions),
        "feature_count": len(FEATURES),
        "features": list(FEATURES),
        "targets": list(TARGETS),
        "step_ms": STEP_MS,
        "history_ms": HISTORY_MS,
        "horizon_ms": HORIZON_MS,
        "degradation_threshold_ms": THRESHOLD_MS,
        "split_counts": dict(split_counts),
        "positive_counts": dict(positive_counts),
        "positive_rate": {
            k: positive_counts[k] / n
            for k, n in split_counts.items()
        },
    }

    report = args.output.with_name(
        args.output.name + ".manifest.json"
    )

    report.write_text(
        json.dumps(summary, indent=2)
    )

    print(json.dumps(summary, indent=2))

    print(
        f"Dataset size: "
        f"{args.output.stat().st_size / 1024**2:.2f} MiB"
    )


if __name__ == "__main__":
    main()
