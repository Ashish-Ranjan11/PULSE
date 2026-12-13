"""Causal receiver-side telemetry and forecasting targets."""

import math
from bisect import bisect_right
from statistics import mean, pstdev


STEP_MS = 100
HISTORY_MS = 2000
HORIZON_MS = 500
THRESHOLD_MS = 250


WINDOW_FEATURES = (
    "received_count",
    "stale_count",
    "stale_fraction",
    "delay_mean",
    "delay_std",
    "delay_p95",
    "delay_max",
    "jitter_mean",
    "interarrival_mean",
    "interarrival_max",
    "aoi_mean",
    "aoi_max",
    "aoi_change",
)

FEATURES = (
    "current_aoi",
    "silence_ms",
    "has_received",
) + tuple(
    f"{prefix}_{name}"
    for prefix in ("w500", "w2000")
    for name in WINDOW_FEATURES
)

TARGETS = (
    "target_mean_aoi",
    "target_max_aoi",
    "target_degraded",
)

FIELDS = (
    "session_id",
    "split",
    "time_ms",
) + FEATURES + TARGETS


def safe_mean(values):
    return mean(values) if values else 0.0


def percentile(values, q):

    if not values:
        return 0.0

    values = sorted(values)
    index = (len(values) - 1) * q

    lo = math.floor(index)
    hi = math.ceil(index)

    return (
        values[lo]
        + (values[hi] - values[lo]) * (index - lo)
    )


def prepare_arrivals(rows):

    events = sorted(
        (
            float(r["arrival_ms"]),
            int(r["seq"]),
            float(r["sent_ms"]),
        )
        for r in rows
        if r["arrival_ms"] not in ("", None)
    )

    latest_seq = -1
    arrivals = []

    for arrival, seq, sent in events:

        if arrival < sent:
            raise ValueError("Arrival precedes transmission")

        stale = int(seq <= latest_seq)
        latest_seq = max(latest_seq, seq)

        arrivals.append((
            arrival,
            seq,
            sent,
            arrival - sent,
            stale,
        ))

    return arrivals


def sample_receiver(events, duration_ms):

    snapshots = []

    index = 0
    latest_seq = -1

    # Assume an initial state generated at time zero.
    freshest_sent = 0.0
    last_arrival = 0.0

    for t in range(0, int(duration_ms), STEP_MS):

        while (
            index < len(events)
            and events[index][0] <= t
        ):

            arrival, seq, sent, _, _ = events[index]

            last_arrival = arrival

            if seq > latest_seq:
                latest_seq = seq
                freshest_sent = sent

            index += 1

        snapshots.append({
            "time_ms": t,
            "current_aoi": t - freshest_sent,
            "silence_ms": t - last_arrival,
            "has_received": int(latest_seq >= 0),
        })

    return snapshots


def window_features(events, ages):

    delays = [e[3] for e in events]

    stale = sum(e[4] for e in events)

    jitter = [
        abs(b - a)
        for a, b in zip(delays, delays[1:])
    ]

    times = [e[0] for e in events]

    gaps = [
        b - a
        for a, b in zip(times, times[1:])
    ]

    return {
        "received_count": len(events),
        "stale_count": stale,
        "stale_fraction": (
            stale / len(events) if events else 0.0
        ),
        "delay_mean": safe_mean(delays),
        "delay_std": (
            pstdev(delays) if len(delays) > 1 else 0.0
        ),
        "delay_p95": percentile(delays, .95),
        "delay_max": max(delays, default=0.0),
        "jitter_mean": safe_mean(jitter),
        "interarrival_mean": safe_mean(gaps),
        "interarrival_max": max(gaps, default=0.0),
        "aoi_mean": safe_mean(ages),
        "aoi_max": max(ages, default=0.0),
        "aoi_change": ages[-1] - ages[0],
    }


def build_examples(rows, duration_ms):

    events = prepare_arrivals(rows)
    event_times = [e[0] for e in events]

    snapshots = sample_receiver(
        events,
        duration_ms
    )

    ages = [
        s["current_aoi"]
        for s in snapshots
    ]

    history_steps = HISTORY_MS // STEP_MS
    future_steps = HORIZON_MS // STEP_MS

    for i in range(
        history_steps,
        len(snapshots) - future_steps
    ):

        current = snapshots[i]
        t = current["time_ms"]

        example = dict(current)

        right = bisect_right(event_times, t)

        for window, prefix in (
            (500, "w500"),
            (2000, "w2000"),
        ):

            left = bisect_right(
                event_times,
                t - window
            )

            historical_ages = ages[
                i - window // STEP_MS + 1 : i + 1
            ]

            features = window_features(
                events[left:right],
                historical_ages
            )

            example.update({
                f"{prefix}_{k}": v
                for k, v in features.items()
            })

        # Future observations are used ONLY for labels.
        future_ages = ages[
            i + 1 : i + 1 + future_steps
        ]

        example["target_mean_aoi"] = mean(future_ages)

        example["target_max_aoi"] = max(future_ages)

        example["target_degraded"] = int(
            max(future_ages) >= THRESHOLD_MS
        )

        yield example
