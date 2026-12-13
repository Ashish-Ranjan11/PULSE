import math
import random

# dwell_s, propagation_ms, jitter_sd_ms, capacity_bps,
# background_fraction, bad_entries_per_s, bad_duration_s

PROFILES = {
    "stable":    (8, 20, 3, 2_000_000, .35, .08, .12),
    "loaded":    (4, 45, 10, 900_000, .70, .50, .20),
    "congested": (3, 90, 25, 500_000, .86, 1.80, .40),
    "recovery":  (3, 35, 8, 1_200_000, .55, .25, .18),
}

NEXT = {
    "stable": (["loaded"], [1]),
    "loaded": (["stable", "congested"], [.25, .75]),
    "congested": (["recovery"], [1]),
    "recovery": (["stable", "loaded"], [.8, .2]),
}

FIELDS = (
    "session_id",
    "seq",
    "sent_ms",
    "arrival_ms",
    "payload_bytes",
    "lost",
    "drop_reason",
    "network_state",
    "burst_bad",
    "queue_bytes",
    "queue_delay_ms",
    "residual_bps",
)


def simulate_session(
    session_id,
    count=6000,
    hz=60,
    seed=42,
    payload_bytes=256,
    queue_limit_bytes=12000,
):
    if (
        min(count, hz, payload_bytes) <= 0
        or queue_limit_bytes < payload_bytes
    ):
        raise ValueError("Invalid simulation parameters")

    rng = random.Random(seed)
    dt = 1 / hz

    state = "stable"
    bad = False
    ar = 0.0
    backlog = 0.0
    previous_rate = 0.0

    capacity_scale = rng.uniform(.8, 1.2)
    delay_scale = rng.uniform(.85, 1.15)

    rho = math.exp(-dt / .25)

    for seq in range(count):
        sent = seq * dt * 1000

        # Drain the queue between transmissions.
        backlog = max(
            0.0,
            backlog - previous_rate * dt / 8
        )

        # Markov network state transition.
        dwell = PROFILES[state][0]

        if seq and rng.random() < -math.expm1(-dt / dwell):
            states, weights = NEXT[state]
            state = rng.choices(states, weights=weights)[0]

        _, base, sd, capacity, bg, entry, duration = PROFILES[state]

        residual = capacity * capacity_scale * (1 - bg)
        previous_rate = residual

        # Gilbert-Elliott-style burst loss channel.
        if bad:
            bad = not (
                rng.random() < -math.expm1(-dt / duration)
            )
        else:
            bad = (
                rng.random() < -math.expm1(-dt * entry)
            )

        path_drop = rng.random() < (.65 if bad else .001)

        # Temporally correlated propagation delay.
        ar = (
            rho * ar
            + math.sqrt(1 - rho**2) * rng.gauss(0, 1)
        )

        propagation = max(
            0.0,
            base * delay_scale + sd * ar
        )

        queue_delay = backlog * 8000 / residual

        reason = ""
        arrival = None

        # Finite-capacity queue.
        if backlog + payload_bytes > queue_limit_bytes:
            reason = "queue_overflow"

        else:
            backlog += payload_bytes

            if path_drop:
                reason = "burst_channel"
            else:
                transmission = payload_bytes * 8000 / residual

                arrival = (
                    sent
                    + queue_delay
                    + transmission
                    + propagation
                )

        yield dict(zip(FIELDS, (
            session_id,
            seq,
            sent,
            arrival,
            payload_bytes,
            int(bool(reason)),
            reason,
            state,
            int(bad),
            backlog,
            queue_delay,
            residual,
        )))
