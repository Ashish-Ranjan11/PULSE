import random

from src.control_network import (
    make_trace,
    HZ,
    MS,
)

SCENARIOS = (
    "iid",
    "capacity_collapse",
    "burst_loss",
    "combined",
)


def stress_trace(seconds, seed, scenario):

    if scenario not in SCENARIOS:
        raise ValueError("Unknown scenario")

    trace = make_trace(seconds, seed)

    if scenario == "iid":
        return trace

    rng = random.Random(seed ^ 0xFA51)

    output = list(trace)

    for start_s in range(
        5, int(seconds)-3, 7
    ):

        start = (
            start_s * HZ
            + rng.randrange(HZ)
        )

        duration = rng.randint(
            HZ, 3 * HZ
        )

        factor = rng.uniform(.10, .35)

        if scenario in (
            "capacity_collapse",
            "combined"
        ):

            for i in range(
                start,
                min(start+duration, len(output))
            ):

                capacity, delay, drop = output[i]

                output[i] = (
                    capacity * factor,
                    delay,
                    drop
                )

        if scenario in (
            "burst_loss", "combined"
        ):

            loss_duration = rng.randint(
                HZ//4, HZ
            )

            for i in range(
                start,
                min(start+loss_duration, len(output))
            ):

                capacity, delay, drop = output[i]

                output[i] = (
                    capacity,
                    delay,
                    drop or rng.random() < .9
                )

        if scenario == "combined":

            extra_ticks = round(
                rng.uniform(25, 100)/MS
            )

            for i in range(
                start,
                min(start+duration, len(output))
            ):

                capacity, delay, drop = output[i]

                output[i] = (
                    capacity,
                    delay + extra_ticks,
                    drop
                )

    return tuple(output)
