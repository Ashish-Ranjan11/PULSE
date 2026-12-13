import numpy as np

from src.control_network import (
    HZ, DT, HORIZON, RATES
)

from src.predictive_policy import (
    candidate_matrix,
    select_action,
)


def offered_wire_kbps(
    phase, rate, wire_bytes
):

    packets = (
        int(phase)
        + HORIZON * int(rate)
    ) // HZ

    return (
        packets * wire_bytes * 8
        / (HORIZON * DT * 1000)
    )


class ByteAwarePolicy:

    def __init__(
        self,
        bundle,
        wire_bytes=63,
        mode="risk"
    ):

        if mode not in (
            "absolute",
            "advantage",
            "risk"
        ):
            raise ValueError("Invalid policy mode")

        if wire_bytes <= 0:
            raise ValueError("Invalid packet size")

        self.bundle = bundle
        self.wire_bytes = wire_bytes
        self.mode = mode

    def choose(self, state):

        X = candidate_matrix(
            state,
            self.bundle["features"]
        )

        phase = round(
            state["send_phase"] * HZ
        )

        bandwidth = np.array([
            offered_wire_kbps(
                phase, rate, self.wire_bytes
            )
            for rate in RATES
        ])

        key = (
            "absolute"
            if self.mode == "absolute"
            else "advantage"
        )

        predictions = self.bundle[
            key
        ].booster_.predict(
            X, num_threads=1
        )

        upper = None

        if self.mode == "risk":

            upper = self.bundle[
                "quantile"
            ].booster_.predict(
                X, num_threads=1
            )

        return select_action(
            predictions,
            bandwidth,
            state["previous_rate"],
            upper
        )
