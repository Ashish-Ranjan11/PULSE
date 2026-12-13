import numpy as np

from src.control_network import (
    RATES, HZ, HORIZON, DT, WIRE_BYTES
)

REFERENCE = 20
BANDWIDTH_WEIGHT = .25
RISK_WEIGHT = .10
SWITCH_WEIGHT = 2.0


def offered_kbps(phase, rate):

    packets = (
        int(phase) + HORIZON * int(rate)
    ) // HZ

    return (
        packets * WIRE_BYTES * 8
        / (HORIZON * DT * 1000)
    )


def candidate_matrix(state, features):

    return np.asarray([
        [
            rate if f == "action_hz"
            else state[f]
            for f in features
        ]
        for rate in RATES
    ], dtype=float)


def select_action(
    predicted,
    bandwidth,
    previous,
    upper=None
):

    costs = (
        np.asarray(predicted, dtype=float)
        + BANDWIDTH_WEIGHT
        * np.asarray(bandwidth, dtype=float)
    )

    if upper is not None:

        costs += RISK_WEIGHT * np.maximum(
            np.asarray(upper) - 250,
            0
        )

        costs += SWITCH_WEIGHT * (
            np.abs(np.asarray(RATES) - previous)
            / 15
        )

    if not np.isfinite(costs).all():
        raise ValueError("Nonfinite action costs")

    return RATES[int(np.argmin(costs))]


class PredictivePolicy:

    def __init__(self, bundle, mode="advantage"):

        if mode not in ("absolute", "advantage", "risk"):
            raise ValueError("Unsupported policy mode")

        self.bundle = bundle
        self.mode = mode

    def choose(self, state):

        X = candidate_matrix(
            state,
            self.bundle["features"]
        )

        phase = round(
            state["send_phase"] * HZ
        )

        bandwidth = [
            offered_kbps(phase, r)
            for r in RATES
        ]

        key = (
            "absolute"
            if self.mode == "absolute"
            else "advantage"
        )

        pred = self.bundle[key].booster_.predict(
            X,
            num_threads=1
        )

        upper = None

        if self.mode == "risk":

            upper = self.bundle[
                "quantile"
            ].booster_.predict(
                X,
                num_threads=1
            )

        return select_action(
            pred,
            bandwidth,
            state["previous_rate"],
            upper
        )


def reactive_policy(state):

    age = state["reported_aoi_ms"]
    silence = state["reported_silence_ms"]

    if age >= 250 or silence >= 200:
        return 20

    if age >= 120:
        return 30

    return 60


def aimd_policy(state):

    previous = state["previous_rate"]

    if (
        state["reported_aoi_ms"] >= 200
        or state["reported_silence_ms"] >= 150
    ):

        target = max(
            RATES[0], previous * .5
        )

        return min(
            RATES,
            key=lambda r: abs(r-target)
        )

    index = RATES.index(previous)

    return RATES[
        min(index+1, len(RATES)-1)
    ]
