import numpy as np

from src.control_network import RATES, HZ

from src.predictive_policy import (
    candidate_matrix,
    offered_kbps,
    BANDWIDTH_WEIGHT,
    RISK_WEIGHT,
    SWITCH_WEIGHT,
)


class AblationPolicy:

    def __init__(
        self,
        bundle,
        risk_weight=0.0,
        switch_weight=0.0
    ):

        self.bundle = bundle
        self.risk_weight = risk_weight
        self.switch_weight = switch_weight

    def choose(self, state):

        X = candidate_matrix(
            state,
            self.bundle["features"]
        )

        phase = round(
            state["send_phase"] * HZ
        )

        bandwidth = np.array([
            offered_kbps(phase, r)
            for r in RATES
        ])

        advantage = self.bundle[
            "advantage"
        ].booster_.predict(
            X, num_threads=1
        )

        cost = (
            advantage
            + BANDWIDTH_WEIGHT * bandwidth
        )

        if self.risk_weight:

            upper = self.bundle[
                "quantile"
            ].booster_.predict(
                X, num_threads=1
            )

            cost += (
                self.risk_weight
                * np.maximum(upper - 250, 0)
            )

        if self.switch_weight:

            cost += (
                self.switch_weight
                * np.abs(
                    np.asarray(RATES)
                    - state["previous_rate"]
                ) / 15
            )

        if not np.isfinite(cost).all():
            raise ValueError("Invalid action cost")

        return RATES[int(np.argmin(cost))]


def threshold_policy(
    state, threshold=100, hysteresis=0
):

    age = state["reported_aoi_ms"]
    previous = state["previous_rate"]

    if age >= threshold + hysteresis:
        return 20

    if age < threshold - hysteresis:
        return 30

    if previous in (20, 30):
        return previous

    return 20 if age >= threshold else 30
