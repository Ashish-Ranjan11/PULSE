from collections import Counter

from src.control_network import RATES


class GuardedPolicy:

    def __init__(
        self,
        optimistic,
        conservative,
        threshold=150,
        recovery_windows=2,
        rate_cap=45
    ):

        if rate_cap not in RATES:
            raise ValueError("Invalid rate cap")

        if threshold <= 0 or recovery_windows < 1:
            raise ValueError("Invalid guard configuration")

        self.optimistic = optimistic
        self.conservative = conservative

        self.threshold = threshold
        self.release_threshold = threshold * 0.7

        self.recovery_windows = recovery_windows
        self.rate_cap = rate_cap

        self.guarded = False
        self.healthy_windows = 0

        self.transitions = 0
        self.decisions = Counter()

    def choose(self, state):

        pressure = max(
            state["reported_aoi_ms"],
            state["reported_silence_ms"],
            state["w500_aoi_max"]
        )

        previous = self.guarded

        if pressure >= self.threshold:

            self.guarded = True
            self.healthy_windows = 0

        elif self.guarded:

            if pressure <= self.release_threshold:

                self.healthy_windows += 1

                if (
                    self.healthy_windows
                    >= self.recovery_windows
                ):

                    self.guarded = False
                    self.healthy_windows = 0

            else:

                self.healthy_windows = 0

        if previous != self.guarded:
            self.transitions += 1

        if self.guarded:

            self.decisions["guarded"] += 1

            proposed = self.conservative(state)

            action = min(
                proposed, self.rate_cap
            )

        else:

            self.decisions["optimistic"] += 1

            action = self.optimistic(state)

        if action not in RATES:
            raise ValueError("Invalid scheduling action")

        return action
