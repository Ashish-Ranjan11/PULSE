import json

from pathlib import Path

from src.native_policy import NativeBooster

from src.control_network import (
    Network, RATES, HZ
)

from src.predictive_policy import (
    candidate_matrix,
    select_action,
)

from src.byte_aware_policy import (
    offered_wire_kbps
)


SIZES = (50, 63, 76, 89, 284)


def sized_network(wire_bytes):

    if wire_bytes <= 0:
        raise ValueError("Invalid packet size")

    return type(
        f"Network{wire_bytes}",
        (Network,),
        {"wire_bytes": wire_bytes}
    )


def size_features(state, wire_bytes):

    return {
        **state,
        "wire_bytes": float(wire_bytes),
        "previous_wire_kbps": (
            state["previous_rate"]
            * wire_bytes * 8 / 1000
        ),
    }


class SizeAwarePolicy:

    def __init__(self, root, wire_bytes):

        root = Path(root)

        meta = json.loads(
            (root/"model_manifest.json").read_text()
        )

        if wire_bytes not in meta["wire_sizes"]:
            raise ValueError("Untrained packet size")

        self.features = meta["features"]
        self.wire_bytes = wire_bytes

        self.model = NativeBooster(
            root/"size_advantage.txt",
            len(self.features)
        )

    def choose(self, state):

        X = candidate_matrix(
            size_features(
                state, self.wire_bytes
            ),
            self.features
        )

        advantage = self.model.predict(
            X, num_threads=1
        )

        phase = round(
            state["send_phase"] * HZ
        )

        bandwidth = [

            offered_wire_kbps(
                phase,
                rate,
                self.wire_bytes
            )

            for rate in RATES
        ]

        return select_action(
            advantage,
            bandwidth,
            state["previous_rate"]
        )
