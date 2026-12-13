from collections import deque

from src.control_network import HZ
from src.arena_world import estimate


RENDER_DELAY_MS = 150

RENDER_DELAY_TICKS = round(
    RENDER_DELAY_MS * HZ / 1000
)


class SnapshotBuffer:

    def __init__(self, capacity=256):

        if capacity < 2:
            raise ValueError("Capacity must be >= 2")

        self.snapshots = deque(maxlen=capacity)

    def push(self, tick, world):

        if (
            self.snapshots
            and tick <= self.snapshots[-1][0]
        ):
            return False

        self.snapshots.append((
            tick,
            {
                player: tuple(state)
                for player, state in world.items()
            }
        ))

        return True

    def sample(self, player, target_tick):

        available = [
            (tick, world[player])
            for tick, world in self.snapshots
            if player in world
        ]

        if not available:
            return None

        if target_tick < available[0][0]:
            return None

        for tick, state in available:

            if tick == target_tick:
                return state[0], state[1], "exact"

        for (t0, s0), (t1, s1) in zip(
            available, available[1:]
        ):

            if t0 < target_tick < t1:

                alpha = (
                    (target_tick-t0)/(t1-t0)
                )

                x = s0[0] + alpha*(s1[0]-s0[0])
                y = s0[1] + alpha*(s1[1]-s0[1])

                return x, y, "interpolated"

        tick, state = available[-1]

        x, y = estimate(
            state, tick, target_tick
        )

        return x, y, "extrapolated"

    def render(self, player, now_tick):

        return self.sample(
            player,
            now_tick-RENDER_DELAY_TICKS
        )
