from collections import deque

from src.arena_world import move
from src.control_network import HZ


class LocalPrediction:

    def __init__(self):

        self.history = deque()
        self.anchor_tick = -1
        self.anchor_state = None
        self.ack = -1

    def record(self, tick, sequence, direction):

        effective_tick = tick + 1

        if self.history:
            previous = self.history[-1]

            if sequence <= previous[1]:
                raise ValueError("Nonmonotonic input")

            if effective_tick < previous[0]:
                raise ValueError("Nonmonotonic tick")

        self.history.append((
            effective_tick,
            sequence,
            tuple(direction)
        ))

    def reconcile(self, tick, state, ack=-1):

        if tick <= self.anchor_tick:
            return False

        self.anchor_tick = tick
        self.anchor_state = tuple(state)
        self.ack = max(self.ack, ack)

        # Preserve the most recent direction
        # at the authoritative snapshot boundary.
        while (
            len(self.history) > 1
            and self.history[1][0] <= tick
        ):
            self.history.popleft()

        return True

    def position(self, now_tick):

        if self.anchor_state is None:
            return None

        state = self.anchor_state

        # Bound replay during extended outages.
        end = min(
            now_tick,
            self.anchor_tick + 10 * HZ
        )

        commands = iter(self.history)
        command = next(commands, None)

        direction = (0, 0)

        for tick in range(
            self.anchor_tick + 1,
            end + 1
        ):

            while (
                command is not None
                and command[0] <= tick
            ):

                direction = command[2]
                command = next(commands, None)

            state = move(state, direction)

        return state[0], state[1]
