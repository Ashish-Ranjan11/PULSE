import copy
import heapq
import math
import random

from collections import deque

HZ = 180
DT = 1 / HZ
MS = 1000 / HZ

REPORT = 18
FEEDBACK = 18
HORIZON = 90

RATES = (15, 20, 30, 45, 60, 90)

WIRE_BYTES = 284
QUEUE_LIMIT = 12000

PROFILES = {
    "stable": (
        8, 20, 3, 2_000_000, .35, .08, .12
    ),
    "loaded": (
        4, 45, 10, 900_000, .70, .50, .20
    ),
    "congested": (
        3, 90, 25, 500_000, .86, 1.80, .40
    ),
    "recovery": (
        3, 35, 8, 1_200_000, .55, .25, .18
    ),
}

NEXT = {
    "stable": (["loaded"], [1]),
    "loaded": (["stable", "congested"], [.25, .75]),
    "congested": (["recovery"], [1]),
    "recovery": (["stable", "loaded"], [.8, .2]),
}


def make_trace(seconds, seed):

    rng = random.Random(seed)

    state, bad, ar = "stable", False, 0.0

    scale = rng.uniform(.8, 1.2)
    delay_scale = rng.uniform(.85, 1.15)

    rho = math.exp(-DT / .25)

    trace = []

    for k in range(round(seconds * HZ)):

        if (
            k and rng.random()
            < -math.expm1(-DT / PROFILES[state][0])
        ):
            names, weights = NEXT[state]

            state = rng.choices(
                names, weights=weights
            )[0]

        _, base, sd, cap, bg, entry, duration = (
            PROFILES[state]
        )

        if bad:
            bad = not (
                rng.random()
                < -math.expm1(-DT / duration)
            )
        else:
            bad = (
                rng.random()
                < -math.expm1(-DT * entry)
            )

        drop = rng.random() < (.65 if bad else .001)

        ar = (
            rho * ar
            + math.sqrt(1 - rho*rho)
            * rng.gauss(0, 1)
        )

        delay = max(
            0, base * delay_scale + sd * ar
        )

        service = cap * scale * (1-bg) * DT / 8

        trace.append((
            service,
            math.ceil(delay / MS),
            drop
        ))

    return tuple(trace)


class Network:
    wire_bytes = WIRE_BYTES


    def __init__(self, trace):

        self.trace = trace

        self.t = 0
        self.phase = 0
        self.rate = 60

        self.queue = deque()
        self.queue_bytes = 0.0

        self.flight = []

        self.latest = -1
        self.last_arrival = 0

        self.sent = 0
        self.received = 0
        self.stale = 0

        self.queue_drops = 0
        self.channel_drops = 0

        self.reports = deque(maxlen=32)

        self.record()

    def record(self):

        self.reports.append((
            self.t,
            self.aoi(),
            self.received,
            self.stale,
            (self.t-self.last_arrival)*MS
        ))

    def aoi(self):

        return (
            self.t - max(0, self.latest)
        ) * MS

    def fork(self):

        other = copy.copy(self)

        other.queue = deque(self.queue)
        other.flight = list(self.flight)

        other.reports = deque(
            self.reports, maxlen=32
        )

        return other

    def step(self, rate):

        if rate not in RATES:
            raise ValueError("Unsupported rate")

        service, delay, _ = self.trace[self.t]

        self.rate = rate

        # Rate-controlled packet generation.
        self.phase += rate

        if self.phase >= HZ:

            self.phase -= HZ
            self.sent += 1

            if (
                self.queue_bytes + self.wire_bytes
                > QUEUE_LIMIT
            ):
                self.queue_drops += 1

            else:

                self.queue.append((
                    self.t,
                    float(self.wire_bytes)
                ))

                self.queue_bytes += self.wire_bytes

        # FIFO packet serialization.
        while self.queue and service > 0:

            generated, remaining = self.queue[0]

            used = min(service, remaining)

            service -= used
            self.queue_bytes -= used

            if used == remaining:

                self.queue.popleft()

                if self.trace[generated][2]:
                    self.channel_drops += 1

                else:

                    heapq.heappush(
                        self.flight,
                        (
                            self.t + 1 + delay,
                            generated
                        )
                    )

            else:

                self.queue[0] = (
                    generated,
                    remaining-used
                )

                break

        self.queue_bytes = max(
            0.0, self.queue_bytes
        )

        self.t += 1

        # Process receiver arrivals.
        while (
            self.flight
            and self.flight[0][0] <= self.t
        ):

            _, generated = heapq.heappop(
                self.flight
            )

            self.received += 1
            self.last_arrival = self.t

            if generated <= self.latest:
                self.stale += 1

            else:
                self.latest = generated

        if self.t % REPORT == 0:
            self.record()

    def advance(self, rate, ticks):

        for _ in range(ticks):
            self.step(rate)

    def features(self):

        # Sender sees only telemetry reports
        # that have completed the feedback delay.
        visible = [
            r for r in self.reports
            if r[0] <= self.t - FEEDBACK
        ]

        if len(visible) < 21:

            raise ValueError(
                "Insufficient delayed telemetry history"
            )

        last = visible[-1]

        out = {
            "previous_rate": self.rate,
            "send_phase": self.phase / HZ,
            "feedback_age_ms": (
                self.t-last[0]
            ) * MS,
            "reported_aoi_ms": last[1],
            "reported_silence_ms": last[4],
        }

        for prefix, n in [
            ("w500", 5),
            ("w2000", 20)
        ]:

            start = visible[-n-1]

            ages = [
                r[1] for r in visible[-n:]
            ]

            out.update({
                f"{prefix}_aoi_mean":
                    sum(ages)/n,

                f"{prefix}_aoi_max":
                    max(ages),

                f"{prefix}_aoi_change":
                    last[1]-start[1],

                f"{prefix}_received":
                    last[2]-start[2],

                f"{prefix}_stale":
                    last[3]-start[3],
            })

        return out

    def outcome(self, rate):

        if (
            self.t % REPORT
            or self.t + HORIZON > len(self.trace)
        ):
            raise ValueError(
                "Invalid rollout boundary"
            )

        clone = self.fork()

        clone.advance(rate, HORIZON)

        ages = [
            r[1] for r in clone.reports
            if r[0] > self.t
        ]

        assert len(ages) == HORIZON // REPORT

        return {
            "target_mean_aoi":
                sum(ages)/len(ages),

            "target_max_aoi":
                max(ages),

            "target_degraded":
                int(max(ages) >= 250),

            "target_wire_bps": (
                (clone.sent-self.sent)
                * self.wire_bytes * 8
                / (HORIZON * DT)
            ),

            "target_drops": (
                clone.queue_drops
                + clone.channel_drops
                - self.queue_drops
                - self.channel_drops
            ),
        }
