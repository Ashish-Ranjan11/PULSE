import heapq
import socket
import time

from collections import deque
from contextlib import ExitStack

import numpy as np

from src.control_network import (
    Network, HZ, DT, MS,
    REPORT, FEEDBACK, HORIZON,
    RATES, WIRE_BYTES, QUEUE_LIMIT,
)

from src.udp_protocol import (
    encode_snapshot,
    decode_snapshot,
    encode_report,
    decode_report,
)

from src.game_state import (
    world_state,
    reconstruction_errors,
)

from src.predictive_policy import (
    BANDWIDTH_WEIGHT,
)


WARMUP = 450


def endpoint(stack):

    sock = stack.enter_context(
        socket.socket(
            socket.AF_INET,
            socket.SOCK_DGRAM
        )
    )

    sock.bind(("127.0.0.1", 0))
    sock.settimeout(.25)

    return sock


def exchange(source, destination, packet):

    source.sendto(
        packet,
        destination.getsockname()
    )

    data, address = destination.recvfrom(2048)

    if address != source.getsockname():
        raise RuntimeError(
            "Unexpected UDP source"
        )

    return data


class Sender:

    def __init__(self):

        self.t = 0
        self.phase = 0
        self.rate = 60
        self.reports = deque(maxlen=32)

    # Reuse the same feature definition
    # as the training simulator.
    features = Network.features

    def accept_report(self, packet):

        tick, latest, received, stale, last = (
            decode_report(packet)
        )

        self.reports.append((
            tick,
            (tick-max(0, latest))*MS,
            received,
            stale,
            (tick-last)*MS,
        ))


def run(trace, policy, realtime=False):

    if len(trace) < WARMUP + HORIZON:
        raise ValueError("Trace too short")

    sender = Sender()

    queue = deque()
    flight = []
    feedback = deque()

    queue_bytes = 0.0

    sent = received = stale = 0
    queue_drops = channel_drops = 0

    latest = -1
    last_arrival = 0

    # Both sides start with a known initial state.
    snapshot = (0, *world_state(0))

    ages = []
    hold_errors = []
    dr_errors = []
    decision_times = []
    lateness = []
    actions = []

    end = WARMUP + (
        (len(trace)-WARMUP)//HORIZON
    )*HORIZON

    with ExitStack() as stack:

        server_sock = endpoint(stack)
        relay_sock = endpoint(stack)
        client_sock = endpoint(stack)

        def send_feedback(tick):

            packet = encode_report(
                tick, latest,
                received, stale,
                last_arrival
            )

            data = exchange(
                client_sock,
                relay_sock,
                packet
            )

            feedback.append((
                tick + FEEDBACK,
                data
            ))

        send_feedback(0)

        wall_start = time.perf_counter()

        for k in range(end):

            sender.t = k

            if (
                k >= WARMUP
                and (k-WARMUP) % HORIZON == 0
            ):

                if k == WARMUP:
                    initial_sent = sent

                start = time.perf_counter_ns()

                rate = policy(
                    sender.features()
                )

                if rate not in RATES:
                    raise ValueError(
                        "Invalid transmission rate"
                    )

                decision_times.append(
                    (
                        time.perf_counter_ns()-start
                    )/1e6
                )

                sender.rate = rate
                actions.append(rate)

            service, delay, _ = trace[k]

            sender.phase += sender.rate

            if sender.phase >= HZ:

                sender.phase -= HZ
                sent += 1

                payload = encode_snapshot(
                    k, *world_state(k)
                )

                data = exchange(
                    server_sock,
                    relay_sock,
                    payload
                )

                generated = decode_snapshot(data)[0]

                if (
                    queue_bytes + WIRE_BYTES
                    > QUEUE_LIMIT
                ):
                    queue_drops += 1

                else:

                    queue.append((
                        generated,
                        float(WIRE_BYTES),
                        data
                    ))

                    queue_bytes += WIRE_BYTES

            # Impairment relay serialization.
            while queue and service > 0:

                generated, remaining, data = (
                    queue[0]
                )

                used = min(
                    remaining, service
                )

                service -= used
                queue_bytes -= used

                if used == remaining:

                    queue.popleft()

                    if trace[generated][2]:

                        channel_drops += 1

                    else:

                        heapq.heappush(
                            flight,
                            (
                                k+1+delay,
                                generated,
                                data
                            )
                        )

                else:

                    queue[0] = (
                        generated,
                        remaining-used,
                        data
                    )

                    break

            queue_bytes = max(
                0.0, queue_bytes
            )

            now = k+1

            if realtime:

                deadline = (
                    wall_start + now*DT
                )

                remaining = (
                    deadline-time.perf_counter()
                )

                if remaining > 0:
                    time.sleep(remaining)

            sender.t = now

            # Deliver packets through actual UDP.
            while (
                flight and flight[0][0] <= now
            ):

                _, _, data = heapq.heappop(
                    flight
                )

                packet = exchange(
                    relay_sock,
                    client_sock,
                    data
                )

                received += 1
                last_arrival = now

                state = decode_snapshot(packet)

                if state[0] <= latest:

                    stale += 1

                else:

                    latest = state[0]
                    snapshot = state

            if now % REPORT == 0:

                send_feedback(now)

                if now > WARMUP:

                    ages.append(
                        (now-max(0, latest))*MS
                    )

                    hold, dr = (
                        reconstruction_errors(
                            snapshot, now
                        )
                    )

                    hold_errors.append(hold)
                    dr_errors.append(dr)

            # Deliver delayed telemetry to sender.
            while (
                feedback
                and feedback[0][0] <= now
            ):

                _, data = feedback.popleft()

                packet = exchange(
                    relay_sock,
                    server_sock,
                    data
                )

                sender.accept_report(packet)

            if realtime:

                lateness.append(max(
                    0,
                    (
                        time.perf_counter()
                        - deadline
                    )*1000
                ))

        elapsed_wall = (
            time.perf_counter()-wall_start
        )

    # Verify complete packet accounting.
    assert sent == (
        received + queue_drops
        + channel_drops
        + len(queue) + len(flight)
    )

    seconds = (end-WARMUP)*DT

    bandwidth = (
        (sent-initial_sent)
        * WIRE_BYTES*8
        / seconds/1000
    )

    summary = {
        "mean_aoi_ms": float(np.mean(ages)),

        "p95_aoi_ms": float(
            np.percentile(ages, 95)
        ),

        "bandwidth_kbps": bandwidth,

        "cost": float(
            np.mean(ages)
            + BANDWIDTH_WEIGHT*bandwidth
        ),

        "hold_mean_error_m": float(
            np.mean(hold_errors)
        ),

        "hold_p95_error_m": float(
            np.percentile(hold_errors, 95)
        ),

        "dr_mean_error_m": float(
            np.mean(dr_errors)
        ),

        "dr_p95_error_m": float(
            np.percentile(dr_errors, 95)
        ),

        "decision_p95_ms": float(
            np.percentile(decision_times, 95)
        ),

        "clock_lateness_p95_ms": (
            float(np.percentile(lateness, 95))
            if lateness else None
        ),

        "wall_seconds": elapsed_wall,

        "evaluated_seconds": seconds,

        "actions": actions,
    }

    return summary, ages
