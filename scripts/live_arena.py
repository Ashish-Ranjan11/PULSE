import argparse
import csv
import heapq
import json
import socket
import struct
import time

from collections import deque, Counter
from functools import partial
from pathlib import Path

from src.control_network import (
    Network, HZ, DT, MS,
    REPORT, FEEDBACK, HORIZON,
    RATES, WIRE_BYTES, QUEUE_LIMIT,
)

from src.arena_protocol import (
    HELLO, MAX_PLAYERS,
    encode_welcome, decode_welcome,
    encode_input, decode_input,
    encode_world, decode_world,
)

from src.udp_protocol import (
    encode_report, decode_report,
)

from src.arena_world import (
    WIDTH, HEIGHT,
    move, estimate, bot_direction,
)

from src.stress_network import (
    SCENARIOS, stress_trace,
)

from src.client_prediction import LocalPrediction
from src.snapshot_buffer import (
    SnapshotBuffer,
    RENDER_DELAY_TICKS,
)
from src.arena_protocol import decode_world_acks

from src.compact_protocol import (
    encode_snapshot_for,
    decode_arena_snapshot,
    wire_size,
)

WARMUP = 450
NS = 1_000_000_000


def current_tick(epoch):

    return (
        (time.monotonic_ns()-epoch)
        * HZ // NS
    )


def packets(sock):

    for _ in range(256):

        try:
            yield sock.recvfrom(2048)

        except BlockingIOError:
            break


def get_policy(name):

    if name.startswith("fixed_"):

        rate = int(name.split("_")[1])

        if rate not in RATES:
            raise ValueError("Invalid fixed rate")

        return lambda state: rate

    if name == "tuned_heuristic":

        from src.policy_ablation import (
            threshold_policy
        )

        path = Path(
            "benchmarks/stage5_robustness/"
            "metrics.json"
        )

        h = json.loads(
            path.read_text()
        )["heuristic"]

        return partial(
            threshold_policy,
            threshold=h["threshold"],
            hysteresis=h["hysteresis"]
        )

    from src.native_policy import load_native_bundle

    from src.predictive_policy import (
        PredictivePolicy
    )

    modes = {
        "pulse_absolute": "absolute",
        "pulse_advantage": "advantage",
        "pulse_risk": "risk",
    }

    if name not in modes:
        raise ValueError("Unknown policy")

    bundle = load_native_bundle()

    return PredictivePolicy(
        bundle, modes[name]
    ).choose


class Peer:

    def __init__(self, player, address, name, policy=None):

        self.player = player
        self.address = address
        self.name = name
        self.policy = policy if policy is not None else get_policy(name)

        self.t = 0
        self.phase = 0
        self.rate = 60

        self.reports = deque(maxlen=64)

        self.queue = deque()
        self.flight = []

        self.queue_bytes = 0.0

        self.direction = (0, 0)
        self.last_input = -HZ
        self.input_sequence = -1

        self.sent = 0
        self.offered_wire_bytes = 0
        self.delivered = 0
        self.queue_drops = 0
        self.channel_drops = 0
        self.host_drops = 0

        self.actions = Counter()
        self.fallbacks = 0

    features = Network.features

    def choose(self):

        fallback = False

        if self.name.startswith("fixed_"):

            rate = self.policy({})

        else:

            visible = [
                r for r in self.reports
                if r[0] <= self.t-FEEDBACK
            ]

            recent = visible[-21:]

            complete = (
                len(recent) == 21
                and self.t-recent[-1][0] <= 3*REPORT
                and all(
                    0 < b[0]-a[0] <= 2*REPORT
                    for a, b in zip(
                        recent, recent[1:]
                    )
                )
            )

            if not complete:

                rate = 20
                fallback = True
                self.fallbacks += 1

            else:
                rate = self.policy(
                    self.features()
                )

        if rate not in RATES:
            raise ValueError("Invalid action")

        self.rate = rate
        self.actions[rate] += 1

        return fallback

    def accept_input(self, data, tick):

        sequence, dx, dy = decode_input(data)

        if sequence > self.input_sequence:

            self.input_sequence = sequence
            self.direction = (dx, dy)
            self.last_input = tick

    def accept_report(self, data):

        tick, latest, received, stale, last = (
            decode_report(data)
        )

        if not (
            -1 <= latest <= tick
            and last <= tick
            and stale <= received
            and tick <= self.t+2
        ):
            return

        if self.reports:

            previous = self.reports[-1]

            if (
                tick <= previous[0]
                or received < previous[2]
                or stale < previous[3]
            ):
                return

        self.reports.append((
            tick,
            (tick-max(0, latest))*MS,
            received,
            stale,
            (tick-last)*MS,
        ))

    def transport(self, sock, trace, packet):

        k = self.t
        packet_bytes = wire_size(packet)

        service, delay, _ = trace[k]

        self.phase += self.rate

        if self.phase >= HZ:

            self.phase -= HZ
            self.sent += 1
            self.offered_wire_bytes += packet_bytes

            if (
                self.queue_bytes + packet_bytes
                > QUEUE_LIMIT
            ):
                self.queue_drops += 1

            else:

                self.queue.append((
                    k,
                    float(packet_bytes),
                    packet
                ))

                self.queue_bytes += packet_bytes

        while self.queue and service > 0:

            generated, remaining, data = (
                self.queue[0]
            )

            used = min(service, remaining)

            service -= used
            self.queue_bytes -= used

            if used == remaining:

                self.queue.popleft()

                if trace[generated][2]:

                    self.channel_drops += 1

                else:

                    heapq.heappush(
                        self.flight,
                        (
                            k+1+delay,
                            generated,
                            data
                        )
                    )

            else:

                self.queue[0] = (
                    generated,
                    remaining-used,
                    data
                )

                break

        self.queue_bytes = max(
            0.0, self.queue_bytes
        )

        while (
            self.flight
            and self.flight[0][0] <= k
        ):

            _, _, data = heapq.heappop(
                self.flight
            )

            try:

                sock.sendto(
                    data, self.address
                )

                self.delivered += 1

            except BlockingIOError:

                self.host_drops += 1


def server(args):

    count = len(args.policies)

    if not 1 <= count <= MAX_PLAYERS:
        raise ValueError("Use 1–4 clients")

    if args.seconds < 5:
        raise ValueError("Minimum duration: 5s")

    args.out.mkdir(
        parents=True, exist_ok=True
    )

    trace = stress_trace(
        args.seconds,
        args.seed,
        args.scenario
    )

    end_tick = len(trace)

    import faulthandler

    print("Initializing scheduling policies...", flush=True)

    loaded_policies = {}

    faulthandler.dump_traceback_later(20, repeat=True)

    try:
        for name in dict.fromkeys(args.policies):
            start = time.monotonic()

            print(f"Loading {name}...", flush=True)

            loaded_policies[name] = get_policy(name)

            print(
                f"{name} ready in "
                f"{time.monotonic()-start:.2f}s",
                flush=True
            )
    finally:
        faulthandler.cancel_dump_traceback_later()

    print("All policies initialized.", flush=True)

    peers = {}

    with socket.socket(
        socket.AF_INET,
        socket.SOCK_DGRAM
    ) as sock:

        sock.bind(("127.0.0.1", args.port))
        sock.setblocking(False)

        print(
            f"Server listening on UDP {args.port}. "
            f"Waiting for {count} clients...",
            flush=True
        )

        deadline = time.monotonic()+120

        while len(peers) < count:

            if time.monotonic() > deadline:
                raise TimeoutError(
                    "Not enough clients connected"
                )

            for data, address in packets(sock):

                if (
                    data != HELLO
                    or address in peers
                    or len(peers) >= count
                ):
                    continue

                player = len(peers)+1

                name = args.policies[
                    player-1
                ]

                peers[address] = Peer(
                    player, address, name,
                    loaded_policies[name]
                )

                print(
                    f"Player {player}: {name}",
                    flush=True
                )

            time.sleep(.005)

        epoch = (
            time.monotonic_ns()
            + 750_000_000
        )

        def welcome(peer):

            sock.sendto(
                encode_welcome(
                    peer.player, epoch, end_tick
                ),
                peer.address
            )

        for peer in peers.values():
            welcome(peer)

        world = {
            p.player: (
                2.0+2*(p.player-1),
                HEIGHT/2,
                0.0, 0.0
            )
            for p in peers.values()
        }

        while time.monotonic_ns() < epoch:

            for data, address in packets(sock):

                if (
                    data == HELLO
                    and address in peers
                ):
                    welcome(peers[address])

            time.sleep(.002)

        print("Arena started", flush=True)

        with (
            (args.out/"truth.csv").open(
                "w", newline=""
            ) as truth_file,

            (args.out/"decisions.csv").open(
                "w", newline="", buffering=1
            ) as decision_file
        ):

            truth = csv.writer(truth_file)
            decisions = csv.writer(decision_file)

            truth.writerow([
                "tick", "player",
                "x", "y", "vx", "vy"
            ])

            decisions.writerow([
                "tick", "player",
                "policy", "rate",
                "fallback", "decision_ms"
            ])

            for k in range(end_tick):

                deadline_ns = (
                    epoch + k*NS//HZ
                )

                remaining = (
                    deadline_ns-time.monotonic_ns()
                )

                if remaining > 0:
                    time.sleep(remaining/NS)

                for peer in peers.values():
                    peer.t = k

                for data, address in packets(sock):

                    peer = peers.get(address)

                    if peer is None:
                        continue

                    try:

                        if data == HELLO:
                            welcome(peer)

                        elif data[:4] == b"PLI2":

                            peer.accept_input(
                                data, k
                            )

                        elif data[:4] == b"PLR1":

                            peer.accept_report(data)

                    except (
                        ValueError,
                        struct.error
                    ):
                        continue

                for peer in peers.values():

                    direction = peer.direction

                    if (
                        k-peer.last_input
                        > HZ//2
                    ):
                        direction = (0, 0)

                    if k > 0:

                        world[peer.player] = move(
                            world[peer.player],
                            direction
                        )

                    truth.writerow([
                        k, peer.player,
                        *world[peer.player]
                    ])

                snapshot = encode_snapshot_for(
                    args.encoding, k, world,
                    {
                        peer.player: peer.input_sequence
                        for peer in peers.values()
                    }
                )

                for peer in peers.values():

                    if (
                        k >= WARMUP
                        and
                        (k-WARMUP)%HORIZON == 0
                    ):

                        start = time.perf_counter_ns()

                        fallback = peer.choose()

                        elapsed = (
                            time.perf_counter_ns()
                            - start
                        )/1e6

                        decisions.writerow([
                            k, peer.player,
                            peer.name, peer.rate,
                            int(fallback), elapsed
                        ])

                    peer.transport(
                        sock, trace, snapshot
                    )

                if k and k%(10*HZ) == 0:

                    print(
                        f"{k/HZ:.0f}s | "
                        + " | ".join(
                            f"P{p.player}:{p.rate}Hz"
                            for p in peers.values()
                        ),
                        flush=True
                    )

        summary = {}

        for peer in peers.values():

            assert peer.sent == (
                peer.delivered
                + peer.queue_drops
                + peer.channel_drops
                + peer.host_drops
                + len(peer.queue)
                + len(peer.flight)
            )

            summary[str(peer.player)] = {

                "policy": peer.name,

                "offered_packets": peer.sent,

                "offered_wire_bytes":
                    peer.offered_wire_bytes,

                "offered_bandwidth_kbps":
                    peer.offered_wire_bytes * 8
                    / args.seconds / 1000,

                "submitted_to_udp":
                    peer.delivered,

                "queue_drops":
                    peer.queue_drops,

                "channel_drops":
                    peer.channel_drops,

                "host_drops":
                    peer.host_drops,

                "pending_packets":
                    len(peer.queue)
                    + len(peer.flight),

                "fallback_decisions":
                    peer.fallbacks,

                "actions":
                    dict(peer.actions),
            }

        result = {
            "scenario": args.scenario,
            "encoding": args.encoding,
            "seed": args.seed,
            "seconds": args.seconds,
            "players": summary,
        }

        (args.out/"server.json").write_text(
            json.dumps(result, indent=2)
        )

        print(json.dumps(result, indent=2))


def client(args):

    address = (
        "127.0.0.1", args.port
    )

    with socket.socket(
        socket.AF_INET,
        socket.SOCK_DGRAM
    ) as sock:

        sock.settimeout(.25)

        deadline = time.monotonic()+120

        print(
            "Connecting to arena...",
            flush=True
        )

        while True:

            if time.monotonic() > deadline:
                raise TimeoutError(
                    "Server unavailable"
                )

            sock.sendto(HELLO, address)

            try:

                data, source = sock.recvfrom(2048)

                if source != address:
                    continue

                player, epoch, end = (
                    decode_welcome(data)
                )

                break

            except (
                socket.timeout,
                ValueError,
                struct.error
            ):
                continue

        sock.setblocking(False)

        print(
            f"Connected as Player {player}",
            flush=True
        )

        root = canvas = None
        keys = set()
        alive = [True]

        if not args.bot:

            import tkinter as tk

            root = tk.Tk()

            root.title(
                f"PULSE Arena | Player {player}"
            )

            canvas = tk.Canvas(
                root,
                width=720,
                height=480,
                bg="#101925",
                highlightthickness=0
            )

            canvas.pack()

            root.bind(
                "<KeyPress>",
                lambda e: keys.add(
                    e.keysym.lower()
                )
            )

            root.bind(
                "<KeyRelease>",
                lambda e: keys.discard(
                    e.keysym.lower()
                )
            )

            root.bind(
                "<FocusOut>",
                lambda e: keys.clear()
            )

            root.protocol(
                "WM_DELETE_WINDOW",
                lambda: alive.__setitem__(
                    0, False
                )
            )

        latest = -1
        last_arrival = 0
        received = stale = 0

        states = {}
        predictor = LocalPrediction()
        snapshot_buffer = SnapshotBuffer()

        last_input = -HZ
        last_report = -REPORT
        last_draw = -HZ
        sequence = 0

        args.out.parent.mkdir(
            parents=True, exist_ok=True
        )

        with args.out.open(
            "w", newline="", buffering=1
        ) as f:

            log = csv.writer(f)

            log.writerow([
                "sample_tick",
                "observer",
                "player",
                "source_tick",
                "hold_x", "hold_y",
                "estimate_x", "estimate_y",
                "aoi_ms",
                "pred_x", "pred_y",
                "input_ack",
                "interp_x", "interp_y",
                "interp_target_tick",
                "interp_mode"
            ])

            while alive[0]:

                tick = current_tick(epoch)

                if tick >= end:
                    break

                if root is not None:
                    root.update()

                if tick < 0:

                    time.sleep(.003)
                    continue

                for data, source in packets(sock):

                    if source != address:
                        continue

                    try:

                        generated, world, acks = (
                            decode_arena_snapshot(data)
                        )

                    except (
                        ValueError,
                        struct.error
                    ):
                        continue

                    arrival = current_tick(epoch)

                    if generated > arrival:
                        continue

                    received += 1
                    last_arrival = arrival

                    if generated <= latest:

                        stale += 1

                    else:

                        latest = generated
                        states = world
                        snapshot_buffer.push(
                            generated, world
                        )

                        if player in world:


                            predictor.reconcile(
                                generated,
                                world[player],
                                acks.get(player, -1)
                            )

                tick = current_tick(epoch)

                if tick >= end:
                    break

                if tick-last_input >= HZ//30:

                    if args.bot:

                        dx, dy = bot_direction(
                            player, tick
                        )

                    else:

                        dx = int(
                            "d" in keys
                            or "right" in keys
                        ) - int(
                            "a" in keys
                            or "left" in keys
                        )

                        dy = int(
                            "s" in keys
                            or "down" in keys
                        ) - int(
                            "w" in keys
                            or "up" in keys
                        )

                    sock.sendto(
                        encode_input(
                            sequence, dx, dy
                        ),
                        address
                    )

                    predictor.record(
                        tick, sequence, (dx, dy)
                    )

                    sequence += 1
                    last_input = tick

                if tick-last_report >= REPORT:

                    sock.sendto(
                        encode_report(
                            tick,
                            latest,
                            received,
                            stale,
                            last_arrival
                        ),
                        address
                    )

                    last_report = tick

                    for entity, state in states.items():

                        ex, ey = estimate(
                            state, latest, tick
                        )

                        predicted = (
                            predictor.position(tick)
                            if entity == player
                            else None
                        )

                        remote = (
                            snapshot_buffer.render(
                                entity, tick
                            )
                            if entity != player
                            else None
                        )

                        log.writerow([
                            tick,
                            player,
                            entity,
                            latest,
                            state[0],
                            state[1],
                            ex, ey,
                            (tick-latest)*MS,
                            predicted[0] if predicted else "",
                            predicted[1] if predicted else "",
                            predictor.ack if entity == player else "",
                            remote[0] if remote else "",
                            remote[1] if remote else "",
                            tick-RENDER_DELAY_TICKS if remote else "",
                            remote[2] if remote else ""
                        ])

                if (
                    canvas is not None
                    and tick-last_draw >= 3
                ):

                    canvas.delete("all")

                    for x in range(0, 721, 60):

                        canvas.create_line(
                            x, 0, x, 480,
                            fill="#243243"
                        )

                    for y in range(0, 481, 60):

                        canvas.create_line(
                            0, y, 720, y,
                            fill="#243243"
                        )

                    for entity, state in states.items():

                        x, y = estimate(
                            state, latest, tick
                        )

                        if entity != player:

                            remote = snapshot_buffer.render(
                                entity, tick
                            )

                            if remote is not None:
                                x, y = remote[:2]

                        if entity == player:

                            predicted = predictor.position(tick)

                            if predicted is not None:

                                gx = x * 720/WIDTH
                                gy = y * 480/HEIGHT

                                canvas.create_oval(
                                    gx-10, gy-10,
                                    gx+10, gy+10,
                                    outline="#64748b",
                                    dash=(3, 3)
                                )

                                x, y = predicted

                        x *= 720/WIDTH
                        y *= 480/HEIGHT

                        color = (
                            "#38bdf8"
                            if entity == player
                            else "#fbbf24"
                        )

                        canvas.create_oval(
                            x-11, y-11,
                            x+11, y+11,
                            fill=color,
                            outline=""
                        )

                        canvas.create_text(
                            x, y-23,
                            text=(
                                "YOU"
                                if entity == player
                                else f"P{entity}"
                            ),
                            fill="#e2e8f0"
                        )

                    age = (
                        (tick-latest)*MS
                        if latest >= 0
                        else 0
                    )

                    canvas.create_text(
                        12, 15,
                        anchor="w",
                        text=(
                            f"PULSE / LIVE ARENA   "
                            f"AoI: {age:.1f} ms   "
                            f"RX: {received}   "
                            f"STALE: {stale}"
                        ),
                        fill="#e2e8f0"
                    )

                    canvas.create_text(
                        12, 465,
                        anchor="w",
                        text="WASD / Arrow keys",
                        fill="#94a3b8"
                    )

                    last_draw = tick

                time.sleep(.002)

        if root is not None:
            root.destroy()

        print(
            f"Player {player} | "
            f"Received={received} | "
            f"Stale={stale} | "
            f"Log={args.out}"
        )


def main():

    p = argparse.ArgumentParser()

    sub = p.add_subparsers(
        dest="mode", required=True
    )

    s = sub.add_parser("server")

    s.add_argument(
        "--encoding",
        choices=["legacy", "compact"],
        default="legacy"
    )

    s.add_argument(
        "--port", type=int, default=9876
    )

    s.add_argument(
        "--seconds", type=int, default=60
    )

    s.add_argument(
        "--seed", type=int, default=63026
    )

    s.add_argument(
        "--scenario",
        choices=SCENARIOS,
        default="combined"
    )

    s.add_argument(
        "--policies", nargs="+",
        default=["fixed_60", "pulse_risk"]
    )

    s.add_argument(
        "--out", type=Path,
        default=Path("benchmarks/stage6c/live")
    )

    c = sub.add_parser("client")

    c.add_argument(
        "--port", type=int, default=9876
    )

    c.add_argument(
        "--bot", action="store_true"
    )

    c.add_argument(
        "--out", type=Path,
        default=Path("benchmarks/stage6c/client.csv")
    )

    args = p.parse_args()

    if args.mode == "server":
        server(args)
    else:
        client(args)


if __name__ == "__main__":
    main()
