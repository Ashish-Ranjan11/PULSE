import argparse
import os
import subprocess
import sys
import time

from datetime import datetime
from pathlib import Path

p = argparse.ArgumentParser()

p.add_argument(
    "--mode",
    choices=["bot", "play", "two"],
    default="play"
)

p.add_argument("--seconds", type=int, default=60)
p.add_argument("--port", type=int, default=9876)
p.add_argument("--scenario", default="combined")

p.add_argument("--encoding",
    choices=["legacy", "compact"],
    default="legacy"
)

p.add_argument(
    "--policies",
    nargs=2,
    default=None
)

a = p.parse_args()

root = Path(
    "benchmarks/stage6c"
) / datetime.now().strftime(
    f"{a.mode}_%Y%m%d_%H%M%S"
)

root.mkdir(parents=True, exist_ok=False)

processes = []
logs = []

env = dict(os.environ)
env["OMP_NUM_THREADS"] = "1"
env["OPENBLAS_NUM_THREADS"] = "1"


def start(name, arguments):

    path = root / f"{name}.log"

    log = path.open("w")
    logs.append(log)

    process = subprocess.Popen(
        [sys.executable, "-u", "-m",
         "scripts.live_arena", *arguments],
        stdout=log,
        stderr=subprocess.STDOUT,
        env=env
    )

    processes.append(process)

    print(f"Started {name}: PID {process.pid}")

    return process


def wait_for(process, path, message, timeout=180):

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        if process.poll() is not None:
            raise RuntimeError(path.read_text())

        if message in path.read_text():
            return

        time.sleep(.1)

    raise TimeoutError(
        f"Missing '{message}' in {path}"
    )


try:

    policies = (
        ["fixed_60", "pulse_risk"]
        if a.mode == "bot"
        else ["pulse_risk", "fixed_60"]
    )

    if a.policies is not None:
        policies = a.policies

    server = start("server", [
        "server",
        "--port", str(a.port),
        "--seconds", str(a.seconds),
        "--scenario", a.scenario,
        "--encoding", a.encoding,
        "--policies", *policies,
        "--out", str(root)
    ])

    wait_for(
        server, root/"server.log",
        "Server listening"
    )

    for i in (1, 2):

        args = [
            "client",
            "--port", str(a.port),
            "--out", str(root/f"client{i}.csv")
        ]

        if a.mode == "bot" or (
            a.mode == "play" and i == 2
        ):
            args.append("--bot")

        start(f"client{i}", args)

        wait_for(
            server, root/"server.log",
            f"Player {i}:"
        )

    print("\nPULSE ARENA LAUNCHED")
    print("Mode:", a.mode)
    print("Logs:", root)
    print("Controls: WASD / Arrow keys\n")

    deadline = time.monotonic() + a.seconds + 20

    while any(
        proc.poll() is None for proc in processes
    ):

        if time.monotonic() > deadline:
            raise TimeoutError("Arena timed out")

        for proc in processes:
            if proc.poll() not in (None, 0):
                raise RuntimeError(
                    f"Process {proc.pid} failed"
                )

        time.sleep(.2)

    print((root/"server.log").read_text())

    subprocess.run([
        sys.executable,
        "-m", "scripts.analyze_live_arena",
        "--root", str(root)
    ], check=True)

    print("\nEXPERIMENT COMPLETE")
    print("Results:", root)

except KeyboardInterrupt:

    print("\nExperiment interrupted.")

except Exception as exc:

    print("\nERROR:", exc)

    for path in root.glob("*.log"):
        print(f"\n--- {path.name} ---")
        print(path.read_text()[-4000:])

    raise

finally:

    for proc in processes:
        if proc.poll() is None:
            proc.terminate()

    for proc in processes:
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    for log in logs:
        log.close()
