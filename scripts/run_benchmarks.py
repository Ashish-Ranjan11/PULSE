import csv
import json
import subprocess
import sys
from pathlib import Path
from statistics import median, mean, quantiles

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)

profiles = json.loads(
    (ROOT / "configs/network_profiles.json").read_text()
)

results = []

for name, config in profiles.items():
    print(f"\nRunning profile: {name}")

    cmd = [
        sys.executable,
        str(ROOT / "pulse.py"),
        "--count", "6000",
        "--hz", "60",
        "--delay", str(config["delay"]),
        "--jitter", str(config["jitter"]),
        "--loss", str(config["loss"]),
        "--seed", "42"
    ]

    subprocess.run(cmd, cwd=ROOT, check=True)

    destination = OUT / f"{name}.csv"
    (OUT / "packets.csv").replace(destination)

    with destination.open() as f:
        rows = list(csv.DictReader(f))

    received = [
        (
            int(r["seq"]),
            float(r["sent_ms"]),
            float(r["arrival_ms"])
        )
        for r in rows if r["arrival_ms"]
    ]

    delays = [arrival - sent for _, sent, arrival in received]

    arrival_order = sorted(received, key=lambda r: r[2])

    latest = -1
    stale = 0

    for seq, _, _ in arrival_order:
        if seq < latest:
            stale += 1
        latest = max(latest, seq)

    lost = len(rows) - len(received)

    results.append({
        "profile": name,
        "packets_sent": len(rows),
        "packets_received": len(received),
        "packets_lost": lost,
        "loss_pct": round(100 * lost / len(rows), 3),
        "mean_delay_ms": round(mean(delays), 3) if delays else None,
        "median_delay_ms": round(median(delays), 3) if delays else None,
        "p95_delay_ms": round(
            quantiles(delays, n=100, method="inclusive")[94], 3
        ) if len(delays) > 1 else delays[0] if delays else None,
        "stale_packets": stale,
        "stale_pct_received": round(
            100 * stale / len(received), 3
        ) if received else None
    })

report = OUT / "benchmark_summary.csv"

with report.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nBENCHMARK SUMMARY")
print("-" * 75)

for r in results:
    print(
        f"{r['profile']:12} | "
        f"loss={r['loss_pct']:6.2f}% | "
        f"p95={r['p95_delay_ms']:8.2f} ms | "
        f"stale={r['stale_pct_received']:6.2f}%"
    )

print(f"\nResults saved to: {report}")
