"""PULSE 01: simulate one-way packet arrivals without wall-clock sleeps."""
import argparse
import csv
import random
from pathlib import Path
from statistics import median, quantiles


def simulate(count, hz, delay, jitter, loss, seed):
    rng = random.Random(seed)
    for seq in range(count):
        sent = seq * 1000 / hz
        dropped = rng.random() < loss
        # Always draw jitter, so changes to loss preserve the jitter sequence.
        transit = max(0, delay + rng.uniform(-jitter, jitter))
        yield seq, sent, None if dropped else sent + transit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key, typ, default in [('count', int, 600), ('hz', int, 60),
                              ('delay', float, 80), ('jitter', float, 35),
                              ('loss', float, .05), ('seed', int, 42)]:
        p.add_argument('--' + key, type=typ, default=default)
    a = p.parse_args()
    if min(a.count, a.hz) < 1 or min(a.delay, a.jitter) < 0 or not 0 <= a.loss <= 1:
        p.error('Use positive count/hz, nonnegative delay/jitter and loss in [0,1].')
    rows = list(simulate(**vars(a)))
    out = Path('out')
    out.mkdir(exist_ok=True)
    with (out / 'packets.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seq', 'sent_ms', 'arrival_ms'])
        w.writerows(rows)
    arrivals = sorted((t, i, s) for i, s, t in rows if t is not None)
    latest, stale = -1, 0
    for _, i, _ in arrivals:
        stale += i < latest
        latest = max(i, latest)
    print(f'Sent {len(rows)} | lost {len(rows)-len(arrivals)} | stale arrivals {stale}')
    d = [t-s for t, _, s in arrivals]
    if d:
        p95 = quantiles(d, n=100, method='inclusive')[94] if len(d)>1 else d[0]
        print(f'One-way delay: median {median(d):.1f} ms, p95 {p95:.1f} ms')


if __name__ == '__main__':
    main()
