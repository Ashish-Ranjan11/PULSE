# PULSE-Netcode

Predictive Update Latency Scheduling Engine

An experimental machine learning and networking framework
for adaptive state-update scheduling in real-time multiplayer systems.

## Research Objective

Investigate whether predictive network telemetry and adaptive
packet scheduling can improve state freshness, bandwidth
efficiency and multiplayer synchronization under unstable
network conditions.

## Current Implementation

Stage 1: Reproducible Network Impairment Simulation

- Configurable one-way latency
- Uniform random jitter
- Independent probabilistic packet loss
- Out-of-order packet arrival detection
- Seed-based reproducibility
- Packet-level CSV telemetry
- Automated multi-scenario benchmarking
- Unit tests

## Setup

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Run Simulator

    python pulse.py

Custom network conditions:

    python pulse.py --delay 120 --jitter 60 --loss 0.08

## Run Benchmarks

    python scripts/run_benchmarks.py

## Run Tests

    python -m unittest discover -s tests -v

## Dataset Schema

| Field | Description |
| --- | --- |
| seq | Packet sequence identifier |
| sent_ms | Simulated transmission timestamp |
| arrival_ms | Simulated arrival timestamp; empty if lost |

## Development Roadmap

- [x] Stage 1: Network impairment simulation
- [ ] Stage 2: Temporal telemetry and dataset generation
- [ ] Stage 3: Exploratory analysis and feature engineering
- [ ] Stage 4: Network degradation prediction
- [ ] Stage 5: Adaptive update scheduling
- [ ] Stage 6: Real-time UDP multiplayer testbed
- [ ] Stage 7: Containerization and monitoring
- [ ] Stage 8: Experimental evaluation and research documentation

## Current Limitations

The initial simulator models independent packet loss and
uniform jitter. It does not yet reproduce correlated congestion,
burst loss, network queues or real-world traffic dynamics.

The generated measurements are synthetic and must not be
interpreted as real network benchmarks.

## Author

Ashish Ranjan
