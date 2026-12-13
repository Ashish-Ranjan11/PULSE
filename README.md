# PULSE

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

## Stage 2: Dynamic Network Simulation

The dynamic simulator extends the original independent
packet impairment model with:

- Markov network state transitions
- Gilbert-Elliott-style burst packet loss
- AR(1) correlated propagation delay
- Finite-capacity fluid queue approximation
- Session-specific capacity and delay variation
- Reproducible simulation seeds
- Compressed packet telemetry datasets
- Session-level train/validation/test partitioning

Generate the full dataset:

    python -m scripts.generate_dynamic_data \
        --sessions 200 \
        --count 6000

The dataset contains 1.2 million synthetic packet observations.

Simulator-internal variables are retained for diagnostics,
not automatically treated as observable ML input features.

The queue implementation is a simplified approximation,
not a packet-accurate physical network emulator.

Real-world validation remains necessary.

## Stage 3: Causal Temporal Feature Engineering

The packet-level simulator dataset is transformed into
receiver-side temporal forecasting examples.

### Configuration

- 2-second historical observation window
- 100 ms prediction interval
- 500 ms future prediction horizon
- 29 observable input features
- Age of Information regression targets
- Binary network degradation classification
- Initial degradation threshold: 250 ms

### Generate Features

    python -m scripts.build_features

### Exploratory Analysis

    python -m scripts.analyze_features

### Leakage Prevention

Features are calculated only from packets that have
arrived by the current prediction timestamp.

Simulator-internal network states and future packet
outcomes are excluded from model inputs.

Train, validation and test sessions remain disjoint.

### Evaluation Baseline

A persistence forecasting baseline is used to establish
initial classification and regression benchmarks.

### Limitations

One-way delay measurements assume synchronized clocks.
Age of Information assumes an initial state at time zero.
The future maximum AoI target is sampled every 100 ms.
The degradation threshold is an experimental assumption.
All current data is synthetic.
