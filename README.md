# PULSE

**Predictive Update Latency Scheduling Engine**

Experimental ML-driven netcode for adaptive state synchronization in real-time multiplayer systems. PULSE studies the trade-off between Age of Information (AoI), forward bandwidth and reconstruction accuracy under unstable network conditions.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white) ![LightGBM](https://img.shields.io/badge/Inference-LightGBM%20Native-0D9488) ![Transport](https://img.shields.io/badge/Transport-UDP-475569) ![Research](https://img.shields.io/badge/Status-Research%20Prototype-64748B)

**[Interactive benchmark explorer](docs/index.html)** · **[Live observatory instructions](#live-network-observatory)** · **[Reproducibility](#reproduce-the-experiments)**

> Research prototype: actual UDP loopback transport with synthetic impairments. The numbers below are measured development results, not production Internet latency or final held-out claims.

## Maintained replication engine (research branch)

The consolidated sparse replication engine and its reproducible later research live in [`engine/`](engine/README.md). It is a separate, standard-library runtime with Adaptive as the default and optional embedded learned prioritization. The original arena below remains a historical implementation, not the integrated engine. See the engine README for its scope, regression tests and experiment artifacts.

## Selected experimental results

![Measured multiplayer comparison](docs/assets/multiplayer.svg)

30-second legacy-packet bot experiment (`bot_20261213_235153`), combined impairments, seed 63026:

| Metric | Fixed 60 Hz | PULSE-Risk |
|---|---:|---:|
| Mean AoI | 156.18 ms | **92.91 ms** |
| P95 AoI | 932.22 ms | **294.44 ms** |
| Forward offered bandwidth | 136.32 kbps | **68.16 kbps** |
| Queue-overflow drops | 49 | **0** |
| Remote dead-reckoning mean error | 22.80 cm | 4.96 cm |
| Decision P95 | 0.072 ms | 2.312 ms |

Both clients contributed 275 matched remote samples. They observed different bot trajectories, so the remote error difference is descriptive, not an isolated policy effect. Bandwidth uses 284 modeled bytes per packet (256-byte payload + 28-byte IPv4/UDP overhead), includes warm-up, and excludes reverse traffic.

### Compact snapshots change the optimization problem

![Compact encoding and scheduling](docs/assets/compression.svg)

Two-player payload reduced from 256 to 35 bytes; modeled wire size reduced from 284 to 63 bytes (77.8%). In a separate 60-second compact bot experiment (`bot_20261214_001901`), both controllers had zero queue-overflow drops. The frozen PULSE controller offered 14.406 kbps versus fixed 60 Hz at 30.240 kbps, but its mean AoI was 103.30 ms versus 85.52 ms. Compression and ML scheduling gains must be reported separately.

### Size-aware learning and strong baselines

![Size-aware development benchmark](docs/assets/size-aware.svg)

Stage 6G: 69,000 counterfactual examples, 18 features, 100 training sessions, five wire sizes (50, 63, 76, 89 and 284 bytes), 240 native LightGBM boosting iterations. Development evaluation: 12 seeds × four scenarios × two evaluated sizes × 11 controllers = 1,056 rollouts. The compact results below use `J = mean AoI (ms) + 0.25 × offered bandwidth (kbps)`; lower is better.

| Scenario | SizeAware | ByteAware (risk) | Best fixed rate |
|---|---:|---:|---:|
| IID | 61.92 | 65.25 | 61.93 (90 Hz) |
| Capacity collapse | 78.55 | 68.03 | 71.82 (30 Hz) |
| Burst loss | 69.60 | 78.52 | 69.39 (90 Hz) |
| Combined | 108.44 | 101.04 | 103.30 (45 Hz) |

Size-aware learning improves normal and burst-loss performance relative to ByteAware, but remains too aggressive during capacity collapse. The IID difference against fixed 90 Hz is effectively a tie. The hybrid degradation guard (Stage 6H) is experimental; no performance claims are made before evaluation.

### Local prediction

In a controlled 30-second bot run, same-player, same-timestamp comparisons across 275 moving samples per client found mean local error reductions of 20.160 → 0.060 cm (fixed 60 Hz client) and 6.233 → 0.042 cm (PULSE client). All five prediction-specific unit tests passed. This measures client prediction, not an isolated ML scheduling effect. The input path was not impaired in this experiment.

## Architecture

```mermaid
flowchart LR
    A[Authoritative world · 180 Hz] --> B[Snapshot encoder]
    B --> C[Per-client scheduler · 15–90 Hz]
    C --> D[Impairment queue + UDP]
    D --> E[Independent game clients]
    E --> F[Local prediction + remote interpolation]
    E --> G[Delayed receiver telemetry]
    G --> H[Native LightGBM / rule controller]
    H --> C
    A --> I[CSV and JSON telemetry]
    E --> I
    I --> J[Browser observatory]
```

The sender uses causal telemetry windows rather than future outcomes. The simulator forks candidate actions to learn 500 ms outcomes; models score candidate snapshot rates. Actual server/client processes exchange binary UDP datagrams on loopback. Client prediction retains server authority and replays movement from authoritative snapshots; remote rendering uses a fixed 150 ms interpolation delay with bounded extrapolation.

## Setup

```bash
git clone https://github.com/Ashish-Ranjan11/PULSE.git
cd PULSE
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.11 was used for the reported experiments. The native LightGBM shared library must be present (the installed LightGBM package normally supplies it); the GUI also requires Tkinter. On Apple Silicon, a compatible OpenMP runtime may be required. No model download is performed by the live launcher; use the included native artifacts if present, or generate/export them using the research pipeline.

## Run the multiplayer arena

```bash
# Two automated players, legacy snapshots
python -u -m scripts.launch_arena --mode bot --seconds 30 --port 9878

# Play against a bot (WASD / arrow keys)
python -u -m scripts.launch_arena --mode play --seconds 120 --port 9878

# Compact snapshots; frozen ML controller (distribution-shift baseline)
python -u -m scripts.launch_arena --mode bot --seconds 60 --port 9878 \
  --encoding compact --policies fixed_60 pulse_risk
```

## Live network observatory

![Original live dashboard screenshot](docs/assets/observatory.png)

The screenshot is from the completed 30-second Stage 6C run. It shows the original dashboard, whose nearest-rank percentiles and post-warm-up rate-based bandwidth estimates differ from the offline analysis.

Start the arena in one terminal. In a second terminal, from the repository root:

```bash
source .venv/bin/activate
python -m scripts.pulse_observatory --encoding legacy
# For a compact run instead:
# python -m scripts.pulse_observatory --encoding compact
```

Open `http://127.0.0.1:8765/?live=1`. The updated observatory reads CSV telemetry once per second and plots actual AoI, scheduled rate and decision latency. During an ongoing run, bandwidth is a rate-based estimate; after completion it uses the server's recorded offered byte count (or the known legacy packet size for historical logs). Choose the encoding matching the running arena. The server binds only to loopback.

To view a recorded session, pass `--root benchmarks/stage6c/<run>` (replace `<run>` with a real directory). To browse the static report, run `python -m http.server 8000 --directory docs` and open `http://127.0.0.1:8000`. The static report is suitable for GitHub Pages from `main:/docs`; it replays recorded samples, not a live remote server.

## Reproduce the experiments

```bash
# Original dynamic simulation and temporal features
python -m scripts.generate_dynamic_data --sessions 200 --count 6000
python -m scripts.build_features
python -m scripts.analyze_features

# Native model export (requires original trusted joblib artifact)
python -m scripts.export_native_models

# Focused tests (no full ML import required)
python -m unittest discover -s tests -p 'test_client_prediction.py' -v
python -m unittest discover -s tests -p 'test_snapshot_buffer.py' -v
python -m unittest discover -s tests -p 'test_compact_protocol.py' -v

# Packet-size ablation: 864 development rollouts
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m scripts.benchmark_byte_aware --sessions 12 --seconds 60

# Multi-size training + development evaluation (use a new output dir to preserve the release)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m scripts.train_size_aware \
  --train-per-cell 5 --tune-seeds 4 --dev-seeds 12 --seconds 60 --rounds 240 --out benchmarks/stage6g_reproduction

# Experimental guard (requires the Stage 6G artifact)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m scripts.benchmark_guard --out benchmarks/stage6h_reproduction
```

## Research progression

| Stage | Scope | Status |
|---|---|---|
| 1–3 | Synthetic impairments, dynamic traffic, causal temporal features | Implemented |
| 4 | Degradation forecasting, AoI prediction, uncertainty | Implemented |
| 5 | Counterfactual action learning and robust scheduling | Evaluated |
| 6A–B | Binary UDP and comparative rollouts | Evaluated |
| 6C–D | Multiplayer arena and network observatory | Demonstrated |
| 6E | Local prediction | Bot validation |
| 6F | Interpolation, compact snapshots, byte-aware scoring | Evaluated |
| 6G | Multi-size native ML training | Development evaluation |
| 6H | Hybrid degradation guard | Experimental |
| 7–8 | Shared bottlenecks, fairness, real traces, final held-out study | Planned |

## Limitations and reproducibility notes

- Synthetic scenarios and local UDP are not Internet measurements. Current peer queues are separate, not a shared multi-client bottleneck.
- AoI measures freshness of received state, not end-to-end input latency. Reported position error depends on movement workload and rendering delay.
- Interpolation intentionally renders in the past; delayed-state accuracy is not current-state accuracy.
- Native inference loads successfully, but full historical prediction equivalence remains outstanding.
- The byte-aware benchmark (864 rollouts) and size-aware development benchmark (1,056 rollouts) reuse each seed across scenarios and controllers for paired comparisons; these are not that many independent network traces. Smoke runs are not independent evidence.
- Final held-out evaluation, real-network trace validation, exact input-duration reconciliation and compression-aware delta recovery remain open.
- Large generated datasets, local environments, raw console logs and temporary backups are excluded from the release. Source code, selected model artifacts and compact benchmark summaries support reproduction.

## Author

Ashish Ranjan — B.Tech Computer Science and Engineering, Sikkim Manipal Institute of Technology.
