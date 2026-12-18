# PULSE Netcode — consolidated core preview

PULSE is an information-aware multiplayer state replication engine. Its goal is better remote-entity reconstruction under an equal bandwidth budget, or lower bandwidth for comparable accuracy. It is not a game, nor a new standardized congestion protocol.

## Run

From this directory, with Python 3.10 or newer:

```sh
python -m pulse_netcode report
python -m pulse_netcode demo --policy adaptive
```

No runtime packages, previous arena files or model training required. The report is from the included completed validation, not a new run. The demo is a real-time UDP localhost test with modeled path impairment. The model is already embedded. Optionally install using `python -m pip install .` (build tooling may be required). `python -m pulse_netcode demo --policy learned` selects the trained model. `python -m unittest discover -s tests -v` runs the tests. `python -m pulse_netcode validate` reruns the controlled comparison; it writes validation/results.json by default.

## API

```python
from pulse_netcode import FeedbackSession, PacingConfig, ReplicationConfig

engine = FeedbackSession([100, 200], PacingConfig(initial_kbps=600),
                         ReplicationConfig(policy="adaptive"))
# Application supplies a complete authoritative dictionary every 180 Hz tick.
world = {9001: (2.0, 1.0, 0.0, 0.0)}
# engine.step(world, lambda receiver, packet: socket.sendto(packet, addresses[receiver]))
# engine.acknowledge(receiver_id, aggregated_ack_packet)
```

Receiver: `ReplicationReceiver.receive(packet)` applies only newer versions of each entity, returns the packet tick; `AckBatcher.note(tick, monotonic_time)` and `AckBatcher.flush(send_callback, monotonic_time)` aggregate acknowledgment IDs. `ReplicationReceiver.position(entity, server_tick)` provides bounded constant-velocity reconstruction. `FeedbackSession.check()` checks accounting invariants. `FeedbackSession.metrics()` exposes pacing, feedback and replication counters. `ReplicationSession` provides a fixed/external budget mode for controlled testing or custom transports.

## Policies

- `age`: oldest acknowledged state first, no error-based admission; same binary format, lifecycle handling, refresh deadlines and byte budget as other policies.
- `adaptive` (default): error and motion-change-aware admission and ranking. Prioritizes lifecycle and overdue refreshes. No training dependency.
- `learned` (opt-in): same admission and lifecycle protections, but ranks ordinary candidates using an embedded gradient-boosted tree ensemble estimating the correction benefit over a future 100 ms window after modeled delivery delay. The live model uses only current/past state and acknowledged records. This is not the older Arena V5 LightGBM model: it is a newly trained compact model for generic entity replication. Training uses scikit-learn and NumPy offline only; `validation/train_model.py` reproduces training from synthetic motion fixtures. Inference is standard-library Python.

## Evidence

`validation/results.json`: 24 runs, 4 held-out motion/network seeds x 2 budgets x 3 policies. Identical per-tick/per-receiver delay and packet-loss schedule, 4 receivers and 48 entities, 8 seconds each, 2-second warm-up. The shared byte budget is reduced to 28% for one sixth of the session. Reported errors average over receiver/entity/time samples; P95 is calculated per run then averaged across seeds. Coverage is sampled presence of the authoritative entity roster after warm-up. ACK overhead is separately reported and not included in the forward budget. A missing-entity penalty is included in the raw report; all reported runs have 100% sampled coverage. The synthetic trace is not a real measured Internet path, and the age policy is a controlled comparator, not an implementation of a commercial game engine.

Mean error (cm), age/adaptive/learned: 38.43/35.23/35.23 at 180 kbps nominal budget, and 16.13/15.05/14.61 at 360 kbps. Actual forward bandwidth is approximately 158.39 and 316.79 kbps respectively, accounting for the budget collapse. Reverse ACK bandwidth at the higher budget is 27.88/28.64/28.69 kbps respectively. Learned's marginal gain over adaptive is small and not universal across seeds.

`validation/udp_demo.log`: 9-second real-time UDP loopback run with learned ranking, four receivers and 60 entities. All receivers converged to the correct roster; rate decreased during emulated congestion and recovered. No external hosts used.

## Consolidation boundaries and limitations

This standalone preview consolidates the generic sparse protocol and ACK-driven lifecycle logic from SDK 0.3 with shared feedback pacing and ACK batching from SDK 0.4, plus a new entity-level learned ranker. Earlier arena code, compact/keyframe-relative byte-delta encoding, fixed-rate ML models, adaptive rendering and local input reconciliation remain in the historical arena and separately archived prototypes; they are not integrated into this API. Existing source and results should not be deleted. Sparse absolute entity records are not byte-level delta compression.

Fixed 180 Hz authoritative clock and receiver roster (up to 64 configured receivers); up to 256 configured active entities and 4,096 lifetime IDs. These are code limits, not measured real-time capacity. Application owns sockets, peer identity, clocks and session lifecycle. The prototype does not implement authentication, encryption, independent per-path congestion control, NAT traversal, browser transports or Internet-safe congestion control. Only use with trusted peers in a controlled environment. The shared AIMD-style pacer is experimental and can penalize healthy connections when another path is congested. No production or novelty claims are made. No model is guaranteed to improve every session.

## Research checkpoint

The historical 24-run comparison above is retained unchanged. Later independent-seed
evaluations are archived separately under `validation/`. The 64-run ranking audit,
64-run correction-value experiment and 256-run motion/network factorial study are
exploratory synthetic experiments, not Internet measurements.

The frozen learned ranker does not consistently beat adaptive ranking. The
ACK-derived half-RTT analytical ranker beats Adaptive in seven of eight factorial
aggregate cells, but beats fixed delay in only four of eight. Adaptive remains
the default. See [factorial notes](validation/factorial_notes.md) and the raw JSON
files for protocol, paired comparisons and limitations.

Run the standalone regression suite from this directory rather than combining it
with the legacy arena tests at the repository root:

```sh
python -m unittest discover -s tests -v
python -m validation.run_factorial --workers 4 --out validation/factorial_reproduction.json
```

The historical arena at the repository root remains a separate implementation.
No new network protocol, real-world performance or industry-first claim is made.

### Latest delay-information diagnostic

[Delay oracle notes](validation/delay_oracle_notes.md) document 128 additional
paired simulations. A simulation-only perfect forward-delay ranker passed
zero of eight predeclared benefit gates. This does not prove delay is
irrelevant; it makes a new delay telemetry protocol a low priority for the
current analytical ranker. No production scheduling behavior was changed.

```sh
python -m validation.run_delay_oracle --workers 4 --out validation/delay_oracle_reproduction.json
```

### Motion-aware correction value

[Motion-value notes](validation/motion_value_notes.md) compare a bounded
acceleration estimator with Adaptive, frozen Learned and fixed-delay CV
ranking (288 paired simulations). Conditional correction-value MAE improved
in all twelve cells, but end-to-end gains did not meet the frozen benefit
gate against both strong comparators on the new interacting motion family.
Adaptive remains the default, and no new ML model was fitted. The audit
captures contended candidates causally and evaluates labels only after each
run. The source, results, and eight additional regression tests live in
the engine repository.

```sh
python -m validation.run_motion_value --workers 4 --out validation/motion_value_reproduction.json
```
