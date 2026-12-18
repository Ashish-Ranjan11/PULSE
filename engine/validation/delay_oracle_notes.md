# Diagnostic: value of perfect forward-delay information

## Question and decision rule

Is the lack of accurate one-way delay the main reason the analytical ranker
does not consistently exceed the strong deterministic Adaptive policy?
The simulation-only oracle is a diagnostic, not a deployable scheduler or
a mathematical upper bound. It receives the current scheduled forward delay
for a receiver, not the loss flag or future authoritative motion. Delay and
loss are correlated in the synthetic trace; it may therefore indirectly
contain information about loss.

Before execution: explore expensive new delay telemetry only if the oracle
reduces penalized MAE by at least 3% against both analytical rankers (fixed
delay and ACK-based half RTT) in at least six of eight aggregate
motion/path/budget cells, without lower paired coverage or above 1% aggregate
total traffic increase. This is a practical exploratory decision threshold,
not a statistical significance test or a production promotion gate.

## Protocol

Four fresh seeds (82001–82004), two historical motion families, two historical
path families, two nominal forward budgets (180 and 360 kbps), four policies:
Adaptive, analytical fixed delay, analytical feedback, and analytical oracle.
128 matched simulations, eight simulated seconds each; 2-second warmup,
4 receivers and 48 entities. Same traces, admission, lifecycle priorities,
byte budget, refresh/retry protection and receiver prediction. Forward budget
is externally constrained; actual online congestion pacing is not evaluated.
The experiment extends only the evaluation ranker, not production code.
Prior families are already observed and do not constitute a new family holdout.

## Result

All 128 runs completed, with 100% sampled entity coverage. Maximum absolute
aggregate total-traffic difference between the oracle and any comparator was
0.088% (forward plus modeled reverse ACK wire traffic). The oracle beats fixed
delay in 3/8 cells, the feedback ranker in 3/8, and Adaptive in 5/8. No cell
meets the predefined 3% improvement requirement against both analytical
comparators. The largest oracle improvement over fixed is 1.25%; the largest
over feedback is 2.41%. The oracle is not consistently beneficial; on original
motion/original path at 360 kbps it raises mean error by 4.28% vs Adaptive.

| Motion | Path | Budget kbps | Adaptive cm | Fixed cm | Feedback cm | Oracle cm |
|---|---|---:|---:|---:|---:|---:|
| Original | Original | 180 | 32.568 | 32.691 | 32.653 | 33.108 |
| Original | Original | 360 | 13.295 | 13.548 | 13.620 | 13.864 |
| Original | Asymmetric | 180 | 42.050 | 42.102 | 41.879 | 41.933 |
| Original | Asymmetric | 360 | 18.285 | 18.133 | 18.018 | 17.959 |
| Stop/go | Original | 180 | 34.448 | 33.434 | 33.413 | 33.475 |
| Stop/go | Original | 360 | 14.851 | 14.540 | 14.252 | 14.359 |
| Stop/go | Asymmetric | 180 | 44.743 | 45.107 | 45.125 | 45.114 |
| Stop/go | Asymmetric | 360 | 19.836 | 18.984 | 19.842 | 19.364 |

The result does not establish that delay is irrelevant to netcode, nor rule
out a better delay-aware ranker. Perfect conditional delay is shared by
entities competing for the same receiver/packet; it may change the weighting
of future error without supplying much information that differentiates them.
Four paired seeds per cell and synthetic traces limit inference. Intervals in
the JSON are descriptive seed bootstrap intervals, not adjusted for multiple
comparisons. No new ML model was fitted.

## Decision and next work

Keep Adaptive as default and defer ACK wire-format changes for this ranker.
Focus next on whether counterfactual correction labels predict the realized
benefit on accelerating and interacting entities, with a strong motion-aware
deterministic comparator. Freeze independent held-out motion/path workloads
before model fitting; compare at total-byte cost and tail error, retaining
refresh/lifecycle protections. In parallel, the product needs an independent-
process LAN test with clock mapping before any public Internet deployment.
Do not add feature variants until the maintained API and these gates are clear.

## Reproduction

From the engine root:

    python -m unittest discover -s tests -v
    python -m validation.run_delay_oracle --workers 4 --out validation/delay_oracle_reproduction.json

34 regression tests pass. Eight archival factorial runs were reproduced
exactly on six deterministic metrics after extracting the rank-delay hook:
penalized MAE, P95, worst receiver mean, total kbps, coverage and packet count.
The recorded study is in delay_oracle_results.json; no stage archive installation
is required in the consolidated repository.

## Resumption smoke check (real-time localhost UDP)

Ran the existing Adaptive demo on this restored source for nine seconds
(4 receivers, 60 entities, one process hosting loopback UDP endpoints).
During the modeled normal/constrained/recovery phases the mean pacing rates
were 909.63, 209.61 and 701.10 kbps; recovered to 1141.21 kbps by the final
tick. All receivers ended with the exact 60-entity authoritative roster.
Forward 602.12 kbps, reverse ACK 33.50 kbps (modeled IPv4/UDP overhead);
37 emulated path drops. This is a single smoke check, not comparative
performance evidence or an independent-machine result. Raw output:
udp_resume.log.
