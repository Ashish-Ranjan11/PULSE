# Motion-aware correction-value investigation

## Question

Does recent acceleration distinguish valuable corrections beyond the existing
constant-velocity (CV) analytical ranker? Does improved isolated correction-value
prediction translate into improved end-to-end reconstruction? Keep the existing
admission, protected priority classes, receiver predictor, wire encoding,
round-robin receiver service and fixed/external forward byte budget unchanged.

## Frozen experimental design

The test ranker estimates acceleration over the available preceding 9 ticks
(50 ms at 180 Hz), rejects history from before the latest lifecycle revision,
and bounds acceleration magnitude at 30 m/s². Forecast acceleration persists
for at most 100 ms and then velocity is held. These constants were chosen
before the experiment; none were fit to the reported outcomes. This is a
kinematic heuristic, not a trained model or a production change.

For horizon displacement, let t be seconds since the candidate source tick,
u = min(t, 0.1), and a the estimated acceleration vector. Predicted position
is x + v*t + a*u*(t-u/2). Correction value is the difference between
Euclidean error of the old ACKed receiver state and of the candidate correction
against that forecast, averaged over offsets 6,12,18,24,30,36 ticks
(200 ms); offsets before the fixed 9-tick arrival contribute zero. The
existing 250 ms receiver dead-reckoning cap is used for both counterfactual
predictions. The same age and input-ACK rank bonus as the earlier fixed-delay
analytical comparator is retained. Acceleration is not transmitted.

Six fresh seeds (83101–83106), 3 motion families, 2 previously observed path
families, 2 nominal forward budgets (180 and 360 kbps), 4 policies (Adaptive,
frozen Learned, fixed-delay CV analytical, bounded-acceleration motion
analytical). 288 matched 8-second sessions with 4 receivers and 48 entities,
2-second warm-up and the same imposed capacity collapse. New formation
motion couples groups of 4 entities via damped follower steering and moving
leaders with redirections and stops. It is fresh synthetic motion, not
a real game trace or a fully independent motion-and-path holdout.

**Pre-execution gate:** motion must improve mean penalized MAE by >=3% over
both Adaptive and fixed CV in >=2/4 formation cells, with <=1% total (forward
plus reverse modeled bytes) traffic increase, <=3% aggregate P95 regression
and no paired sampled coverage regression; also all 12 aggregate cells
versus Adaptive must have <=3% MAE and P95 regression, <=1% traffic increase
and no lower coverage. This is an exploratory practical gate, not a
confirmatory significance test or an automatic production promotion rule.

## Counterfactual label audit

During the Adaptive run only, record ordinary eligible candidates when
there are more candidates than remaining packet slots after protected
candidates. Record at most one such group per peer per 18 ticks after warm-up.
Store present state, ACKed old state/version, causal acceleration and rank
inputs. Only after the run finishes, evaluate each candidate with actual
future positions, assuming a single successful correction arriving at 50 ms
and no later packets. Exclude truncated horizon or missing entities. This is
an isolated proxy label under sender knowledge, not the actual causal value
of an action in the full network/receiver system. ACKed knowledge may lag
the true receiver state. Wire float rounding of a candidate is omitted in
the forecast/label as in the previous analytical ranker.

Compare conditional label MAE for the CV and motion analytical estimates,
and regret for each policy's top-k selection relative to the oracle selecting
the k largest labels from those same candidates. Regret is the mean forgone
conditional gain per chosen slot. Group/slot totals are descriptive; metrics
are computed per run, then averaged across seeds. Future trajectories never
enter any scheduler. Probe equivalence is tested against plain Adaptive.
Recorded rows are per-session metrics, not a persisted per-candidate training
dataset. The probes can be recomputed from the deterministic fixtures.

## Results

42 regression tests pass. All 288 runs completed, with 100% sampled coverage.
Largest absolute aggregate total-traffic change across all comparisons:
0.080%. The motion ranker passes all 12 safety checks versus Adaptive,
but passes 0/4 new-family benefit cells versus both required comparators.
Keep Adaptive as the production default.

Aggregate penalized MAE (cm, equal weight per seed):

| Motion | Path | Budget kbps | Adaptive | Learned | Fixed CV | Motion CA |
|---|---|---:|---:|---:|---:|---:|
| Original | Original | 180 | 29.590 | 29.562 | 29.409 | 29.763 |
| Original | Original | 360 | 12.226 | 11.977 | 12.287 | 12.433 |
| Original | Asymmetric | 180 | 38.176 | 38.521 | 38.677 | 38.871 |
| Original | Asymmetric | 360 | 16.320 | 16.410 | 16.002 | 16.598 |
| Stop/go | Original | 180 | 34.307 | 32.842 | 32.624 | 32.059 |
| Stop/go | Original | 360 | 14.551 | 14.495 | 14.429 | 14.241 |
| Stop/go | Asymmetric | 180 | 44.648 | 44.648 | 44.523 | 44.538 |
| Stop/go | Asymmetric | 360 | 19.986 | 19.390 | 19.760 | 19.330 |
| Formation | Original | 180 | 65.170 | 64.837 | 64.860 | 64.700 |
| Formation | Original | 360 | 27.763 | 27.227 | 27.126 | 27.266 |
| Formation | Asymmetric | 180 | 81.630 | 81.581 | 81.915 | 81.627 |
| Formation | Asymmetric | 360 | 38.280 | 36.604 | 36.870 | 36.631 |

Motion wins over Adaptive in 8/12 cells, frozen Learned in 5/12 and fixed CV
in 6/12. In stop/go + original path at 180 kbps, it improves 6.55% over
Adaptive (6/6 paired wins, mean absolute gain 2.248 cm, descriptive bootstrap
95% interval [1.216, 3.265] cm), P95 drops by 5.87%, traffic unchanged to
two decimal places. But it improves only 1.73% over fixed CV. The formation
asymmetric 360 kbps improvement is 4.31% over Adaptive (6/6 paired wins),
but only 0.65% over fixed CV and slightly worse than frozen Learned.

The offline audit includes 8,141 sampled contended groups, 39,266 available
ordinary slots and 158,508 candidate observations. Family-level summaries
below average the four path/budget cell means equally, each cell averaging
the six seed-level metrics (cm):

| Motion | CV label MAE | CA label MAE | Label MAE reduction | CV regret | CA regret |
|---|---:|---:|---:|---:|---:|
| Original | 5.806 | 5.175 | 10.87% | 3.041 | 3.273 |
| Stop/go | 8.041 | 4.723 | 41.27% | 2.144 | 1.116 |
| Formation | 4.145 | 1.455 | 64.91% | 0.267 | 0.071 |

Conditional value MAE improves in all 12 cells, regret improves in 8/12.
Better scalar prediction does not always improve ordering (original motion)
and even markedly lower conditional-label regret does not guarantee
closed-loop gain. In formation, regret is already quite low for CV, so
relative reductions should not obscure the small absolute difference.
This is a useful constraint on future ML target design, not proof that
learning cannot help. Six seeds per cell, synthetic traces, descriptive
bootstrap without multiple-comparison adjustment. Runtime includes the
Adaptive probe overhead; no comparative performance/throughput claim.

## Decision and next work

Do not promote the ranker or fit a larger model to this isolated label.
Investigate the marginal benefit of a candidate when actual receiver versions,
already in-flight updates, delivery/loss and competing future sends are
accounted for. A paired branch/replay diagnostic at sampled contended decisions
can estimate realized conditional benefit and distinguish target mismatch from
model capacity. Fix a new unseen motion/path evaluation set before training.
Product priority remains one independent-process/LAN test with clock mapping
and live, matched-traffic evaluation. No new wire format is justified here.

## Reproduction

From engine root:
    python -m unittest discover -s tests -v
    python -m validation.run_motion_value --workers 4 --out validation/motion_value_reproduction.json

See motion_value_results.json for protocol, all 288 rows, per-cell means,
paired gains/intervals and label diagnostics. The older arena GitHub workflow
failed its original unit tests at the preceding checkpoint due to missing
NumPy/Joblib in the historical root requirements.txt. That legacy CI problem
is separate from the standalone replication-core workflow, which passed at
the preceding checkpoint. Neither the legacy arena nor production engine
implementation was changed by this motion-value investigation.
