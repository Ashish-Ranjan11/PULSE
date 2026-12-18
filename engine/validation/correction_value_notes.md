# Investigation: delivery-conditioned correction value

Question: does a causal delay proxy improve the ranking of eligible entities over a fixed-delay analytical ranker and the existing Adaptive policy?

Prior art: Molin et al., Automatica 108 (2019), doi:10.1016/j.automatica.2019.108578; Soleymani et al., Value of Information in Remote Estimation Subject to Delay and Packet Dropouts (IEEE 10384193); Fiedler, https://gafferongames.com/post/state_synchronization/.

Method: retain existing admission, retry, lifecycle and byte budget. Compare Adaptive, frozen Learned, constant-velocity analytical ranker (50 ms delay), and the same ranker with last 16 successful ACK RTT/2 samples. Six equally weighted offsets over 200 ms. Use actual capped receiver predictor. No retraining or tuning. Four seeds, two budgets, two synthetic workload families, four policies = 64 runs. New stop/go workload combines bounded acceleration and asymmetric correlated impairment; changes in motion and network are confounded, so this is a stress generalization check, not causal attribution. All traffic includes forward and reverse modeled IPv4/UDP bytes. Coverage penalty and measurement window unchanged. Nominal budgets apply only to forward traffic. P95 is mean of per-run P95 values.

Acceptance rule before execution: feedback must improve over both fixed-delay and Adaptive in all four aggregate workload/budget comparisons, with at most 1% added total traffic and no lower coverage. This is exploratory, not statistical confirmation.

Result: rule failed. Feedback is slightly better than Adaptive in all four aggregate comparisons, but worse than fixed-delay on stop/go at 180 kbps. Frozen Learned is best at stop/go 360 kbps (19.865 cm vs Adaptive 20.694 cm), not uniformly best. Retain Adaptive default. 28 tests pass. All 64 runs have full sampled coverage. No production code changed; no new model fitted. Results are synthetic, not real network measurements.

Limitations: half RTT includes ACK batching and reverse path effects; ACK sample distribution is conditioned on successful delivery, not a loss model. Constant-velocity forecasting omits future acceleration, and no counterfactual accounts for future competing sends. Ranking applies within each receiver, not globally; shared per-receiver round-robin service unchanged. Existing harness assumes fixed roster; no lifecycle outcome claimed here. Only four seeds per condition. New workload family is synthetic and now observed, not a future holdout. Runtime comparisons reflect exploratory Python implementation, not production inference benchmarks.

Next: isolate motion and path effects in a factorial design, then determine whether receiver receipt-time/ACK hold telemetry can identify a better delay proxy without cross-host synchronized clocks. Establish a genuinely untouched evaluation workload before model fitting. Avoid changing production policy until evidence supports it.

Reproduce from audited consolidated root: `python -m unittest discover -s tests -v` then `python -m validation.run_correction_value`.
