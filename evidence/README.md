# Evidence behind the manuscript

Every reported duration is simulated. Each row below identifies a distinct experiment or analytical object. Counts of successes from different panels have different denominators.

| Question | Evidence and scope |
|---|---|
| Does the original knockout algorithm reproduce the topology? | The exact-spectrum six-node check in `reproduction/validate_reconstruction.py` and `reproduction/network_reconstruction.py` reconstructs the ten edges and weights using the known eigenpair. Source paths here are relative to the package root. |
| Are three common gains necessary at one frequency? | `reproduction/publication_plan/check_two_gains.py` checks the eight-node ambiguity at gains 0.8 and 1.0 by exact rational arithmetic. Its middle-gain spectral difference is 128/17445. `check_algebra.py` tests the constructive inverse on signed directed graphs with full complex excitation. |
| Which sampling exponent is supported? | `single_bin.csv` gives the one-frequency curvature example, with divergence proportional to the fourth power of the span. The compensated one-edge divergence in the proof is proportional to its square and is checked by `check_algebra.py`. The broadband upper bound has a frequency count and bias condition. Its positive separation constant has no validated useful numerical value for the 13-bin blind experiment. |
| Does interleaving help on a time trend? | `block_summary.csv` and `raw_summary.csv` give the six-node long-block/interleaved comparisons. At a 30% rise in shared power, exact counts are 67/400 and 390/400. In the independent raw simulation they are 11/64 and 61/64. `raw_check_summary.csv` and `scaled_summary.csv` give the earlier stationary confirmation. |
| What can be learned with two candidate graphs supplied? | `pair_finer.csv` compares the same forcing templates and `pair_drift_panel.csv` uses a compensating input that matches the center-gain law. At 20% span each panel has 36 pairs. The error bounds use Gaussian exponential moments and allow a bounded, unknown shared-power history. `weak_excitation.csv` covers a different two-node pair at explicitly varied source-to-target power ratios. |
| How did the blind estimate behave before the new sweep? | `blind_trials.csv` contains the paired 13-bin and 127-bin fits on 180 recordings from uneven graphs. The two fits used a nominal Fisher cutoff. `weak_edges.csv` contains the separate edge-size stress tests. |
| Does fourfold recording preserve recovery at equal risk? | `blind_protocol.md` is the original fixed protocol. `primary_full_budget.csv` contains the nine headline cells. `operating_points.csv`, `heldout_full_budget.csv`, `by_family.csv`, and `paired_differences.csv` give all methods and budgets, individual graphs, the degree-family split and paired intervals. `calibration.csv` has its original SHA-256 digest. `FW` denotes independent graphwise calibration, `PE` independent per-absent-edge calibration, `roc_graph` achieved 5% graphwise risk, and `roc_edge` achieved 0.1% per-absent-edge risk. |
| Is gain-correlated power responsible for part of the loss? | `stationary_control.csv` and `stationary_changes.csv` give the 12-node counterfactual. `population_drift_diagnostic.csv` fits the expected finite-window spectra on 24 additional graphs. Only the 12-node size received the full stochastic stationary control. |
| How informative are switch bursts? | `switch_pilot.csv` gives the separate named-alternative tests. For the primary 20-node pair, all three settled gains rejected the alternative 28/64 times, compared with 27/64 after adding 64 Hz switch bursts at the same error budget. |
| Does a single recording certify that every omitted weight is below 0.40? | `settled_trials.csv` gives the joint confidence-set bounds and verified feasible competitors for each original recording and longer extension. Every competitor has a weight above 0.40 in the selected omission set. `archive_scores.csv` gives the actual missed edges and `original_alternatives.csv` the three explicit alternatives for the broadband spectral region. This is a limit on the tested confidence constructions. |

The manuscript sources and the covered numerical tables are sufficient to run `python3 verify_results.py` in the package root. The initial 2015 study, six-node feasibility tests, and data-selected confidence-region experiments are cited or identified separately from the 240 held-out networks in the main figure.

## First-reader controls

| Dataset | Unit and interpretation |
| --- | --- |
| `ideal_scaling.csv`, `ideal_sensitivity.csv` | One fit per replicate and condition. The 11-bin, three-node population is signed. The threshold is a fixed weight magnitude. |
| `stationary_control.csv`, `stationary_control_n20.csv`, `stationary_control_n32.csv` | Independently calibrated full-budget stationary panels, 80 held-out networks at each size and span. |
| `prefix_controls.csv`, `prefixes.csv` | Constant-power quarter, half and full recording controls. The 12-node table also contains drift scaled with the span. The larger sizes store graph-level short-prefix outcomes, with calibration IDs 41000–41039 and evaluation IDs 61000–61039. |
| `schedule_full.csv` | 648 fits to expected finite-window spectra. All nine designs, spans, sizes and degree families are recorded. `schedule_control.csv` contains the four plotted conditions. |
| `drift_sweep.csv` | Missing cells of the 12-node stationary-to-0.06/h sweep, plus independent calendar forcing with fixed and freshly randomized orders. `summarize_controls.py` combines them with the other aligned-rate cells. |
| `diagnostics.csv` | Independent stationary thresholds and their transfer to 160 new networks (per span, two histories). The profiled loss gap and null and true score extremes suffice for every tabulated metric. |
| `transfer.csv`, `cycle_bootstrap.csv` | Cross-family test outcomes and empirical standard errors from blocks of three complete switching cycles. |
| `one_bin_restart.csv`, `local_condition.csv` | Numerical conditioning of the one-frequency estimator and local population slope enclosures on the 13-frequency grid. |
| `witness/` | One embedded, replayable eight-day example and the independently recomputed feasibility results for all 198 records. The full companion archive supplies every matrix and sufficient summary. |
| `transfer_full_budget.csv` | Null maxima, minimum signed true scores and both frozen thresholds for every one of the 720 primary full-budget fits. |
| `witness/truth-audit.csv` | True graph and roots regenerated from each fixed simulation seed, evaluated against the output-only test. It also records the actual largest omission and upper-limit coverage. |
| `witness/capped.csv` | Outcomes under a separate radius cap of 1.10, including reproducible transformation parameters for each stronger competitor. |
| `local_radius.csv` | Radius at which the 13-bin local Jacobian enclosure reaches zero at each of the 24 known pilot graphs. |
| `endpoint_grid.csv` | Secondary six-bin signed experiment at the sufficient count for three nodes. The 960 fits cover 160 networks, three spans and two gain allocations. |
| `provenance.txt` | Original protocol and calibration digests and the local file timeline. |
