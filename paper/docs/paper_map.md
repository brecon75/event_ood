# Paper-to-code map

| Paper component | Retained source / evidence |
|---|---|
| Gen1-C histogram operators | `code/conference_code/event_corruption/bins/` |
| Moments, dispersion, flatness and persistence | `code/conference_code/vmem_benchmark/monitor.py` |
| Frozen three-branch MDD | `code/conference_code/analysis/mdd.py`, `code/conference_code/models/mdd.pkl` |
| Covariance, PCA, metrics and recording splits | `code/conference_code/analysis/` |
| Host extraction | `code/vmem_benchmark/`, `HybridDetection/` |
| Six Table 5 baselines | `code/baseline_benchmark/detectors.py`, `host.py`, `sources.json` |
| Input/random/membrane/spike/ANN controls | `code/experiments/scripts/run_input_full_sequences.py`, `run_free_rider.py`, `run_trained_representations.py` |
| Spatial-feature and calibration controls | `code/experiments/scripts/run_factor_ablation.py` |
| Corruption geometry | `code/experiments/geometry.py`, `input_geometry.py` |
| v2e comparisons | `code/experiments/v2e/scripts/`, `code/external/v2e/v2ecore/` |
| Sensor stress and task mAP | `code/experiments/histogram_sensor_stress.py`, `scripts/run_histogram_sensor_stress.py`, `evaluate_histogram_stress_map.py` |
| Packet loss | `code/experiments/scripts/test_temporal_packet_loss.py` |
| Cross-frame PLIF state | `code/experiments/scripts/test_plif_carry_pilot.py` |
| Two-tier alarms | `code/experiments/scripts/expand_two_tier_alarm_test.py`, `run_expanded_alarm_capture.py`, `replay_two_tier_alarms.py` |
| Descriptor/score distributions | `code/experiments/scripts/plot_reviewer_distributions.py`, `plot_compact_densities.py`, `make_reviewer_distribution_figures.py` |
| Efficient MDD and MCU timing | `code/conference_code/efficient_mdd/`, `artifacts/evidence/efficient_mdd.zip` |
| Cross-dataset/model numerical tables | `artifacts/tables/gen4/`, `submitted_tables.zip` |
| Appendix A supporting algebra | `paper/proofs/` |
| Representation and ablation results | `paper/results.md` |

`code/experiments/paper_mdd.py` checks the submitted PDF and scorer hashes.
Gen4 and SpikeYOLO tables are included; the SpikeYOLO and SpiNNaker source
workspaces are not distributed here.
