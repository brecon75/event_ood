# MDD representation and ablation results

Matched representation comparisons, feature ablations and paired bootstrap confidence intervals.

## Contents

1. Evaluation protocol and confidence intervals
2. Matched submitted-MDD representation results
3. Historical submitted-paper comparison
4. Feature/scoring diagnostic and MDD fusion ablation
5. Paired effects and interactions

## 1. Evaluation protocol

| Item | Setting |
| --- | --- |
| Clean fitting | 12 full recordings; 14,024 frames |
| Clean calibration | 8 disjoint full recordings; 9,106 frames |
| Final test | 12 disjoint full recordings; 13,844 frames per condition |
| Conditions | Clean plus 6 corruption families x S1-S5 |
| Windows | W=1, 64, 128; chronological nonoverlapping means |
| Window tails | Retain final partial windows with at least W/2 frames |
| Persistence | Continuous from frame zero; reset only at recording/condition start |
| AUROC | Clean versus corruption inside each recording; then equal-recording mean |
| Macro mean | Equal corruption/severity means inside each recording, then equal recording mean |
| Corruption seed | 42, same full-length draws across representations |
| Model fitting | Independent clean-only fit/calibration for each representation/configuration |
| Trained host | Original checkpoint, v1_attention_no_lstm, FPN depth .33; frozen parameters/buffers |
| PLIF state | Reset per B=1 frame, following packaged extraction |
| Precision | AMP FP16 host forward; FP32 descriptors |

### Confidence intervals

All summary cells below are **mean AUROC [95% CI]** unless stated otherwise. Draw 12 test recording IDs with replacement 2,000 times (seed 42), reusing the same draws across conditions and methods. Recompute the equal-recording mean in every draw; the 2.5th and 97.5th percentiles give the interval. Paired-effect intervals resample recording-wise differences, not independent method means.

Intervals capture variability across these test recordings conditional on the fitted models and corruption realizations. They exclude clean-fit and random-initialization uncertainty and have no multiple-comparison adjustment. Observed [1,1] does not guarantee perfect population detection.

### Representation definitions and limitations

| Representation | Maps | Moment / spatial dimensions | PCA | B2 |
| --- | --- | ---: | ---: | --- |
| Input | Original 20-channel histogram, 10 bins per polarity | 6 / 24 | 3 | All six moments |
| Random SNN | Fresh native initialization; no checkpoint state, seed42 | 2112 / 1488 | 64 | Last PLIF layer |
| Trained membrane | Post-step v of same four PLIF layers | 2112 / 1488 | 64 | Last PLIF layer |
| Trained spikes | Actual binary outputs of those four PLIF layers | 2112 / 1488 | 64 | Last PLIF layer |
| ANN | Three pre-head FPN maps, each 256 channels | 2304 / 1596 | 64 | Coarsest FPN map |

Membrane/spike layers and dimensions match. Input and ANN differ in dimensions and ANN differs in depth/receptive field. ANN has one step: original binwise variance and kurtosis are constant. The ten SNN bins are not ten sequential PLIF integration steps under this host axis/reset policy. The results support the tested membrane representations, not a causal recurrent-dynamics claim.

## 2. Matched submitted-MDD representation results

Each representation uses the submitted three-branch MDD with the dimensions listed above.

### Mean over all 30 corruption/severity settings

| W | Input | Random SNN | Trained membrane | Trained spikes | ANN |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.658 [0.648, 0.668] | 0.689 [0.671, 0.706] | 0.738 [0.725, 0.751] | 0.702 [0.688, 0.716] | 0.537 [0.524, 0.552] |
| 64 | 0.697 [0.685, 0.708] | 0.717 [0.687, 0.744] | 0.785 [0.773, 0.798] | 0.733 [0.718, 0.748] | 0.530 [0.513, 0.548] |
| 128 | 0.722 [0.707, 0.737] | 0.737 [0.704, 0.765] | 0.810 [0.798, 0.821] | 0.751 [0.736, 0.766] | 0.524 [0.505, 0.546] |

### Severity-wise means

#### W=1

| Severity | Input | Random SNN | Trained membrane | Trained spikes | ANN |
| --- | --- | --- | --- | --- | --- |
| S1 | 0.595 [0.589, 0.603] | 0.640 [0.618, 0.663] | 0.653 [0.637, 0.669] | 0.569 [0.549, 0.589] | 0.517 [0.509, 0.525] |
| S2 | 0.616 [0.607, 0.627] | 0.675 [0.654, 0.696] | 0.700 [0.686, 0.714] | 0.651 [0.635, 0.668] | 0.533 [0.523, 0.543] |
| S3 | 0.668 [0.651, 0.684] | 0.694 [0.674, 0.713] | 0.756 [0.740, 0.772] | 0.746 [0.729, 0.762] | 0.558 [0.538, 0.581] |
| S4 | 0.687 [0.670, 0.705] | 0.707 [0.689, 0.723] | 0.779 [0.765, 0.793] | 0.763 [0.749, 0.777] | 0.550 [0.531, 0.571] |
| S5 | 0.725 [0.708, 0.742] | 0.728 [0.707, 0.745] | 0.802 [0.788, 0.813] | 0.782 [0.769, 0.795] | 0.527 [0.504, 0.551] |

#### W=64

| Severity | Input | Random SNN | Trained membrane | Trained spikes | ANN |
| --- | --- | --- | --- | --- | --- |
| S1 | 0.608 [0.599, 0.621] | 0.658 [0.633, 0.683] | 0.672 [0.657, 0.687] | 0.576 [0.558, 0.595] | 0.517 [0.509, 0.525] |
| S2 | 0.635 [0.623, 0.648] | 0.691 [0.661, 0.719] | 0.731 [0.716, 0.747] | 0.665 [0.647, 0.684] | 0.528 [0.515, 0.541] |
| S3 | 0.706 [0.691, 0.721] | 0.716 [0.685, 0.745] | 0.804 [0.787, 0.821] | 0.766 [0.745, 0.786] | 0.550 [0.526, 0.578] |
| S4 | 0.744 [0.726, 0.762] | 0.745 [0.711, 0.776] | 0.842 [0.826, 0.858] | 0.813 [0.796, 0.832] | 0.537 [0.514, 0.564] |
| S5 | 0.792 [0.767, 0.819] | 0.777 [0.740, 0.808] | 0.877 [0.860, 0.892] | 0.845 [0.830, 0.863] | 0.516 [0.487, 0.548] |

#### W=128

| Severity | Input | Random SNN | Trained membrane | Trained spikes | ANN |
| --- | --- | --- | --- | --- | --- |
| S1 | 0.620 [0.608, 0.634] | 0.670 [0.641, 0.699] | 0.689 [0.674, 0.704] | 0.587 [0.569, 0.606] | 0.516 [0.507, 0.525] |
| S2 | 0.658 [0.644, 0.675] | 0.705 [0.666, 0.742] | 0.754 [0.738, 0.772] | 0.682 [0.665, 0.700] | 0.522 [0.507, 0.540] |
| S3 | 0.735 [0.717, 0.753] | 0.743 [0.708, 0.774] | 0.834 [0.815, 0.852] | 0.782 [0.761, 0.802] | 0.546 [0.520, 0.575] |
| S4 | 0.775 [0.755, 0.796] | 0.767 [0.729, 0.800] | 0.871 [0.857, 0.884] | 0.837 [0.818, 0.857] | 0.532 [0.506, 0.561] |
| S5 | 0.820 [0.793, 0.848] | 0.799 [0.763, 0.830] | 0.900 [0.887, 0.913] | 0.868 [0.853, 0.885] | 0.507 [0.473, 0.544] |

### Corruption-wise S5 results

#### S5, W=1

| Corruption | Input | Random SNN | Trained membrane | Trained spikes | ANN |
| --- | --- | --- | --- | --- | --- |
| Hot pixel | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [0.999, 1.000] | 0.699 [0.638, 0.763] |
| Event flood | 0.540 [0.519, 0.554] | 0.502 [0.459, 0.535] | 0.551 [0.549, 0.554] | 0.552 [0.549, 0.554] | 0.485 [0.480, 0.490] |
| Temporal jitter | 0.529 [0.458, 0.599] | 0.538 [0.467, 0.599] | 0.845 [0.810, 0.882] | 0.780 [0.728, 0.832] | 0.450 [0.422, 0.477] |
| Polarity flip | 0.584 [0.558, 0.611] | 0.510 [0.488, 0.537] | 0.531 [0.505, 0.565] | 0.523 [0.508, 0.541] | 0.466 [0.442, 0.483] |
| Event-rate shift | 0.911 [0.853, 0.957] | 0.923 [0.845, 0.978] | 0.915 [0.841, 0.970] | 0.874 [0.799, 0.939] | 0.596 [0.467, 0.738] |
| Spatial dropout | 0.786 [0.717, 0.849] | 0.894 [0.812, 0.953] | 0.968 [0.950, 0.985] | 0.961 [0.942, 0.979] | 0.466 [0.422, 0.514] |
| Mean | 0.725 [0.708, 0.742] | 0.728 [0.707, 0.745] | 0.802 [0.788, 0.813] | 0.782 [0.769, 0.795] | 0.527 [0.504, 0.551] |

#### S5, W=64

| Corruption | Input | Random SNN | Trained membrane | Trained spikes | ANN |
| --- | --- | --- | --- | --- | --- |
| Hot pixel | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.747 [0.673, 0.823] |
| Event flood | 0.877 [0.844, 0.911] | 0.865 [0.835, 0.896] | 0.885 [0.862, 0.907] | 0.887 [0.865, 0.907] | 0.469 [0.457, 0.481] |
| Temporal jitter | 0.520 [0.449, 0.590] | 0.508 [0.423, 0.575] | 0.875 [0.843, 0.912] | 0.811 [0.749, 0.869] | 0.429 [0.380, 0.474] |
| Polarity flip | 0.634 [0.583, 0.697] | 0.521 [0.480, 0.576] | 0.571 [0.521, 0.639] | 0.537 [0.516, 0.560] | 0.443 [0.407, 0.470] |
| Event-rate shift | 0.940 [0.886, 0.979] | 0.885 [0.757, 0.982] | 0.946 [0.877, 0.994] | 0.882 [0.809, 0.944] | 0.576 [0.433, 0.732] |
| Spatial dropout | 0.783 [0.708, 0.862] | 0.882 [0.784, 0.960] | 0.983 [0.965, 1.000] | 0.955 [0.921, 0.986] | 0.432 [0.361, 0.507] |
| Mean | 0.792 [0.767, 0.819] | 0.777 [0.740, 0.808] | 0.877 [0.860, 0.892] | 0.845 [0.830, 0.863] | 0.516 [0.487, 0.548] |

#### S5, W=128

| Corruption | Input | Random SNN | Trained membrane | Trained spikes | ANN |
| --- | --- | --- | --- | --- | --- |
| Hot pixel | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.764 [0.687, 0.847] |
| Event flood | 0.980 [0.957, 1.000] | 0.978 [0.954, 1.000] | 0.985 [0.965, 1.000] | 0.986 [0.968, 1.000] | 0.444 [0.426, 0.463] |
| Temporal jitter | 0.532 [0.450, 0.618] | 0.503 [0.423, 0.570] | 0.892 [0.863, 0.924] | 0.829 [0.759, 0.895] | 0.416 [0.363, 0.467] |
| Polarity flip | 0.660 [0.595, 0.739] | 0.513 [0.468, 0.574] | 0.578 [0.526, 0.648] | 0.548 [0.521, 0.577] | 0.432 [0.389, 0.467] |
| Event-rate shift | 0.954 [0.899, 0.990] | 0.905 [0.770, 0.997] | 0.956 [0.896, 0.998] | 0.883 [0.810, 0.947] | 0.574 [0.427, 0.734] |
| Spatial dropout | 0.797 [0.720, 0.877] | 0.893 [0.788, 0.973] | 0.988 [0.970, 1.000] | 0.959 [0.924, 0.991] | 0.411 [0.325, 0.494] |
| Mean | 0.820 [0.793, 0.848] | 0.799 [0.763, 0.830] | 0.900 [0.887, 0.913] | 0.868 [0.853, 0.885] | 0.507 [0.473, 0.544] |

### Primary interpretation

- Trained membrane MDD has the highest overall mean at W=1/64/128 and at each severity in the macro comparison.
- Input statistics perform best on polarity flip. Spikes lead on S5 flood and some low-severity jitter settings; random membranes lead on low-severity rate shift.
- ANN descriptors use a single step. The random SNN uses one initialization, so variability across initializations is unmeasured.

## 3. Historical submitted-paper comparison

Paper S5 numbers are transcribed from submitted Table 10 (W1/W64 also Table 1). The original paper evaluation differs from this new matched 12-recording evaluation. Its column is historical; it is not substituted for the new trained-membrane control. Published cells have no newly estimated CI. Paper means below average its rounded cells.

### S5, W=1

| Corruption | Input | Random SNN | Trained membrane | Trained spikes | ANN | Paper membrane (historical) |
| --- | --- | --- | --- | --- | --- | --- |
| Hot pixel | 1.000 | 1.000 | 1.000 | 1.000 | 0.699 | 1.000 |
| Event flood | 0.540 | 0.502 | 0.551 | 0.552 | 0.485 | 0.551 |
| Temporal jitter | 0.529 | 0.538 | 0.845 | 0.780 | 0.450 | 0.863 |
| Polarity flip | 0.584 | 0.510 | 0.531 | 0.523 | 0.466 | 0.545 |
| Event-rate shift | 0.911 | 0.923 | 0.915 | 0.874 | 0.596 | 0.931 |
| Spatial dropout | 0.786 | 0.894 | 0.968 | 0.961 | 0.466 | 0.963 |
| Mean | 0.725 | 0.728 | 0.802 | 0.782 | 0.527 | 0.809 |

### S5, W=64

| Corruption | Input | Random SNN | Trained membrane | Trained spikes | ANN | Paper membrane (historical) |
| --- | --- | --- | --- | --- | --- | --- |
| Hot pixel | 1.000 | 1.000 | 1.000 | 1.000 | 0.747 | 1.000 |
| Event flood | 0.877 | 0.865 | 0.885 | 0.887 | 0.469 | 0.892 |
| Temporal jitter | 0.520 | 0.508 | 0.875 | 0.811 | 0.429 | 0.886 |
| Polarity flip | 0.634 | 0.521 | 0.571 | 0.537 | 0.443 | 0.568 |
| Event-rate shift | 0.940 | 0.885 | 0.946 | 0.882 | 0.576 | 0.955 |
| Spatial dropout | 0.783 | 0.882 | 0.983 | 0.955 | 0.432 | 0.987 |
| Mean | 0.792 | 0.777 | 0.877 | 0.845 | 0.516 | 0.881 |

### S5, W=128

| Corruption | Input | Random SNN | Trained membrane | Trained spikes | ANN | Paper membrane (historical) |
| --- | --- | --- | --- | --- | --- | --- |
| Hot pixel | 1.000 | 1.000 | 1.000 | 1.000 | 0.764 | 1.000 |
| Event flood | 0.980 | 0.978 | 0.985 | 0.986 | 0.444 | 0.981 |
| Temporal jitter | 0.532 | 0.503 | 0.892 | 0.829 | 0.416 | 0.899 |
| Polarity flip | 0.660 | 0.513 | 0.578 | 0.548 | 0.432 | 0.571 |
| Event-rate shift | 0.954 | 0.905 | 0.956 | 0.883 | 0.574 | 0.963 |
| Spatial dropout | 0.797 | 0.893 | 0.988 | 0.959 | 0.411 | 0.988 |
| Mean | 0.820 | 0.799 | 0.900 | 0.868 | 0.507 | 0.900 |

## 4. Feature/scoring diagnostic and MDD fusion ablation

The **common scorer** is clean-standardized Ledoit-Wolf squared Mahalanobis distance. It is a diagnostic, not relabeled as submitted MDD. Each representation/feature block fits its own clean geometry. Exactly constant columns are removed from fitting data only.

- Moments: original per-bin pooled mean/variance/kurtosis blocks.
- Spatial: complete dispersion, organization and causal persistence.
- Combined: concatenate both blocks and refit covariance.
- Upper-tail: (distance - clean-calibration median) / clean MAD.
- Two-sided: absolute value of that same standardized deviation; geometry and calibration references stay identical.
- MDD no-final-std: remove only final branch mean/std before maximum. Retain PCA fit-residual normalization, deep/spatial two-sided median/MAD and organization ECDF. This is not a fully uncalibrated detector.

Final branch normalization can affect fusion; a positive affine transform alone cannot change an individual mean-window score AUROC. Feature-block effects include refitting covariance/shrinkage and changing dimension. Effects and interactions are conditional, not additive.

### All 30 settings, W=1

| Representation | Moments upper | Moments two-sided | Spatial upper | Spatial two-sided | Combined upper | Combined two-sided | Paper MDD | MDD no-final-std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Input | 0.593 [0.566, 0.614] | 0.566 [0.545, 0.587] | 0.597 [0.568, 0.624] | 0.594 [0.572, 0.619] | 0.603 [0.576, 0.629] | 0.603 [0.583, 0.624] | 0.658 [0.648, 0.668] | 0.618 [0.596, 0.639] |
| Random SNN | 0.592 [0.558, 0.622] | 0.610 [0.589, 0.628] | 0.609 [0.589, 0.626] | 0.614 [0.597, 0.630] | 0.603 [0.579, 0.624] | 0.605 [0.584, 0.625] | 0.689 [0.671, 0.706] | 0.622 [0.609, 0.635] |
| Trained membrane | 0.614 [0.584, 0.641] | 0.616 [0.587, 0.640] | 0.662 [0.645, 0.678] | 0.632 [0.597, 0.663] | 0.669 [0.652, 0.686] | 0.638 [0.602, 0.669] | 0.738 [0.725, 0.751] | 0.661 [0.642, 0.678] |
| Trained spikes | 0.602 [0.575, 0.629] | 0.612 [0.584, 0.636] | 0.665 [0.650, 0.681] | 0.620 [0.578, 0.657] | 0.655 [0.639, 0.672] | 0.613 [0.574, 0.647] | 0.702 [0.688, 0.716] | 0.607 [0.578, 0.634] |
| ANN | 0.546 [0.529, 0.564] | 0.543 [0.529, 0.559] | 0.521 [0.505, 0.542] | 0.518 [0.505, 0.534] | 0.537 [0.521, 0.556] | 0.534 [0.520, 0.549] | 0.537 [0.524, 0.552] | 0.539 [0.524, 0.557] |

### All 30 settings, W=64

| Representation | Moments upper | Moments two-sided | Spatial upper | Spatial two-sided | Combined upper | Combined two-sided | Paper MDD | MDD no-final-std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Input | 0.629 [0.597, 0.655] | 0.597 [0.573, 0.621] | 0.631 [0.596, 0.666] | 0.631 [0.600, 0.667] | 0.636 [0.606, 0.668] | 0.640 [0.613, 0.671] | 0.697 [0.685, 0.708] | 0.655 [0.630, 0.680] |
| Random SNN | 0.618 [0.581, 0.652] | 0.640 [0.619, 0.661] | 0.644 [0.623, 0.663] | 0.646 [0.625, 0.664] | 0.639 [0.617, 0.661] | 0.640 [0.617, 0.661] | 0.717 [0.687, 0.744] | 0.648 [0.623, 0.669] |
| Trained membrane | 0.648 [0.618, 0.676] | 0.644 [0.613, 0.672] | 0.699 [0.683, 0.715] | 0.667 [0.625, 0.703] | 0.706 [0.689, 0.723] | 0.665 [0.622, 0.700] | 0.785 [0.773, 0.798] | 0.690 [0.668, 0.712] |
| Trained spikes | 0.626 [0.601, 0.651] | 0.632 [0.601, 0.661] | 0.695 [0.680, 0.711] | 0.645 [0.598, 0.685] | 0.682 [0.665, 0.700] | 0.635 [0.592, 0.672] | 0.733 [0.718, 0.748] | 0.634 [0.600, 0.667] |
| ANN | 0.541 [0.520, 0.564] | 0.535 [0.517, 0.553] | 0.515 [0.496, 0.540] | 0.509 [0.494, 0.526] | 0.531 [0.512, 0.556] | 0.525 [0.510, 0.542] | 0.530 [0.513, 0.548] | 0.532 [0.512, 0.555] |

### All 30 settings, W=128

| Representation | Moments upper | Moments two-sided | Spatial upper | Spatial two-sided | Combined upper | Combined two-sided | Paper MDD | MDD no-final-std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Input | 0.644 [0.611, 0.673] | 0.613 [0.587, 0.640] | 0.650 [0.615, 0.686] | 0.645 [0.616, 0.679] | 0.650 [0.618, 0.685] | 0.652 [0.626, 0.682] | 0.722 [0.707, 0.737] | 0.670 [0.644, 0.695] |
| Random SNN | 0.632 [0.592, 0.669] | 0.653 [0.628, 0.678] | 0.665 [0.639, 0.687] | 0.668 [0.641, 0.689] | 0.657 [0.630, 0.680] | 0.658 [0.631, 0.680] | 0.737 [0.704, 0.765] | 0.666 [0.638, 0.689] |
| Trained membrane | 0.665 [0.633, 0.695] | 0.662 [0.632, 0.690] | 0.723 [0.707, 0.738] | 0.686 [0.640, 0.725] | 0.730 [0.712, 0.747] | 0.687 [0.643, 0.723] | 0.810 [0.798, 0.821] | 0.705 [0.678, 0.731] |
| Trained spikes | 0.636 [0.609, 0.662] | 0.641 [0.610, 0.672] | 0.711 [0.697, 0.726] | 0.664 [0.614, 0.705] | 0.696 [0.678, 0.714] | 0.647 [0.601, 0.686] | 0.751 [0.736, 0.766] | 0.645 [0.608, 0.681] |
| ANN | 0.536 [0.512, 0.563] | 0.529 [0.508, 0.552] | 0.508 [0.485, 0.538] | 0.502 [0.485, 0.522] | 0.523 [0.500, 0.553] | 0.517 [0.499, 0.537] | 0.524 [0.505, 0.546] | 0.527 [0.505, 0.555] |

### S5 mean, W=1

| Representation | Moments upper | Moments two-sided | Spatial upper | Spatial two-sided | Combined upper | Combined two-sided | Paper MDD | MDD no-final-std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Input | 0.630 [0.585, 0.667] | 0.581 [0.541, 0.623] | 0.607 [0.559, 0.655] | 0.611 [0.568, 0.657] | 0.615 [0.571, 0.656] | 0.623 [0.584, 0.664] | 0.725 [0.708, 0.742] | 0.650 [0.613, 0.686] |
| Random SNN | 0.594 [0.548, 0.635] | 0.622 [0.596, 0.645] | 0.623 [0.596, 0.646] | 0.637 [0.620, 0.656] | 0.613 [0.582, 0.640] | 0.607 [0.570, 0.640] | 0.728 [0.707, 0.745] | 0.641 [0.622, 0.661] |
| Trained membrane | 0.630 [0.582, 0.675] | 0.668 [0.632, 0.694] | 0.752 [0.728, 0.775] | 0.684 [0.620, 0.739] | 0.750 [0.728, 0.769] | 0.688 [0.624, 0.741] | 0.802 [0.788, 0.813] | 0.710 [0.690, 0.729] |
| Trained spikes | 0.611 [0.563, 0.656] | 0.660 [0.626, 0.688] | 0.751 [0.731, 0.771] | 0.685 [0.621, 0.740] | 0.738 [0.718, 0.759] | 0.676 [0.615, 0.729] | 0.782 [0.769, 0.795] | 0.651 [0.611, 0.686] |
| ANN | 0.544 [0.511, 0.577] | 0.540 [0.510, 0.568] | 0.501 [0.473, 0.537] | 0.496 [0.472, 0.524] | 0.529 [0.503, 0.562] | 0.524 [0.502, 0.549] | 0.527 [0.504, 0.551] | 0.532 [0.504, 0.563] |

### S5 mean, W=64

| Representation | Moments upper | Moments two-sided | Spatial upper | Spatial two-sided | Combined upper | Combined two-sided | Paper MDD | MDD no-final-std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Input | 0.694 [0.646, 0.733] | 0.645 [0.601, 0.689] | 0.669 [0.617, 0.721] | 0.678 [0.628, 0.731] | 0.677 [0.633, 0.721] | 0.692 [0.649, 0.738] | 0.792 [0.767, 0.819] | 0.712 [0.672, 0.751] |
| Random SNN | 0.644 [0.595, 0.687] | 0.675 [0.649, 0.698] | 0.669 [0.639, 0.697] | 0.673 [0.646, 0.698] | 0.659 [0.629, 0.689] | 0.646 [0.610, 0.682] | 0.777 [0.740, 0.808] | 0.669 [0.636, 0.699] |
| Trained membrane | 0.691 [0.644, 0.735] | 0.725 [0.689, 0.753] | 0.821 [0.798, 0.842] | 0.744 [0.674, 0.805] | 0.813 [0.794, 0.829] | 0.738 [0.667, 0.794] | 0.877 [0.860, 0.892] | 0.766 [0.742, 0.790] |
| Trained spikes | 0.670 [0.625, 0.711] | 0.713 [0.677, 0.743] | 0.816 [0.798, 0.835] | 0.745 [0.678, 0.803] | 0.797 [0.779, 0.816] | 0.731 [0.668, 0.784] | 0.845 [0.830, 0.863] | 0.714 [0.667, 0.759] |
| ANN | 0.540 [0.498, 0.583] | 0.530 [0.494, 0.563] | 0.491 [0.456, 0.534] | 0.482 [0.453, 0.513] | 0.522 [0.488, 0.563] | 0.510 [0.484, 0.539] | 0.516 [0.487, 0.548] | 0.521 [0.487, 0.560] |

### S5 mean, W=128

| Representation | Moments upper | Moments two-sided | Spatial upper | Spatial two-sided | Combined upper | Combined two-sided | Paper MDD | MDD no-final-std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Input | 0.708 [0.657, 0.751] | 0.662 [0.618, 0.706] | 0.687 [0.637, 0.739] | 0.688 [0.643, 0.737] | 0.692 [0.647, 0.738] | 0.702 [0.660, 0.746] | 0.820 [0.793, 0.848] | 0.727 [0.686, 0.765] |
| Random SNN | 0.655 [0.606, 0.698] | 0.688 [0.655, 0.719] | 0.688 [0.654, 0.719] | 0.691 [0.660, 0.717] | 0.669 [0.634, 0.702] | 0.656 [0.620, 0.693] | 0.799 [0.763, 0.830] | 0.684 [0.649, 0.715] |
| Trained membrane | 0.706 [0.654, 0.754] | 0.745 [0.710, 0.774] | 0.847 [0.824, 0.867] | 0.767 [0.698, 0.829] | 0.837 [0.819, 0.851] | 0.760 [0.687, 0.818] | 0.900 [0.887, 0.913] | 0.782 [0.747, 0.812] |
| Trained spikes | 0.685 [0.637, 0.732] | 0.734 [0.699, 0.765] | 0.835 [0.821, 0.850] | 0.769 [0.699, 0.826] | 0.819 [0.805, 0.836] | 0.751 [0.684, 0.806] | 0.868 [0.853, 0.885] | 0.727 [0.677, 0.778] |
| ANN | 0.538 [0.496, 0.584] | 0.528 [0.491, 0.564] | 0.483 [0.440, 0.535] | 0.474 [0.439, 0.507] | 0.512 [0.473, 0.560] | 0.501 [0.469, 0.535] | 0.507 [0.473, 0.544] | 0.513 [0.476, 0.557] |

### Clean-fit constant-feature diagnostics

| Configuration | Original dimensions | Retained dimensions | Removed exact constants |
| --- | --- | --- | --- |
| ann_combined | 3900 | 1556 | 2344 |
| ann_moments | 2304 | 768 | 1536 |
| ann_spatial | 1596 | 788 | 808 |
| input_combined | 30 | 28 | 2 |
| input_moments | 6 | 6 | 0 |
| input_spatial | 24 | 22 | 2 |
| membrane_combined | 3600 | 3600 | 0 |
| membrane_moments | 2112 | 2112 | 0 |
| membrane_spatial | 1488 | 1488 | 0 |
| random_combined | 3600 | 995 | 2605 |
| random_moments | 2112 | 576 | 1536 |
| random_spatial | 1488 | 419 | 1069 |
| spike_combined | 3600 | 3600 | 0 |
| spike_moments | 2112 | 2112 | 0 |
| spike_spatial | 1488 | 1488 | 0 |

## 5. Paired effects and interactions

The next tables use differences of recording-wise AUROCs, with 95% paired bootstrap CIs. Difference-in-differences captures interactions under the declared scorer; these are not an additive decomposition of the entire paper gain.

### Selected membrane effects, all 30 settings, W=64

| Effect | Paired difference [95% CI] |
| --- | --- |
| membrane: spatial-feature gain under upper-tail | +0.058 [+0.040, +0.077] |
| membrane: spatial-feature gain under two-sided | +0.021 [+0.009, +0.031] |
| membrane: orientation effect on combined | -0.041 [-0.095, -0.001] |
| membrane: spatial x orientation interaction | -0.038 [-0.060, -0.017] |
| membrane: paper final standardization effect | +0.095 [+0.078, +0.112] |
| membrane minus spike: moments, upper_tail | +0.022 [+0.016, +0.027] |
| membrane minus spike: combined, two_sided | +0.030 [+0.019, +0.040] |

<details>
<summary>All W64 paired factor effects and interactions: S5</summary>

| Effect | Paired difference [95% CI] |
| --- | --- |
| input: spatial-feature gain under upper-tail | -0.017 [-0.074, +0.043] |
| input: spatial-feature gain under two-sided | +0.047 [-0.015, +0.114] |
| input: orientation effect on combined | +0.015 [+0.001, +0.030] |
| input: spatial x orientation interaction | +0.064 [+0.016, +0.117] |
| input: paper final standardization effect | +0.081 [+0.034, +0.133] |
| random: spatial-feature gain under upper-tail | +0.015 [-0.024, +0.058] |
| random: spatial-feature gain under two-sided | -0.029 [-0.052, -0.009] |
| random: orientation effect on combined | -0.013 [-0.040, +0.010] |
| random: spatial x orientation interaction | -0.044 [-0.107, +0.008] |
| random: paper final standardization effect | +0.108 [+0.079, +0.136] |
| membrane: spatial-feature gain under upper-tail | +0.122 [+0.071, +0.179] |
| membrane: spatial-feature gain under two-sided | +0.013 [-0.026, +0.051] |
| membrane: orientation effect on combined | -0.075 [-0.151, -0.018] |
| membrane: spatial x orientation interaction | -0.109 [-0.170, -0.053] |
| membrane: paper final standardization effect | +0.110 [+0.087, +0.137] |
| spike: spatial-feature gain under upper-tail | +0.127 [+0.075, +0.185] |
| spike: spatial-feature gain under two-sided | +0.018 [-0.014, +0.048] |
| spike: orientation effect on combined | -0.066 [-0.137, -0.012] |
| spike: spatial x orientation interaction | -0.110 [-0.161, -0.060] |
| spike: paper final standardization effect | +0.131 [+0.092, +0.172] |
| ann: spatial-feature gain under upper-tail | -0.019 [-0.035, +0.003] |
| ann: spatial-feature gain under two-sided | -0.020 [-0.036, +0.001] |
| ann: orientation effect on combined | -0.011 [-0.026, -0.002] |
| ann: spatial x orientation interaction | -0.001 [-0.004, +0.001] |
| ann: paper final standardization effect | -0.005 [-0.015, +0.001] |
| membrane minus input: moments, upper_tail | -0.003 [-0.041, +0.034] |
| membrane minus input: spatial, upper_tail | +0.152 [+0.098, +0.201] |
| membrane minus input: combined, upper_tail | +0.136 [+0.094, +0.177] |
| membrane vs input: representation x spatial interaction, upper_tail | +0.139 [+0.096, +0.181] |
| membrane minus input: moments, two_sided | +0.081 [+0.039, +0.122] |
| membrane minus input: spatial, two_sided | +0.067 [-0.025, +0.150] |
| membrane minus input: combined, two_sided | +0.046 [-0.037, +0.122] |
| membrane vs input: representation x spatial interaction, two_sided | -0.034 [-0.124, +0.043] |
| membrane vs input: representation x orientation interaction, combined | -0.090 [-0.165, -0.028] |
| membrane minus random: moments, upper_tail | +0.047 [+0.017, +0.072] |
| membrane minus random: spatial, upper_tail | +0.152 [+0.118, +0.186] |
| membrane minus random: combined, upper_tail | +0.154 [+0.116, +0.192] |
| membrane vs random: representation x spatial interaction, upper_tail | +0.107 [+0.059, +0.162] |
| membrane minus random: moments, two_sided | +0.051 [+0.016, +0.087] |
| membrane minus random: spatial, two_sided | +0.071 [+0.013, +0.125] |
| membrane minus random: combined, two_sided | +0.092 [+0.026, +0.159] |
| membrane vs random: representation x spatial interaction, two_sided | +0.041 [-0.003, +0.088] |
| membrane vs random: representation x orientation interaction, combined | -0.062 [-0.135, -0.009] |
| membrane minus spike: moments, upper_tail | +0.021 [+0.015, +0.028] |
| membrane minus spike: spatial, upper_tail | +0.005 [-0.014, +0.022] |
| membrane minus spike: combined, upper_tail | +0.016 [+0.001, +0.028] |
| membrane vs spike: representation x spatial interaction, upper_tail | -0.006 [-0.021, +0.009] |
| membrane minus spike: moments, two_sided | +0.012 [+0.000, +0.023] |
| membrane minus spike: spatial, two_sided | -0.001 [-0.030, +0.024] |
| membrane minus spike: combined, two_sided | +0.007 [-0.021, +0.030] |
| membrane vs spike: representation x spatial interaction, two_sided | -0.005 [-0.026, +0.013] |
| membrane vs spike: representation x orientation interaction, combined | -0.009 [-0.026, +0.006] |
| membrane minus ann: moments, upper_tail | +0.151 [+0.084, +0.211] |
| membrane minus ann: spatial, upper_tail | +0.330 [+0.269, +0.372] |
| membrane minus ann: combined, upper_tail | +0.291 [+0.237, +0.329] |
| membrane vs ann: representation x spatial interaction, upper_tail | +0.140 [+0.090, +0.196] |
| membrane minus ann: moments, two_sided | +0.195 [+0.143, +0.243] |
| membrane minus ann: spatial, two_sided | +0.263 [+0.186, +0.326] |
| membrane minus ann: combined, two_sided | +0.228 [+0.155, +0.285] |
| membrane vs ann: representation x spatial interaction, two_sided | +0.032 [-0.015, +0.076] |
| membrane vs ann: representation x orientation interaction, combined | -0.064 [-0.141, -0.005] |

</details>


## Additional final results

Sensor stress, two-tier alarms and state-carry results are reported in the manuscript. Experiment entry points are listed in [the paper-to-code map](docs/paper_map.md).
