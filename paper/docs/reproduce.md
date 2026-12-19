# Experiment commands

Create the environment as described in the root README. Download the host
checkpoints and preprocessed datasets before running extraction. Commands below
use PowerShell from the repository root.

## Feature extraction and scoring

```powershell
& HybridDetection/.venv/Scripts/python.exe -B run.py extract --gen1-root D:/datasets/gen1 --ckpt HybridDetection/gen1_mAP36.ckpt --output-dir artifacts/runs/extraction --phi-only --batch-size 1 --max-seq 10 --severities 1 2 3 4 5
& HybridDetection/.venv/Scripts/python.exe -B run.py score artifacts/runs/extraction/phi/clean.pt --output artifacts/runs/clean_scores.npz
```

Gen1 inputs use `labels_v2/labels.npz` and
`event_representations_v2/stacked_histogram_dt=50_nbins=10/event_representations.h5`.
Extraction preserves recording boundaries. The ten histogram bins follow the
host checkpoint's execution semantics.

The scorer accepts `.pt` or `.npz` arrays named `phi` and `phi_spatial`, with
2,112 and 1,488 columns respectively. It returns `B1`, `B2`, `B3` and `fused`;
higher scores indicate anomalies. Input-statistic controls require a separately
fitted monitor. Temporal windows stay within recordings; at W=64, retain final
partial windows with at least 32 frames.

## Representation comparisons and ablations

```powershell
$env:VMEM_GEN1_ROOT = 'D:/datasets/gen1'
& HybridDetection/.venv/Scripts/python.exe -B run.py module experiments.scripts.run_input_full_sequences
& HybridDetection/.venv/Scripts/python.exe -B run.py module experiments.scripts.run_free_rider
& HybridDetection/.venv/Scripts/python.exe -B run.py module experiments.scripts.run_trained_representations
& HybridDetection/.venv/Scripts/python.exe -B run.py module experiments.scripts.run_factor_ablation
```

These runs write protocols, features and results under `artifacts/runs/revision/`.
Validation routines are in `code/experiments/validation/`. The trained runner
checks extraction and fitting before evaluation. See [paper_map.md](paper_map.md)
for sensor stress, task mAP, packet loss, state carry, alarms and v2e comparisons.

## Baselines and tests

```powershell
& HybridDetection/.venv/Scripts/python.exe -B run.py verify-baselines --verify
& HybridDetection/.venv/Scripts/python.exe -B run.py module unittest baseline_benchmark.test_adapters
& HybridDetection/.venv/Scripts/python.exe -B run.py baselines --help
& HybridDetection/.venv/Scripts/python.exe -B run.py test -q
& HybridDetection/.venv/Scripts/python.exe -B run.py module experiments.validation.input_histogram_adapter
```

`sources.json` records upstream revisions and source/license hashes.

## Efficient MDD

Compile `code/conference_code/efficient_mdd/efficient_mdd.c` and
`efficient_mdd_weights.c` with `-O3` and `-lm`, without fast-math.
Reset at recording boundaries. Call `emdd_observe_layer` in order 0, 1, 2, 3,
then `emdd_score`. Shapes and return codes are in `efficient_mdd.h`.
`artifacts/evidence/efficient_mdd.zip` contains MCU source, firmware,
parameters, validation records and board logs.

## Manuscript

`paper/submitted.pdf` is the original submission; revised source is in
`paper/main.tex` and `paper/sections/`. Run LaTeX from `paper/`.
The following referenced assets must be restored from the manuscript project:

- `math_commands.tex`, `iclr2027_conference.sty`, `iclr2027_conference.bst`
- `figures/corruptions_tex.tex`
- `28_map_degredation.png`, `corruption_task_map_heatmap.png`
- `mdd_fused_auroc_vs_window_L5.png`
- `distribution_descriptors.png`, `distribution_scores.png`
- `appendix_descriptor_distributions.png`
- `mdd_combiner_sensitivity.png`, `combiner_L5_W64.png`

The bibliography also needs entries for `adjih2015iotlab`,
`cook2024featuredensity`, `gretton2012kernel`, `ledoit2004well`,
`lopezpaz2017revisiting`, `luo2024spikeyolo`, `perot2020megapixel`,
`roth2022patchcore` and `sjogren2021dime`.
