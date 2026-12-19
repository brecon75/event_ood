# MDD

Membrane-state corruption detection for spiking event-camera models, including
Efficient MDD and the Gen1-C benchmark.

| Directory | Contents |
|---|---|
| `code/` | Scoring, descriptors, corruptions, baselines, experiments and tests |
| `HybridDetection/` | Host-model source and configurations |
| `paper/` | Manuscript, submitted PDF, results and documentation |
| `artifacts/` | Numerical tables and Efficient MDD hardware records |

## Setup

Use Python 3.10 or newer. In PowerShell:

```powershell
python -m venv HybridDetection/.venv
& HybridDetection/.venv/Scripts/python.exe -m pip install -r requirements.txt
& HybridDetection/.venv/Scripts/python.exe -B run.py --help
& HybridDetection/.venv/Scripts/python.exe -B run.py test -q
& HybridDetection/.venv/Scripts/python.exe -B run.py verify-baselines --verify
```

Download host checkpoints from the link in
[HybridDetection/README.md](HybridDetection/README.md#checkpoints). Place
`gen1_mAP36.ckpt` and, for Gen4, `gen4_mAP29.ckpt` in `HybridDetection/`.
Datasets and extracted features are supplied separately. The fitted MDD model
is included at `code/conference_code/models/mdd.pkl`.

See [experiment commands](paper/docs/reproduce.md) and the
[paper-to-code map](paper/docs/paper_map.md). Upstream licenses accompany the
host and baseline source.
