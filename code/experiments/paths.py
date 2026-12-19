"""Shared locations for paper experiments; raw data is supplied separately."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import os
from pathlib import Path

ROOT = PROJECT_ROOT
GEN1_ROOT = Path(os.environ.get('VMEM_GEN1_ROOT', ROOT / 'gen1'))
GEN1_TEST = GEN1_ROOT / 'test'
RUNS = ROOT / 'artifacts' / 'runs' / 'revision'
