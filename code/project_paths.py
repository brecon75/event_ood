"""Shared repository paths, independent of the current working directory."""
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
HOST = ROOT / 'HybridDetection'
ARTIFACTS = ROOT / 'artifacts'
