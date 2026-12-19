"""Score phi using the frozen experimental MDD."""
import argparse
from pathlib import Path
import numpy as np
import torch
from analysis.mdd import MDD


def score(phi, spatial, model_path):
    return MDD(model_path).score_branches(phi, spatial)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path, help='NPZ or PyTorch cache containing phi and phi_spatial')
    parser.add_argument('--model', type=Path, default=Path(__file__).resolve().parent / 'models/mdd.pkl')
    parser.add_argument('--output', default='scores.npz')
    args = parser.parse_args()
    if args.input.suffix == '.pt':
        data = torch.load(args.input, map_location='cpu', mmap=True, weights_only=True)
        result = score(data['phi'].numpy(), data['phi_spatial'].numpy(), args.model)
    else:
        with np.load(args.input) as data:
            result = score(data['phi'], data['phi_spatial'], args.model)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)


if __name__ == '__main__':
    main()
