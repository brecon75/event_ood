"""Real-checkpoint checks for pooling, frozen weights, reset and hook invariance."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import argparse
from pathlib import Path

import numpy as np
import torch

from baseline_benchmark.host import HybridFeatures, ROOT, sequence_histograms
from baseline_benchmark.run import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'HybridDetection/gen1_mAP36.ckpt')
    p.add_argument('--hybrid-dir', type=Path, default=ROOT / 'HybridDetection')
    p.add_argument('--data-root', type=Path, default=ROOT / 'test')
    p.add_argument('--output', type=Path, default=ROOT / 'artifacts/runs/baselines/host_checks.json')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    host = HybridFeatures(args.checkpoint, args.hybrid_dir, args.device)
    directory = sorted(args.data_root.glob('*/labels_v2/labels.npz'))[0].parent.parent
    histogram = sequence_histograms(directory, cap=2)
    initial = {k: v.detach().cpu().clone() for k, v in host.module.state_dict().items()}
    try:
        features = host.frame(histogram[:1])
        prediction = host.last_prediction.clone()
        # Independently calculate the feature definitions from the captured raw arrays.
        raw_v = host.raw_v.cpu().numpy()[:, :, :30, :38]
        raw_s = host.raw_s.cpu().numpy()[0, :, :, :30, :38]
        np.testing.assert_allclose(features['membrane'][0], raw_v.mean((0, 2, 3)), atol=2e-6)
        np.testing.assert_allclose(features['spike'][0], raw_s.sum(0).mean((1, 2)), atol=2e-6)
        host.frame(histogram[1:2])
        host.reset_sequence()
        replay = host.frame(histogram[:1])
        for key in features:
            np.testing.assert_allclose(features[key], replay[key], atol=1e-6, rtol=1e-6)
        # Disable hooks and compare the ordinary full-host YOLOX prediction.
        host.handle.remove()
        host.reset_sequence()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=args.device.startswith('cuda')):
            padded = host.module.input_padder.pad_tensor_ev_repr(histogram[:1].to(args.device).float())
            maps, _ = host.module.mdl.forward_backbone(x=padded, h_c=host.states)
            unhooked, _ = host.module.mdl.forward_detect(backbone_features=maps)
        torch.testing.assert_close(prediction, unhooked.cpu(), atol=0, rtol=0)
        for key, value in host.module.state_dict().items():
            torch.testing.assert_close(initial[key], value.cpu(), atol=0, rtol=0)
        assert all(not p.requires_grad for p in host.module.parameters())
        write_json(args.output, {'status': 'passed', 'checks': [
            'strict checkpoint load', 'raw membrane pooling parity', 'raw spike count pooling parity',
            'sequence-reset replay parity', 'hook-free YOLOX prediction exact equality',
            'all host weights and persistent buffers unchanged', 'host gradients disabled'], 'host': host.audit})
        print(f'All seven real-host checks passed: {args.output}', flush=True)
    finally:
        host.close()


if __name__ == '__main__':
    main()
