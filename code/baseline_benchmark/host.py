"""Fresh extraction from the repository's frozen PLIF + ANN + YOLOX host."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = PROJECT_ROOT
def sha256(path):
    result = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


class HybridFeatures:
    def __init__(self, checkpoint, hybrid_dir, device='cuda', grid=1, patch_dimension=384):
        sys.path[:0] = [str(CODE / 'vmem_benchmark'), str(hybrid_dir)]
        import benchmark_config as cfg
        cfg.CKPT_PATH, cfg.HYBRID_DIR, cfg.DATASET = Path(checkpoint), Path(hybrid_dir), 'gen1'
        from model_loader import _remap_legacy_backbone_keys
        from omegaconf import OmegaConf
        from config.modifier import dynamically_modify_train_config
        from modules.utils.fetch import fetch_model_module
        from spikingjelly.clock_driven import functional
        from spikingjelly.clock_driven.neuron import MultiStepParametricLIFNode
        self.functional = functional
        # The local Gen1 checkpoint has NO LSTM weights. The repository already
        # supplies the matching no-LSTM architecture. Its old permissive loader
        # instantiates two random LSTMs; never use those for a paper baseline.
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        state = _remap_legacy_backbone_keys(saved.get('state_dict', saved))
        backbone_name = ('v1_attention' if any(k.startswith('mdl.backbone.lstm_') for k in state)
                         else 'v1_attention_no_lstm')
        config_dir = Path(hybrid_dir) / 'config'
        dataset = OmegaConf.merge(OmegaConf.load(config_dir / 'dataset/base.yaml'),
                                  OmegaConf.load(config_dir / 'dataset/gen1.yaml'))
        model = OmegaConf.merge(OmegaConf.load(config_dir / 'model/hybrid.yaml'),
                                OmegaConf.load(config_dir / 'model/hybrid_yolox/default.yaml').model)
        full_config = OmegaConf.create({'dataset': dataset, 'model': model,
            'hardware': {'gpus': 0, 'num_workers': {'eval': 0}}, 'batch_size': {'eval': 1},
            'training': {'precision': 32}, 'checkpoint': str(checkpoint),
            'checkpoint_load_strict': True, 'use_test_set': True})
        experiment = config_dir / 'experiment/gen1/small.yaml'
        if experiment.exists():
            full_config = OmegaConf.merge(full_config, OmegaConf.load(experiment))
        full_config.model.backbone.name = backbone_name
        dynamically_modify_train_config(full_config)
        self.module = fetch_model_module(config=full_config)
        self.module.load_state_dict(state, strict=True)
        self.module = self.module.to(device).eval()
        self.backbone = self.module.mdl.backbone
        self.module.requires_grad_(False)
        self.device, self.grid = device, grid
        self.patch_dimension = patch_dimension
        self.patch_embedding = None
        plifs = [(name, mod) for name, mod in self.backbone.named_modules()
                 if isinstance(mod, MultiStepParametricLIFNode)]
        if not plifs:
            raise RuntimeError('No PLIF nodes found in the current host')
        self.layer_name, self.neuron = plifs[-1]
        if device == 'cpu':
            for _, mod in plifs:
                mod.backend = 'torch'
        self.handle = self.neuron.register_forward_hook(self.capture)
        self.audit = {'plif_layer': self.layer_name, 'checkpoint_sha256': sha256(checkpoint),
                      'backbone_name': backbone_name, 'checkpoint_load_strict': True,
                      'missing_trainable_parameters': [], 'grid': grid,
                      'membrane_definition': 'module.v, mean over histogram-bin axis, spatial adaptive mean pooling',
                      'spike_definition': 'neuron output, sum over histogram-bin axis, spatial adaptive mean pooling',
                      'ann_definition': 'backbone_features[4], valid-region GAP',
                      'patch_definition': 'backbone_features[2,3], valid-region crop, upstream PatchCore embedding'}
        self.reset_sequence()

    def capture(self, module, inputs, output):
        self.raw_v = module.v.detach().float()
        self.raw_s = output.detach().float()

    def reset_sequence(self):
        self.states = {0: None, 1: None}
        self.functional.reset_net(self.backbone)

    @staticmethod
    def crop(x, fraction):
        h = max(1, round(x.shape[-2] * fraction[0]))
        w = max(1, round(x.shape[-1] * fraction[1]))
        return x[..., :h, :w]

    def frame(self, histogram):
        from baseline_benchmark.detectors import PatchEmbedding
        if histogram.ndim != 4 or histogram.shape[:2] != (1, 20):
            raise ValueError('Host extractor requires one N=1, C=20 Gen1 histogram at a time')
        self.functional.reset_net(self.backbone)
        self.raw_v = self.raw_s = None
        # PLIF reset each histogram; if a recurrent checkpoint is supplied,
        # retain LSTM state within a recording, reset between recordings/runs.
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=self.device.startswith('cuda')):
            x = histogram.to(self.device).float()
            padded = self.module.input_padder.pad_tensor_ev_repr(x)
            fraction = (x.shape[-2] / padded.shape[-2], x.shape[-1] / padded.shape[-1])
            maps, self.states = self.module.mdl.forward_backbone(x=padded, h_c=self.states)
            predictions, _ = self.module.mdl.forward_detect(backbone_features=maps)
        if not torch.isfinite(predictions).all():
            raise FloatingPointError('Nonfinite YOLOX predictions')
        self.last_prediction = predictions.detach().cpu()
        if self.raw_v is None or self.raw_s is None:
            raise RuntimeError('PLIF hook did not execute')
        self.audit.update(raw_v_shape=list(self.raw_v.shape), raw_spike_shape=list(self.raw_s.shape),
                          prediction_shape=list(predictions.shape), backbone_shapes={str(k): list(v.shape) for k, v in maps.items()})
        # This host folds its ten histogram bins into the PLIF batch axis.
        # Verify the actual layout instead of borrowing generic SNN axis rules.
        v, s = self.raw_v, self.raw_s
        if s.ndim == 5 and s.shape[0] == 1:
            s = s[0]
        if v.ndim != 4 or s.shape != v.shape or v.shape[0] != 10:
            raise ValueError(f'Unexpected host PLIF layout: v={v.shape}, spikes={s.shape}')
        if not torch.all((s == 0) | (s == 1)):
            raise ValueError('Hook output is not a binary spike tensor')
        v, s = self.crop(v, fraction), self.crop(s, fraction)
        membrane = F.adaptive_avg_pool2d(v.mean(0, keepdim=True), self.grid).flatten(1)
        spike = F.adaptive_avg_pool2d(s.sum(0, keepdim=True), self.grid).flatten(1)
        patch_maps = {str(k): self.crop(maps[k].float(), fraction) for k in [2, 3]}
        if self.patch_embedding is None:
            self.patch_embedding = PatchEmbedding({k: v.shape[1] for k, v in patch_maps.items()},
                                                  self.patch_dimension, self.device)
        data = {'membrane': membrane.cpu().numpy(), 'spike': spike.cpu().numpy(),
                'ann': self.crop(maps[4].float(), fraction).mean((2, 3)).cpu().numpy(),
                'patches': self.patch_embedding(patch_maps)}
        for name, value in data.items():
            if not np.isfinite(value).all():
                raise FloatingPointError(f'Nonfinite {name} features')
        self.audit['feature_shapes'] = {k: list(v.shape) for k, v in data.items()}
        return data

    def close(self):
        self.handle.remove()


def sequence_histograms(directory, corruption='clean', severity=0, seed=42, cap=0):
    import tables
    from corruption_wrap import apply_corruption_to_tensor
    path = Path(directory) / 'event_representations_v2/stacked_histogram_dt=50_nbins=10/event_representations.h5'
    with tables.open_file(str(path)) as f:
        n = min(len(f.root.data), cap) if cap else len(f.root.data)
        # Corruption semantics can depend on all frames in a recording, so apply
        # once per sequence, never independently to each scoring chunk.
        x = torch.from_numpy(f.root.data[:n])
    if corruption != 'clean':
        x = apply_corruption_to_tensor(x, corruption, severity, seed)
    return x
