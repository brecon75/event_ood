"""Tiny real-checkpoint B=1 vs B=2 membrane audit; not a performance benchmark."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import csv
import hashlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path

import numpy as np
import tables
import torch
from torch import nn

ROOT = PROJECT_ROOT
sys.path.insert(0, str(ROOT / 'HybridDetection'))
sys.path.insert(0, str(ROOT))
from models.detection.spiking_backbone.network_blocks import SpikeBlock
from utils.padding import InputPadderFromShape
from spikingjelly.clock_driven import functional
from spikingjelly.clock_driven.neuron import MultiStepParametricLIFNode
from vmem_benchmark.monitor import VmemMonitor


class Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.features_01 = nn.Sequential(SpikeBlock(2, 64), SpikeBlock(64, 128))
        self.features_23 = nn.Sequential(SpikeBlock(128, 256), SpikeBlock(256, 256, down_scale=0))

    def forward(self, x):
        x = torch.cat((x[:, :10].unsqueeze(2), x[:, 10:].unsqueeze(2)), dim=2)
        return self.features_23(self.features_01(x))


def difference(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    delta = b-a
    norm = np.linalg.norm(a)
    return dict(mae=float(np.abs(delta).mean()), max_abs=float(np.abs(delta).max()),
                relative_l2=float(np.linalg.norm(delta)/max(norm, 1e-12)),
                cosine=float(a@b/max(norm*np.linalg.norm(b), 1e-12)),
                changed_fraction=float((np.abs(delta) > 1e-6+1e-5*np.abs(a)).mean()))


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    started = time.perf_counter()
    checkpoint = ROOT / 'HybridDetection/gen1_mAP36.ckpt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = saved.get('state_dict', saved)
    stem = Stem().eval()
    prefix = 'mdl.backbone.'
    stem_state = {k[len(prefix):]: v for k, v in state.items()
                  if k.startswith(prefix+'features_01.') or k.startswith(prefix+'features_23.')}
    stem.load_state_dict(stem_state, strict=True)
    del saved, state
    layers = [m for m in stem.modules() if isinstance(m, MultiStepParametricLIFNode)]
    monitor = VmemMonitor(stem)
    files = sorted((ROOT / 'gen1/test').glob('*/labels_v2/labels.npz'))
    sequence = files[0].parent.parent
    h5 = sequence / 'event_representations_v2/stacked_histogram_dt=50_nbins=10/event_representations.h5'
    with tables.open_file(str(h5)) as file:
        candidates = file.root.data[64:80]
    active = np.count_nonzero(candidates, axis=(1, 2, 3)) > 0
    pair = np.flatnonzero(active[:-1] & active[1:])
    if not len(pair):
        raise RuntimeError('No two consecutive nonempty frames in the tiny candidate prefix')
    offset = int(pair[0])
    frame_ids = [64+offset, 65+offset]
    inputs = candidates[offset:offset+2].copy()
    del candidates
    print('Testing nonempty frames', frame_ids, flush=True)
    # The model config has partition_split_32=2; original padding rounds each
    # Gen1 dimension up to a multiple of 64 -> (256, 320).
    x = InputPadderFromShape((256, 320)).pad_tensor_ev_repr(torch.from_numpy(inputs).float())
    monitor.set_valid_frac((240/256, 304/320))
    arrays = {}
    shapes = {}
    with torch.inference_mode():
        for mode in ('isolated_B1', 'grouped_B2', 'carry_B1'):
            functional.reset_net(stem)
            monitor.reset()
            monitor.new_sequence()
            chunks = [x] if mode == 'grouped_B2' else [x[:1], x[1:]]
            phi, spatial = [], []
            for chunk in chunks:
                if mode == 'isolated_B1':
                    functional.reset_net(stem)
                monitor.reset()
                stem(chunk)
                sequences = [layer.v_seq.detach() for layer in layers]
                shapes[mode] = [list(v.shape) for v in sequences]
                for sample in range(len(chunk)):
                    if mode != 'grouped_B2':
                        hooked_phi = monitor.collect_phi().clone()
                    # v_seq axis 0 is the actual node integration axis. Recover
                    # the state after EACH sample, not just the final module.v.
                    monitor._v = {i: [v[sample].unsqueeze(1)] for i, v in enumerate(sequences)}
                    if mode != 'grouped_B2':
                        torch.testing.assert_close(monitor.collect_phi(), hooked_phi, rtol=0, atol=0)
                    p, s = monitor.collect_phi_and_spatial()
                    phi.append(p[0].numpy().copy())
                    spatial.append(s[0].numpy().copy())
            arrays[mode+'_phi'] = np.stack(phi)
            arrays[mode+'_spatial'] = np.stack(spatial)
            print(mode, 'done', flush=True)
    rows = []
    for alternative in ('grouped_B2', 'carry_B1'):
        for descriptor in ('phi', 'spatial'):
            base, other = arrays['isolated_B1_'+descriptor], arrays[alternative+'_'+descriptor]
            for sample, frame in enumerate(frame_ids):
                rows.append(dict(comparison=alternative+'_vs_isolated_B1', descriptor=descriptor,
                                 frame=frame, **difference(base[sample], other[sample])))
            if descriptor == 'phi':
                offset = 0
                for layer, channels in enumerate((64, 128, 256, 256)):
                    for stat_index, stat in enumerate(('mean', 'variance', 'kurtosis')):
                        block = slice(offset+stat_index*channels, offset+(stat_index+1)*channels)
                        rows.append(dict(comparison=alternative+'_vs_isolated_B1',
                                         descriptor=f'L{layer+1}_{stat}', frame=frame_ids[1],
                                         **difference(base[1, block], other[1, block])))
                    offset += 3*channels
    controls = {name: difference(arrays['carry_B1_'+name].ravel(), arrays['grouped_B2_'+name].ravel())
                for name in ('phi', 'spatial')}
    manifest = dict(sequence=sequence.name, frames=frame_ids, conditions='clean only',
                    checkpoint=str(checkpoint.relative_to(ROOT)),
                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    strict_stem_keys=len(stem_state), device='cpu', precision='float32',
                    torch=torch.__version__, spikingjelly=importlib.metadata.version('spikingjelly'),
                    input_sha256=hashlib.sha256(inputs.tobytes()).hexdigest(),
                    input_nonzero_counts=[int(np.count_nonzero(v)) for v in inputs],
                    input_counts=[int(v.sum()) for v in inputs],
                    node_v_seq_shapes=shapes,
                    tau=[float(1/m.w.detach().sigmoid()) for m in layers],
                    controls_grouped_B2_vs_carry_B1=controls,
                    persistence='same two-frame causal history; starts at zero at the test prefix',
                    seconds=time.perf_counter()-started,
                    limits='Two clean consecutive frames; B=2, not full B=8 validation. '
                           'SNN stem only; same learned weights and original blocks. '
                           'No mAP, MDD AUROC, corruption or full-recording persistence evaluation. '
                           'CPU float32 environment differs from submitted CUDA/AMP execution.')
    out = ROOT / 'artifacts/runs/revision/tiny_batch_membranes_nonempty'
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'descriptors.npz', **arrays)
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    with (out/'differences.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = ['# Tiny membrane batching comparison', '',
              f'Sequence: `{sequence.name}`; clean frames {frame_ids}; CPU float32.', '',
              'Both runs use the original four SpikeBlocks with strictly loaded checkpoint weights.',
              'B=1 isolated resets neurons before each frame. B=2 resets once before the pair.',
              'B=1 carry is a control that retains state between the same two frames.', '',
              '| Comparison | Descriptor | Frame | Relative L2 difference | Mean absolute difference | Cosine | Changed coordinates |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        if row['descriptor'] in ('phi', 'spatial'):
            report.append(f"| {row['comparison']} | {row['descriptor']} | {row['frame']} | "
                          f"{row['relative_l2']:.2%} | {row['mae']:.6g} | {row['cosine']:.6f} | {row['changed_fraction']:.2%} |")
    report.extend(['', 'Changed coordinate: absolute difference > 1e-6 + 1e-5 * abs(reference).', '',
                   'Relative L2 of concatenated moments mixes statistic blocks. Use the layer/statistic',
                   'rows in differences.csv to distinguish mean, variance and kurtosis effects.', '',
                   'Grouped-B2 versus carry-B1 control:', '```json', json.dumps(controls, indent=2), '```', '',
                   'Limits: '+manifest['limits']])
    (out/'RESULTS.md').write_text('\n'.join(report)+'\n')
    print('\n'.join(report), flush=True)
    monitor.remove()


if __name__ == '__main__':
    main()
