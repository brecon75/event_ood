"""GPU batching/reset diagnostic, separate from task mAP and MDD AUROC."""
from project_paths import ROOT as PROJECT_ROOT, CODE

from experiments.paths import GEN1_TEST

import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import tables
import torch

ROOT = PROJECT_ROOT
sys.path.insert(0, str(ROOT))
from experiments.validation.batch_membranes import Stem, difference
from vmem_benchmark.monitor import VmemMonitor
from models.detection.spiking_backbone import spike_model
from utils.padding import InputPadderFromShape
from spikingjelly.clock_driven import functional
from spikingjelly.clock_driven.neuron import MultiStepParametricLIFNode
from conference_code.event_corruption.bins.streaming import submitted_frames
from event_corruption.corrupt.registry import apply_corruption, CORRUPTIONS
from event_corruption.corrupt.event_flood import EVENT_FLOOD_PARAMS


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def blocks():
    pieces = {'phi': ('phi', np.arange(2112)),
              'spatial': ('spatial', np.arange(1488)),
              'dispersion': ('spatial', np.arange(1408)),
              'organization_no_persistence': ('spatial', np.concatenate([np.arange(1408+20*i, 1424+20*i) for i in range(4)])),
              'persistence': ('spatial', np.concatenate([np.arange(1424+20*i, 1428+20*i) for i in range(4)]))}
    at = 0
    combined = {s: [] for s in ('mean', 'variance', 'kurtosis')}
    for layer, channels in enumerate((64, 128, 256, 256)):
        for j, stat in enumerate(combined):
            indices = np.arange(at+j*channels, at+(j+1)*channels)
            pieces[f'L{layer+1}_{stat}'] = ('phi', indices)
            combined[stat].append(indices)
        at += 3*channels
    pieces.update({s: ('phi', np.concatenate(v)) for s, v in combined.items()})
    return pieces


def run(stem, monitor, layers, x, batch, reset_each_chunk, amp):
    functional.reset_net(stem)
    monitor.reset()
    monitor.new_sequence()
    p_rows, s_rows = [], []
    shapes = None
    with torch.inference_mode():
        for start in range(0, len(x), batch):
            if reset_each_chunk:
                functional.reset_net(stem)
            monitor.reset()
            chunk = x[start:start+batch]
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                stem(chunk)
            sequences = [m.v_seq.detach() for m in layers]
            shapes = [list(v.shape) for v in sequences]
            for sample in range(len(chunk)):
                # Descriptor arithmetic stays float32, as in the existing hook.
                # Replace the last-state hook buffers by each intermediate state.
                monitor._v = {i: [v[sample].float().unsqueeze(1)] for i, v in enumerate(sequences)}
                p, s = monitor.collect_phi_and_spatial()
                p_rows.append(p[0].cpu().numpy().copy())
                s_rows.append(s[0].cpu().numpy().copy())
    torch.cuda.synchronize()
    return dict(phi=np.stack(p_rows), spatial=np.stack(s_rows)), shapes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recordings', type=int, default=3)
    parser.add_argument('--frames', type=int, default=16)
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/runs/revision/gpu_batch_membranes')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; do not silently fall back to CPU')
    if args.frames % 8 or args.frames < 8:
        raise ValueError('--frames must be a positive multiple of eight')
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint = ROOT/'HybridDetection/gen1_mAP36.ckpt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    source_state = saved.get('state_dict', saved)
    prefix = 'mdl.backbone.'
    weights = {k[len(prefix):]: v for k, v in source_state.items()
               if k.startswith(prefix+'features_01.') or k.startswith(prefix+'features_23.')}
    stem = Stem().eval()
    stem.load_state_dict(weights, strict=True)
    stem.cuda()
    del saved, source_state
    layers = [m for m in stem.modules() if isinstance(m, MultiStepParametricLIFNode)]
    monitor = VmemMonitor(stem)
    monitor.set_valid_frac((240/256, 304/320))
    padding = InputPadderFromShape((256, 320))
    files = sorted((GEN1_TEST).glob('*/labels_v2/labels.npz'))
    selected = np.linspace(0, len(files)-1, args.recordings, dtype=int).tolist()
    mode_specs = {'isolated_B1': (1, True), 'reset_B2': (2, True), 'reset_B8': (8, True),
                  'carry_B1': (1, False), 'carry_B2': (2, False), 'carry_B8': (8, False)}
    manifest = dict(status='running', torch=torch.__version__,
                    torchvision=importlib.metadata.version('torchvision'),
                    spikingjelly=importlib.metadata.version('spikingjelly'),
                    gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    strict_stem_keys=len(weights), requested_recording_indices=selected,
                    frames_per_condition=args.frames, conditions=['clean']+list(CORRUPTIONS),
                    severity=5, precisions=['float32', 'amp_float16'], modes=mode_specs,
                    tf32=False, cudnn_deterministic=True, seed=42, inputs=[],
                    persistence='Same causal window and chronological frame order for every mode; starts at zero at the window, not full recording history',
                    window_selection='Contiguous window centered on a seeded S5 flood center, using full-recording draws; diagnostic selection ensures flood coverage, not an unbiased performance sample',
                    limits='Stem descriptors only, no mAP or AUROC. B=8 groups consecutive frames, not actual random cross-recording validation batches. No claim of reproducing the complete official evaluation/reset lifecycle.')
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    metrics, controls, mode_shapes, archives = [], [], {}, {}
    pieces = blocks()
    original_forward = spike_model.Backbone.forward
    manifest['host_forward_file'] = str(Path(original_forward.__code__.co_filename).relative_to(ROOT))
    for sid in selected:
        sequence = files[sid].parent.parent
        h5 = sequence/'event_representations_v2/stacked_histogram_dt=50_nbins=10/event_representations.h5'
        with tables.open_file(str(h5)) as file:
            total = len(file.root.data)
            centers = np.random.default_rng([42, sid]).integers(0, total, EVENT_FLOOD_PARAMS[5][0])
            center = int(centers[len(centers)//2])
            start = min(max(0, center-args.frames//2), total-args.frames)
            clean = file.root.data[start:start+args.frames]
        if len(clean) != args.frames:
            raise RuntimeError('Recording too short')
        # Preserve sequence-wide draws while passing just this window. Dummy
        # prefix frames are discarded; no network state is warmed on them.
        dummy = np.zeros_like(clean[0])
        for family in manifest['conditions']:
            if family == 'clean':
                inputs = clean.copy()
            else:
                source = itertools.chain(itertools.repeat(dummy, start), iter(clean))
                stream = submitted_frames(source, family, 5, sid, total)
                inputs = np.stack(list(itertools.islice(stream, start, start+args.frames)))
                # Other five operators draw no recording-length-dependent
                # positions (polarity uses a full-length mask); verify directly.
                if family not in ('event_flood', 'polarity_flip'):
                    reference = apply_corruption(clean, None, family, 5, np.random.default_rng([42, sid]))
                    np.testing.assert_array_equal(inputs, reference)
            input_info = dict(sequence_index=sid, sequence=sequence.name, family=family,
                              start_frame=start, frames=args.frames, full_recording_frames=total,
                              sha256=hashlib.sha256(inputs.tobytes()).hexdigest(),
                              nonempty_frames=int(np.count_nonzero(np.any(inputs != 0, axis=(1, 2, 3)))),
                              changed_from_clean_frames=int(np.count_nonzero(np.any(inputs != clean, axis=(1, 2, 3)))))
            manifest['inputs'].append(input_info)
            x = padding.pad_tensor_ev_repr(torch.from_numpy(inputs).cuda().float())
            for precision, amp in [('float32', False), ('amp_float16', True)]:
                outputs = {}
                for mode, (batch, reset) in mode_specs.items():
                    values, shape = run(stem, monitor, layers, x, batch, reset, amp)
                    for array in values.values():
                        if not np.isfinite(array).all():
                            raise RuntimeError(f'Nonfinite descriptor in {sid}/{family}/{precision}/{mode}')
                    outputs[mode] = values
                    mode_shapes[precision+'/'+mode] = shape
                    for name, array in values.items():
                        archives[f's{sid}_{family}_{precision}_{mode}_{name}'] = array
                # Numerical repeat control and two batching/state controls.
                repeated, _ = run(stem, monitor, layers, x, 1, True, amp)
                pairs = [('repeat_B1', outputs['isolated_B1'], repeated),
                         ('carry_B2_vs_carry_B1', outputs['carry_B1'], outputs['carry_B2']),
                         ('carry_B8_vs_carry_B1', outputs['carry_B1'], outputs['carry_B8'])]
                for control, a, b in pairs:
                    for descriptor in ('phi', 'spatial'):
                        controls.append(dict(sequence_index=sid, family=family, precision=precision,
                                             control=control, descriptor=descriptor,
                                             **difference(a[descriptor].ravel(), b[descriptor].ravel())))
                for mode in mode_specs:
                    if mode == 'isolated_B1':
                        continue
                    for block, (source_name, indices) in pieces.items():
                        a = outputs['isolated_B1'][source_name][:, indices]
                        b = outputs[mode][source_name][:, indices]
                        for offset in range(args.frames):
                            metrics.append(dict(sequence_index=sid, family=family, precision=precision,
                                                mode=mode, block=block, frame=start+offset,
                                                offset=offset, position_in_chunk=offset % mode_specs[mode][0],
                                                **difference(a[offset], b[offset])))
                print(f'{sid} {family} {precision}: 6 modes + repeat finished; '
                      f'elapsed {time.perf_counter()-started:.1f}s', flush=True)
                write_csv(args.output/'controls.csv', controls)
                (args.output/'progress.json').write_text(json.dumps(dict(sequence_index=sid, family=family,
                                                                         precision=precision, elapsed=time.perf_counter()-started), indent=2))
            del x
            # Small descriptor banks only; no raw membrane trajectories retained.
            np.savez_compressed(args.output/'descriptors.npz', **archives)
    write_csv(args.output/'frame_differences.csv', metrics)
    write_csv(args.output/'controls.csv', controls)
    summary = []
    for precision in manifest['precisions']:
        for family in ['ALL'] + manifest['conditions']:
            for mode in list(mode_specs)[1:]:
                for block in pieces:
                    for subset in ['all', 'after_first_in_chunk']:
                        rows = [r for r in metrics if r['precision'] == precision and r['mode'] == mode
                                and r['block'] == block and (family == 'ALL' or r['family'] == family)
                                and (subset == 'all' or r['position_in_chunk'] != 0 or mode.startswith('carry'))]
                        if not rows:
                            continue
                        entry = dict(precision=precision, family=family, mode=mode, block=block,
                                     subset=subset, n_frames=len(rows), n_recordings=len({r['sequence_index'] for r in rows}))
                        for key in ['relative_l2', 'mae', 'cosine', 'changed_fraction']:
                            values = np.array([r[key] for r in rows])
                            entry[key+'_median'] = float(np.median(values))
                            entry[key+'_p10'] = float(np.quantile(values, .1))
                            entry[key+'_p90'] = float(np.quantile(values, .9))
                        summary.append(entry)
    write_csv(args.output/'summary.csv', summary)
    manifest.update(status='complete', seconds=time.perf_counter()-started,
                    unique_input_frames=len(manifest['inputs'])*args.frames,
                    stem_frame_evaluations=len(manifest['inputs'])*args.frames*len(manifest['precisions'])*(len(mode_specs)+1),
                    peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    node_v_seq_shapes=mode_shapes,
                    learned_tau=[float(1/m.w.detach().sigmoid()) for m in layers])
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    report = ['# GPU membrane batching/reset audit', '',
              f"GPU: {manifest['gpu']}; PyTorch {torch.__version__}; SpikingJelly {manifest['spikingjelly']}.",
              f"{args.recordings} recordings x {args.frames} frames x 7 conditions = {manifest['unique_input_frames']} unique frame/condition inputs.",
              'All four original SpikeBlocks loaded strictly from the Gen1 checkpoint. Descriptor arithmetic is float32.', '',
              'The comparison baseline is B=1 with a neuron reset before every frame.',
              'Reset-B2/B8 reset only at chunk starts; carry modes reset only at the window start.',
              'Persistence always accumulates chronologically over the same 16-frame test window.', '',
              '## Median per-frame relative L2 difference, all conditions', '',
              '| Precision | Execution | Moments | Spatial dispersion | Spatial organization, no persistence | Persistence |',
              '| --- | --- | ---: | ---: | ---: | ---: |']
    for precision in manifest['precisions']:
        for mode in list(mode_specs)[1:]:
            selected_rows = {r['block']: r for r in summary if r['family'] == 'ALL' and r['precision'] == precision
                             and r['mode'] == mode and r['subset'] == 'all'}
            report.append(f'| {precision} | {mode} | '+' | '.join(f"{selected_rows[b]['relative_l2_median']:.2%}"
                          for b in ['phi', 'dispersion', 'organization_no_persistence', 'persistence'])+' |')
    report += ['', '## Clean-only medians', '', '| Precision | Execution | Moments | Full spatial descriptor |',
               '| --- | --- | ---: | ---: |']
    for precision in manifest['precisions']:
        for mode in ['reset_B2', 'reset_B8', 'carry_B1']:
            select = {r['block']: r for r in summary if r['family'] == 'clean' and r['precision'] == precision
                      and r['mode'] == mode and r['subset'] == 'all'}
            report.append(f"| {precision} | {mode} | {select['phi']['relative_l2_median']:.2%} | {select['spatial']['relative_l2_median']:.2%} |")
    report += ['', '## Controls', '', '| Precision | Control | Maximum moment MAE across sequence/condition runs | Maximum spatial MAE |',
               '| --- | --- | ---: | ---: |']
    for precision in manifest['precisions']:
        for control in ['repeat_B1', 'carry_B2_vs_carry_B1', 'carry_B8_vs_carry_B1']:
            vals = {name: max(r['mae'] for r in controls if r['precision'] == precision
                             and r['control'] == control and r['descriptor'] == name) for name in ['phi', 'spatial']}
            report.append(f"| {precision} | {control} | {vals['phi']:.6g} | {vals['spatial']:.6g} |")
    report += ['', '## Interpretation and scope', '',
               '- Compare reset-B8 vs isolated-B1 to assess the actual reset/batch policy change.',
               '- Compare carry-B8 vs carry-B1 to isolate batching with the same state evolution. Spike thresholds can amplify small numerical differences.',
               '- Repeat-B1 establishes the numerical repeatability floor in this environment.',
               '- Relative L2 mixes moment scales; mean/variance/kurtosis and layer blocks are separately tabulated in summary.csv.',
               '- Near-zero persistence references can make relative errors very large; inspect MAE and changed fractions before interpreting those ratios.',
               '- Windows were selected around a seeded flood center to ensure actual flood coverage. Input activity and changed-frame counts are in the manifest.',
               '- Persistence starts at the diagnostic window, not the original recording start. This is not a reproduction of recording-wide benchmark persistence.',
               '- Original B=8 validation can group different recordings. This contiguous-window audit does not reproduce that sampler or its entire reset lifecycle.',
               '- No task mAP, MDD AUROC, or evidence that one execution protocol is scientifically preferable is reported.',
               f"- Runtime: {manifest['seconds']:.1f} seconds; peak allocated GPU memory: {manifest['peak_cuda_allocated_mib']:.0f} MiB."]
    (args.output/'RESULTS.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
    monitor.remove()
    print('\n'.join(report), flush=True)


if __name__ == '__main__':
    main()
