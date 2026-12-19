"""Recording-paired B=1/B=8 MDD audit with independent clean fits and real W=64.

No AUROC pools scores from different test recordings. Persistence starts at the
recording start and is never reset at an evaluation window or GPU batch boundary.
"""
from project_paths import ROOT as PROJECT_ROOT, CODE

from experiments.paths import GEN1_TEST

import hashlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path

import numpy as np
import tables
import torch
from sklearn.metrics import roc_auc_score

ROOT = PROJECT_ROOT
sys.path.insert(0, str(ROOT))
from experiments.validation.batch_membranes import Stem
from experiments.validation.batch_membranes_gpu import write_csv
from experiments.fit_submitted_mdd import fit_submitted, score_fixed, save_model, MDD
from vmem_benchmark.monitor import VmemMonitor
from utils.padding import InputPadderFromShape
from spikingjelly.clock_driven import functional
from spikingjelly.clock_driven.neuron import MultiStepParametricLIFNode
from conference_code.event_corruption.bins.streaming import submitted_frames
from event_corruption.corrupt.registry import CORRUPTIONS, apply_corruption

FRAMES, WARMUP = 320, 64
WIDTHS = (1, 8, 16, 32, 64)
MODES = {'B1': 1, 'B8': 8}


def aggregate(values, width, rolling):
    values = np.asarray(values, np.float64)
    if len(values) < width:
        raise ValueError('Insufficient evaluation frames')
    if rolling:
        # Direct window reductions avoid cancellation when a large flood score
        # is followed by ordinary clean-scale scores. Prefix-sum subtraction
        # can otherwise perturb near-tied rankings in the rolling diagnostic.
        return np.lib.stride_tricks.sliding_window_view(values, width).mean(axis=1)
    n = len(values)//width*width
    return values[:n].reshape(-1, width).mean(1)


def extract(stem, monitor, layers, padder, inputs, batch):
    """Bound GPU memory to a batch, with exactly one persistence update/frame."""
    functional.reset_net(stem)
    monitor.reset()
    monitor.new_sequence()
    moment, spatial = [], []
    with torch.inference_mode():
        for offset in range(0, len(inputs), batch):
            functional.reset_net(stem)
            monitor.reset()
            x = padder.pad_tensor_ev_repr(torch.from_numpy(inputs[offset:offset+batch]).cuda().float())
            with torch.autocast('cuda', dtype=torch.float16):
                stem(x)
            seqs = [layer.v_seq.detach() for layer in layers]
            for index in range(len(x)):
                monitor._v = {i: [v[index].float().unsqueeze(1)] for i, v in enumerate(seqs)}
                p, s = monitor.collect_phi_and_spatial()
                moment.append(p[0].cpu().numpy().copy())
                spatial.append(s[0].cpu().numpy().copy())
            del x, seqs
    p, s = np.stack(moment), np.stack(spatial)
    if monitor._pers_n != len(inputs):
        raise AssertionError('Persistence was not updated exactly once/frame')
    if not np.isfinite(p).all() or not np.isfinite(s).all():
        raise RuntimeError('Nonfinite descriptors')
    return p, s


def source_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    out = ROOT/'artifacts/runs/revision/within_recording_batch_test'
    out.mkdir(parents=True, exist_ok=True)
    (out/'features').mkdir(exist_ok=True)
    (out/'models').mkdir(exist_ok=True)
    files = sorted((GEN1_TEST).glob('*/labels_v2/labels.npz'))
    prior = json.loads((ROOT/'artifacts/runs/revision/gpu_mdd_separate_refits/manifest.json').read_text())
    lengths = {}
    for sid, label in enumerate(files):
        path = label.parent.parent/'event_representations_v2/stacked_histogram_dt=50_nbins=10/event_representations.h5'
        with tables.open_file(str(path)) as file:
            lengths[sid] = len(file.root.data)
    eligible = [sid for sid in lengths if lengths[sid]>=FRAMES]
    if any(lengths[sid]<FRAMES for sid in prior['fit_recordings']):
        raise RuntimeError('A proposed fit recording is too short; declare a new fitting pool')
    fit_ids, cal_ids = list(prior['fit_recordings']), []
    replacements = []
    reserved = set(fit_ids+prior['test_recordings']+prior['calibration_recordings'])
    for target in prior['calibration_recordings']:
        sid = target if lengths[target]>=FRAMES else min((i for i in eligible if i not in reserved), key=lambda i: (abs(i-target), i))
        cal_ids.append(sid)
        reserved.add(sid)
        if sid!=target:
            replacements.append(dict(pool='calibration', original=target, original_length=lengths[target], replacement=sid,
                                     rule='Nearest unused eligible recording ID; ties choose lower ID; no feature/corruption inspection'))
    excluded = set(fit_ids+cal_ids+prior['test_recordings'])
    candidates = [sid for sid in eligible if sid not in excluded]
    test_ids = [candidates[i] for i in np.linspace(0, len(candidates)-1, 6, dtype=int)]
    assert not(set(fit_ids)&set(cal_ids) or set(fit_ids)&set(test_ids) or set(cal_ids)&set(test_ids))
    assert not(set(test_ids)&set(prior['test_recordings']))
    checkpoint = ROOT/'HybridDetection/gen1_mAP36.ckpt'
    fingerprint = dict(checkpoint=source_hash(checkpoint), torch=torch.__version__,
                       spikingjelly=importlib.metadata.version('spikingjelly'),
                       monitor=source_hash(CODE/'vmem_benchmark/monitor.py'),
                       stem=source_hash(ROOT/'HybridDetection/models/detection/spiking_backbone/network_blocks.py'),
                       frames=FRAMES, warmup=WARMUP, modes=MODES, precision='AMP float16 / float32 descriptors',
                       fit_ids=fit_ids, cal_ids=cal_ids, test_ids=test_ids, tf32=False)
    manifest = dict(status='running', fingerprint=fingerprint,
                    protocol='All AUROC computed within each recording; equal-recording macro averaging, never cross-recording score pooling',
                    fit_recordings=fit_ids, calibration_recordings=cal_ids, test_recordings=test_ids,
                    eligibility_min_frames=FRAMES,
                    excluded_short_recordings=[dict(recording=sid, frames=n) for sid,n in lengths.items() if n<FRAMES],
                    calibration_replacements=replacements,
                    gpu=torch.cuda.get_device_name(0), frames_per_recording=FRAMES, warmup_frames=WARMUP,
                    evaluated_frames_per_recording=FRAMES-WARMUP, widths=list(WIDTHS),
                    aggregations=['nonoverlap', 'rolling_stride1'], severity=5, conditions=['clean']+list(CORRUPTIONS),
                    selection='Six new test recordings evenly spaced across remaining sorted IDs, excluded from previous pilots and clean fit/calibration. First 320 frames; no corruption-dependent window selection.',
                    persistence='Accumulates from actual frame 0 continuously; reset only at recording/run start. First 64 frames warm up; evaluate 64:320. Same history protocol in clean fit/calibration/test.',
                    independent_fit='Every feature standardizer, PCA-64 basis, covariance model, organization reference and calibration fitted anew for each execution policy from clean data only',
                    fit_frames=len(fit_ids)*(FRAMES-WARMUP), calibration_frames=len(cal_ids)*(FRAMES-WARMUP),
                    bootstrap='2000 paired whole-recording draws, seed 42; each draw preserves all families/widths/modes; descriptive intervals with six recordings',
                    scope='AMP-only S5 descriptor/MDD diagnostic, six test recordings. B8 groups consecutive frames, not original cross-recording validation sampler. Prefix history only, no full-recording evaluation or task mAP.',
                    inputs=[])
    (out/'protocol.json').write_text(json.dumps(manifest, indent=2))
    stem = Stem().eval()
    checkpoint_data = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = checkpoint_data.get('state_dict', checkpoint_data)
    prefix = 'mdl.backbone.'
    weights = {k[len(prefix):]: v for k, v in state.items()
               if k.startswith(prefix+'features_01.') or k.startswith(prefix+'features_23.')}
    stem.load_state_dict(weights, strict=True)
    stem.cuda()
    del checkpoint_data, state
    layers = [m for m in stem.modules() if isinstance(m, MultiStepParametricLIFNode)]
    monitor = VmemMonitor(stem)
    monitor.set_valid_frac((240/256, 304/320))
    padder = InputPadderFromShape((256, 320))

    def load_input(sid):
        sequence = files[sid].parent.parent
        path = sequence/'event_representations_v2/stacked_histogram_dt=50_nbins=10/event_representations.h5'
        with tables.open_file(str(path)) as file:
            if len(file.root.data)<FRAMES:
                raise RuntimeError(f'Recording {sid} too short; do not silently substitute')
            return file.root.data[:FRAMES], len(file.root.data), sequence.name

    def get_features(sid, family, inputs, total, pool):
        path = out/'features'/f'{sid}_{family}.npz'
        metadata_path = path.with_suffix('.json')
        extraction_fingerprint = {k:v for k,v in fingerprint.items() if k not in ('fit_ids','cal_ids','test_ids')}
        key = dict(fingerprint=extraction_fingerprint, sid=sid, family=family, severity=5,
                   input_sha256=hashlib.sha256(inputs.tobytes()).hexdigest(), total_recording_frames=total)
        previous_key = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
        if previous_key is not None:
            # Pool assignments do not affect a recording's event inputs,
            # network state evolution, or descriptor extraction. Validate all
            # actual extraction settings and input hashes when resuming.
            previous_key['fingerprint'] = {k:v for k,v in previous_key['fingerprint'].items()
                                           if k not in ('fit_ids','cal_ids','test_ids')}
        if path.exists() and previous_key==key:
            bank = np.load(path)
            values = {name: bank[name] for name in bank.files}
            cache = True
        else:
            values = {}
            for mode, batch in MODES.items():
                p, s = extract(stem, monitor, layers, padder, inputs, batch)
                values[mode+'_phi'], values[mode+'_spatial'] = p, s
            np.savez_compressed(path, **values)
            metadata_path.write_text(json.dumps(key, indent=2))
            cache = False
        print(f'{pool} {sid} {family}: {FRAMES} frames x B1/B8 {"cached" if cache else "extracted"}; '
              f'{time.perf_counter()-started:.1f}s', flush=True)
        (out/'progress.json').write_text(json.dumps(dict(pool=pool, recording=sid, family=family,
                                                       seconds=time.perf_counter()-started), indent=2))
        return values

    pools = {'fit': {}, 'calib': {}}
    for pool, ids in [('fit', fit_ids), ('calib', cal_ids)]:
        parts = {}
        for sid in ids:
            inputs, total, name = load_input(sid)
            features = get_features(sid, 'clean', inputs, total, pool)
            manifest['inputs'].append(dict(pool=pool, recording=sid, name=name, frames=FRAMES,
                                           input_sha256=hashlib.sha256(inputs.tobytes()).hexdigest()))
            for key, value in features.items():
                parts.setdefault(key, []).append(value[WARMUP:])
            del inputs, features
        pools[pool] = {key: np.concatenate(value) for key, value in parts.items()}
    models, calibration_scores, fit_meta = {}, {}, {}
    for mode in MODES:
        print('Fresh independent fit:', mode, flush=True)
        pf, sf = pools['fit'][mode+'_phi'], pools['fit'][mode+'_spatial']
        pc, sc = pools['calib'][mode+'_phi'], pools['calib'][mode+'_spatial']
        model, diagnostics = fit_submitted(pf, sf, pc, sc)
        path = out/'models'/f'{mode}.pkl'
        save_model(model, path)
        restored = MDD(path)
        a, b = score_fixed(model, pc, sc), score_fixed(restored, pc, sc)
        for branch in a:
            np.testing.assert_array_equal(a[branch], b[branch])
        models[mode] = restored
        calibration_scores[mode] = a
        fit_meta[mode] = dict(**diagnostics, sha256=source_hash(path), serialization_score_parity='bit_exact')
    (out/'fit_diagnostics.json').write_text(json.dumps(fit_meta, indent=2))
    del pools

    thresholds = {}
    for mode in MODES:
        clean = calibration_scores[mode]['fused']
        for width in WIDTHS:
            for rolling in (False, True):
                if width==1 and rolling:
                    continue
                values = np.concatenate([aggregate(clean[i:i+FRAMES-WARMUP], width, rolling)
                                         for i in range(0, len(clean), FRAMES-WARMUP)])
                thresholds[(mode, width, rolling)] = float(np.quantile(values, .95))

    results, operating, saved_scores, affected = [], [], {}, []
    for sid in test_ids:
        clean, total, name = load_input(sid)
        sequence_scores = {}
        changed = {}
        for family in manifest['conditions']:
            inputs = clean.copy() if family=='clean' else np.stack(list(submitted_frames(iter(clean), family, 5, sid, total)))
            if family not in ('clean', 'event_flood'):
                np.testing.assert_array_equal(inputs, apply_corruption(clean, None, family, 5, np.random.default_rng([42, sid])))
            changed[family] = np.any(inputs!=clean, axis=(1, 2, 3))
            features = get_features(sid, family, inputs, total, 'test')
            manifest['inputs'].append(dict(pool='test', recording=sid, name=name, family=family,
                                           total_frames=total, extracted_frames=FRAMES,
                                           changed_input_frames_after_warmup=int(changed[family][WARMUP:].sum()),
                                           input_sha256=hashlib.sha256(inputs.tobytes()).hexdigest()))
            for mode in MODES:
                scores = score_fixed(models[mode], features[mode+'_phi'], features[mode+'_spatial'])
                sequence_scores[(family, mode)] = {branch: value[WARMUP:] for branch, value in scores.items()}
                for branch, values in scores.items():
                    saved_scores[f's{sid}_{family}_{mode}_{branch}'] = values
            del inputs, features
        # Each ROC below has exactly ONE recording's clean/corrupt scores.
        for family in manifest['conditions'][1:]:
            mask = changed[family][WARMUP:]
            for width in WIDTHS:
                for rolling in (False, True):
                    if width==1 and rolling:
                        continue
                    agg_name = 'rolling_stride1' if rolling else 'nonoverlap'
                    changed_counts = aggregate(mask.astype(float), width, rolling)*width
                    affected.append(dict(recording=sid, family=family, window=width, aggregation=agg_name,
                                         total_windows=len(changed_counts), directly_affected_windows=int((changed_counts>0).sum()),
                                         changed_frames=int(mask.sum())))
                    for mode in MODES:
                        for branch in ('B1', 'B2', 'B3', 'fused'):
                            neg = aggregate(sequence_scores[('clean', mode)][branch], width, rolling)
                            pos = aggregate(sequence_scores[(family, mode)][branch], width, rolling)
                            auc = float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))
                            results.append(dict(recording=sid, mode=mode, family=family, branch=branch,
                                                window=width, aggregation=agg_name, n_clean=len(neg), n_corrupt=len(pos), auroc=auc))
                            if branch=='fused':
                                threshold = thresholds[(mode, width, rolling)]
                                operating.append(dict(recording=sid, mode=mode, family=family, window=width,
                                                      aggregation=agg_name, threshold=threshold,
                                                      calibration_nominal_fpr=.05,
                                                      clean_fpr=float(np.mean(neg>threshold)), tpr=float(np.mean(pos>threshold))))
        write_csv(out/'within_recording_auroc.csv', results)
        write_csv(out/'operating_points.csv', operating)
        write_csv(out/'input_coverage.csv', affected)
        np.savez_compressed(out/'scores.npz', **saved_scores)
        (out/'protocol.json').write_text(json.dumps(manifest, indent=2))
        del clean, sequence_scores

    # Bootstrap whole recordings, preserving paired methods and all corruptions.
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(test_ids), (2000, len(test_ids)))
    summaries = []
    for width in WIDTHS:
        for aggregation in ('nonoverlap', 'rolling_stride1'):
            if width==1 and aggregation=='rolling_stride1':
                continue
            for family in ['MACRO']+manifest['conditions'][1:]:
                values = {}
                for mode in MODES:
                    sequence_values = []
                    for sid in test_ids:
                        rows = [r for r in results if r['recording']==sid and r['mode']==mode
                                and r['window']==width and r['aggregation']==aggregation and r['branch']=='fused'
                                and (family=='MACRO' or r['family']==family)]
                        sequence_values.append(np.mean([r['auroc'] for r in rows]))
                    values[mode] = np.array(sequence_values)
                for label, data in [('B1', values['B1']), ('B8', values['B8']), ('B8_minus_B1', values['B8']-values['B1'])]:
                    bootstrap = data[draws].mean(1)
                    summaries.append(dict(family=family, window=width, aggregation=aggregation, comparison=label,
                                          mean=float(data.mean()), ci_low=float(np.quantile(bootstrap, .025)),
                                          ci_high=float(np.quantile(bootstrap, .975)),
                                          n_recordings=len(test_ids), min_recording=float(data.min()), max_recording=float(data.max())))
    write_csv(out/'summary.csv', summaries)
    manifest.update(status='complete', seconds=time.perf_counter()-started,
                    test_frame_condition_inputs=len(test_ids)*FRAMES*7,
                    test_evaluated_frame_condition_inputs=len(test_ids)*(FRAMES-WARMUP)*7,
                    gpu_stem_frame_evaluations=(len(fit_ids)+len(cal_ids)+len(test_ids)*7)*FRAMES*2,
                    peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    (out/'protocol.json').write_text(json.dumps(manifest, indent=2))
    report = ['# Within-recording B=1 versus B=8: independent MDD fits', '',
              '**No cross-recording score pooling is used for any AUROC in this test.**', '',
              f'Test recordings: {test_ids}. For each, extract frames 0:320, warm up 0:64 and evaluate 64:320.',
              f'Fit recordings: {fit_ids} (2048 clean fitting frames after warm-up).',
              f'Calibration recordings: {cal_ids} (1024 clean calibration frames after warm-up).',
              'All pools are recording-disjoint; test recordings were excluded from earlier pilots.',
              'AMP float16 on GPU; descriptors float32. Each detector is completely refitted for its own policy.',
              'B1 resets neurons each frame; B8 resets each eight-frame chunk. Persistence is retained from actual frame 0.', '',
              '## Mean within-recording AUROC, averaged equally across six families and six recordings', '',
              '| Window | Aggregation | B1 | B8 | B8 minus B1 | Paired recording-bootstrap 95% interval |',
              '| ---: | --- | ---: | ---: | ---: | --- |']
    for width in WIDTHS:
        for aggregation in ('nonoverlap', 'rolling_stride1'):
            rows = {r['comparison']: r for r in summaries if r['window']==width and r['aggregation']==aggregation and r['family']=='MACRO'}
            if not rows:
                continue
            a, b, d = rows['B1']['mean'], rows['B8']['mean'], rows['B8_minus_B1']
            report.append(f"| {width} | {aggregation} | {a:.3f} | {b:.3f} | {d['mean']:+.3f} | [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] |")
    report += ['', '## Non-overlapping W=64 by family', '',
               '| Corruption | B1 | B8 | B8 minus B1 |', '| --- | ---: | ---: | ---: |']
    for family in manifest['conditions'][1:]:
        rows = {r['comparison']: r for r in summaries if r['window']==64 and r['aggregation']=='nonoverlap' and r['family']==family}
        report.append(f"| {family} | {rows['B1']['mean']:.3f} | {rows['B8']['mean']:.3f} | {rows['B8_minus_B1']['mean']:+.3f} |")
    report += ['', '## Required interpretation', '',
               '- Every AUROC compares clean and corrupted windows from the same recording, with the same frame positions/history. Only the resulting AUROCs are averaged across recordings.',
               '- No test-recording centering, clean-score adaptation, label-based threshold selection, or corruption-based fitting is performed.',
               '- W=8 has 32 non-overlap windows/class/recording; W=64 has four/class/recording (24/class total across six separate ROCs).',
               '- Rolling windows check batch-phase sensitivity. They overlap and are not independent; uncertainty resamples recordings, not windows.',
               '- The primary summary includes all windows, including those with no directly modified inputs for intermittent flood/polarity operators. input_coverage.csv records those counts; they are not silently excluded.',
               '- All normalization, PCA, covariance, organization and calibration parameters are freshly fitted on clean data per policy. Original network weights remain fixed.',
               '- Persistence is accumulated from frame zero in each 320-frame prefix, not reset at batch or score-window boundaries. The same warm-up/evaluation positions are used in every pool.',
               '- This remains a six-recording S5 diagnostic, not a full benchmark or task mAP experiment. Bootstrap intervals are descriptive with only six recording clusters.',
               '- B8 uses consecutive frames; reproducing the authors\' random cross-recording batching and exact reset lifecycle is a different experiment.',
               f"- Runtime: {manifest['seconds']:.1f}s; GPU peak allocation: {manifest['peak_cuda_allocated_mib']:.0f} MiB."]
    (out/'RESULTS.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
    monitor.remove()
    print('\n'.join(report), flush=True)


if __name__ == '__main__':
    main()
