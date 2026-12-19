"""Run with: python -m baseline_benchmark.run --smoke --output ..."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from baseline_benchmark.detectors import Suite
from baseline_benchmark.host import HybridFeatures, ROOT, sequence_histograms, sha256

CORRUPTIONS = ['hot_pixel', 'event_flood', 'temporal_jitter', 'polarity_flip',
               'event_rate_shift', 'spatial_dropout']


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


class Reservoir:
    """Uniform priority reservoir; aligned rows across all supplied feature keys."""
    def __init__(self, capacity, seed):
        if capacity < 1:
            raise ValueError('Reservoir capacity must be positive')
        self.capacity, self.rng = capacity, np.random.default_rng(seed)
        self.keys = np.empty(0)
        self.data = {}
        self.seen = 0

    def add(self, data):
        n = len(next(iter(data.values())))
        if any(len(x) != n for x in data.values()):
            raise ValueError('Reservoir feature rows do not align')
        keys = np.r_[self.keys, self.rng.random(n)]
        merged = {k: np.concatenate([self.data[k], v]) if k in self.data else v.copy()
                  for k, v in data.items()}
        if len(keys) > self.capacity:
            ix = np.argpartition(keys, self.capacity - 1)[:self.capacity]
            keys = keys[ix]
            merged = {k: v[ix] for k, v in merged.items()}
        self.keys, self.data = keys, merged
        self.seen += n


def make_protocol(data_root, smoke):
    import tables
    from analysis.vmem_utils import pool_ranges
    paths = sorted(Path(data_root).glob('*/labels_v2/labels.npz'))
    if len(paths) < 4:
        raise ValueError('Need >=4 recordings with labels_v2/labels.npz to form disjoint pools')
    recordings = []
    for i, label in enumerate(paths):
        path = label.parent.parent
        h5 = path / 'event_representations_v2/stacked_histogram_dt=50_nbins=10/event_representations.h5'
        with tables.open_file(str(h5)) as f:
            shape = [int(v) for v in f.root.data.shape]
        if len(shape) != 4 or shape[1:] != [20, 240, 304] or shape[0] < 1:
            raise ValueError(f'Not a supported Gen1 histogram sequence: {h5}: {shape}')
        recordings.append({'id': i, 'name': path.name, 'frames': shape[0]})
    lengths = [s['frames'] for s in recordings]
    ranges = pool_ranges(sum(lengths), lengths)
    offsets = np.r_[0, np.cumsum(lengths)]
    pools = {name: [s['id'] for i, s in enumerate(recordings)
                    if offsets[i] >= lo and offsets[i + 1] <= hi]
             for name, (lo, hi) in ranges.items()}
    if any(not v for v in pools.values()):
        raise ValueError('Canonical split produced an empty pool')
    if smoke:
        pools = {'fit': pools['fit'][:2], 'calib': pools['calib'][:1],
                 'sensitivity': [], 'final': pools['final'][:2]}
    return {'recordings': recordings, 'pools': pools, 'canonical_frame_ranges': ranges,
            'split': 'sequence-aligned 50/10/10/30 percent by frame count',
            'smoke': smoke, 'positive_label': 'corrupted/OOD=1',
            'note': 'Smoke results validate execution only; do not report them as paper performance.' if smoke else
                    'Full supplied split. No sensitivity-pool data used by this fixed-configuration runner.'}


def chunks(host, args, record, corruption='clean', severity=0):
    host.reset_sequence()
    hist = sequence_histograms(args.data_root / record['name'], corruption, severity,
                               seed=[args.seed, record['id']], cap=args.frames_per_sequence)
    pending = []
    for frame in range(len(hist)):
        pending.append(host.frame(hist[frame:frame + 1]))
        if len(pending) == args.chunk_frames or frame == len(hist) - 1:
            yield frame - len(pending) + 1, {k: np.concatenate([x[k] for x in pending]) for k in pending[0]}
            pending.clear()


def fit_suite(host, args, protocol):
    vectors = Reservoir(args.fit_frames, args.seed)
    patches = Reservoir(args.fit_patches, args.seed + 1)
    for sid in protocol['pools']['fit']:
        record = protocol['recordings'][sid]
        print(f'Extract fit recording {sid}: {record["name"]}', flush=True)
        for first, data in chunks(host, args, record):
            vectors.add({**{k: v for k, v in data.items() if k != 'patches'},
                         'frame_id': np.arange(first, first + len(data['ann'])),
                         'sequence_id': np.full(len(data['ann']), sid)})
            patches.add({'patches': data['patches'].reshape(-1, data['patches'].shape[-1])})
    suite = Suite(k=args.k, coreset=args.coreset, device=args.device,
                  flow_blocks=args.flow_blocks, flow_hidden=args.flow_hidden)
    suite.fit({**vectors.data, **patches.data})
    np.savez_compressed(args.output / 'fit_frame_ids.npz',
                        sequence_id=vectors.data['sequence_id'], frame_id=vectors.data['frame_id'])
    write_json(args.output / 'fit_report.json', {
        'frames_seen': vectors.seen, 'frames_retained': len(vectors.keys),
        'patches_seen': patches.seen, 'patches_retained_before_coreset': len(patches.keys),
        'patchcore_reference_patches': suite.detectors['patchcore'][1].bank_size,
        'dime_rank': suite.detectors['dime'][1].rank,
        'flow_training_losses': suite.detectors['fde_glow_reproduction'][1].losses,
        'detector_fit_timings': suite.timings,
    })
    return suite


def score_recording(host, suite, args, record, pool, corruption, severity):
    path = args.output / 'scores' / pool / f'{corruption}_L{severity}' / f'{record["id"]:05d}.npz'
    n = min(record['frames'], args.frames_per_sequence) if args.frames_per_sequence else record['frames']
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if not np.array_equal(saved['frame_id'], np.arange(n)) or int(saved['sequence_id']) != record['id']:
                raise ValueError(f'Invalid cached recording: {path}')
            return {key: saved[key].copy() for key in suite.detectors}
    print(f'Score {pool} recording {record["id"]}: {corruption} L{severity}', flush=True)
    accum = {name: [] for name in suite.detectors}
    for _, data in chunks(host, args, record, corruption, severity):
        scores = suite.score(data)
        for name, values in scores.items():
            accum[name].append(values)
    result = {name: np.concatenate(values) for name, values in accum.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f, frame_id=np.arange(n), sequence_id=record['id'], **result)
    temp.replace(path)
    return result


def score_pool(host, suite, args, protocol, pool, corruption='clean', severity=0):
    scores = [score_recording(host, suite, args, protocol['recordings'][sid], pool, corruption, severity)
              for sid in protocol['pools'][pool]]
    return {name: np.concatenate([x[name] for x in scores]) for name in suite.detectors}


def metrics(clean, corrupt, threshold):
    labels = np.r_[np.zeros(len(clean)), np.ones(len(corrupt))]
    scores = np.r_[clean, corrupt]
    fpr, tpr, _ = roc_curve(labels, scores)
    return {'auroc': float(roc_auc_score(labels, scores)),
            'aupr_ood_positive': float(average_precision_score(labels, scores)),
            'fpr_at_95_ood_tpr': float(fpr[np.flatnonzero(tpr >= .95)[0]]),
            'clean_fpr_at_calibrated_threshold': float(np.mean(clean > threshold)),
            'corrupt_tpr_at_calibrated_threshold': float(np.mean(corrupt > threshold)),
            'threshold': threshold, 'clean_frames': len(clean), 'corrupt_frames': len(corrupt)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=ROOT / 'test')
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'HybridDetection/gen1_mAP36.ckpt')
    p.add_argument('--hybrid-dir', type=Path, default=ROOT / 'HybridDetection')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--stage', choices=['all', 'fit', 'evaluate'], default='all')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--frames-per-sequence', type=int, default=0, help='0=full recordings; any positive cap is a pilot')
    p.add_argument('--chunk-frames', type=int, default=8)
    p.add_argument('--fit-frames', type=int, default=20000, help='Uniform clean-fit frame reservoir size')
    p.add_argument('--fit-patches', type=int, default=100000, help='Uniform clean-fit patch reservoir before coreset')
    p.add_argument('--coreset', type=float, default=.01)
    p.add_argument('--k', type=int, default=None)
    p.add_argument('--grid', type=int, default=1, help='Spatial pooling grid for membrane/spike vectors')
    p.add_argument('--patch-dimension', type=int, default=384)
    p.add_argument('--flow-blocks', type=int, default=10)
    p.add_argument('--flow-hidden', type=int, default=2048)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--corruptions', nargs='+', choices=CORRUPTIONS, default=CORRUPTIONS)
    p.add_argument('--severities', nargs='+', type=int, choices=range(1, 6), default=[1, 2, 3, 4, 5])
    args = p.parse_args(argv)
    args.k = args.k if args.k is not None else (2 if args.smoke else 50)
    if args.smoke:
        args.frames_per_sequence = args.frames_per_sequence or 4
        args.fit_patches = min(args.fit_patches, 2000)
    for name in ['chunk_frames', 'fit_frames', 'fit_patches', 'grid', 'patch_dimension', 'flow_blocks', 'flow_hidden', 'k']:
        if getattr(args, name) < 1:
            p.error(f'--{name.replace("_", "-")} must be positive')
    if args.frames_per_sequence < 0 or not 0 < args.coreset < 1:
        p.error('Invalid frame cap or coreset fraction')
    for name in ['data_root', 'checkpoint', 'hybrid_dir', 'output']:
        setattr(args, name, getattr(args, name).resolve())
    return args


def main(argv=None):
    args = parse_args(argv)
    from baseline_benchmark.bootstrap import verify_sources
    verify_sources()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use --device cpu explicitly')
    start = time.perf_counter()
    protocol = make_protocol(args.data_root, args.smoke)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ['stage', 'output']}
    config['checkpoint_sha256'] = sha256(args.checkpoint)
    config['source_lock_sha256'] = sha256(Path(__file__).with_name('sources.json'))
    config['adapter_sha256'] = {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')}
    config['host_source_sha256'] = {
        str(p.relative_to(args.hybrid_dir)).replace('\\', '/'): sha256(p)
        for directory in ['models', 'modules', 'config', 'data', 'utils']
        for p in sorted((args.hybrid_dir / directory).rglob('*'))
        if p.is_file() and p.suffix in ['.py', '.yaml', '.yml']}
    config['corruption_source_sha256'] = {str(p.relative_to(CODE / 'event_corruption')).replace('\\', '/'): sha256(p)
        for p in sorted((CODE / 'event_corruption/corrupt').rglob('*.py'))}
    fingerprint = hashlib.sha256(json.dumps([config, protocol], sort_keys=True).encode()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())['fingerprint'] != fingerprint:
        raise ValueError('Output belongs to a different configuration/source version. Choose a new --output directory.')
    env = {}
    for package in ['torch', 'torchvision', 'numpy', 'scikit-learn', 'faiss-cpu', 'spikingjelly', 'timm']:
        env[package] = importlib.metadata.version(package)
    write_json(manifest_path, {'fingerprint': fingerprint, 'config': config, 'protocol': protocol, 'environment': env,
                              'status': 'running', 'smoke': args.smoke})
    host = HybridFeatures(args.checkpoint, args.hybrid_dir, args.device, args.grid, args.patch_dimension)
    try:
        fitted = args.output / 'detectors.joblib'
        if fitted.exists():
            suite = joblib.load(fitted)  # Local artifact produced by this runner; never load untrusted files.
        elif args.stage == 'evaluate':
            raise FileNotFoundError('Run --stage fit first with the same configuration')
        else:
            suite = fit_suite(host, args, protocol)
            temp = fitted.with_suffix('.tmp')
            joblib.dump(suite, temp)
            temp.replace(fitted)
        if args.stage != 'fit':
            calibration = score_pool(host, suite, args, protocol, 'calib')
            thresholds = {name: float(np.quantile(x, .95, method='higher')) for name, x in calibration.items()}
            write_json(args.output / 'thresholds.json', thresholds)
            clean = score_pool(host, suite, args, protocol, 'final')
            rows = []
            for corruption in args.corruptions:
                for severity in args.severities:
                    shifted = score_pool(host, suite, args, protocol, 'final', corruption, severity)
                    for name in suite.detectors:
                        rows.append({'detector': name, 'corruption': corruption, 'severity': severity,
                                     **metrics(clean[name], shifted[name], thresholds[name])})
            with (args.output / 'metrics.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        if 'feature_shapes' in host.audit or not (args.output / 'host_audit.json').exists():
            write_json(args.output / 'host_audit.json', host.audit)
        write_json(args.output / 'timings.json', {'wall_seconds': time.perf_counter() - start, 'detectors': suite.timings,
                   'note': 'Scoring includes CPU transfers where applicable; cached recordings are not retimed. Not a deployment latency benchmark.'})
        manifest = json.loads(manifest_path.read_text())
        manifest['status'] = 'fit_complete' if args.stage == 'fit' else 'complete'
        write_json(manifest_path, manifest)
        print(f'Completed {args.stage}; results: {args.output}', flush=True)
    finally:
        host.close()


if __name__ == '__main__':
    main()
