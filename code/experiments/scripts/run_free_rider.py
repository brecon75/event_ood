"""Full-sequence random membrane control versus saved Input-MDD.

Native random initialization, no task training or checkpoint state in random arm.
Per-frame B1 reset matches packaged extraction; temporal bins remain neuron batch.
"""
from project_paths import ROOT as PROJECT_ROOT, CODE

import argparse
import csv
import hashlib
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
from experiments.fit_submitted_mdd import fit_submitted, save_model, score_fixed, MDD
from experiments.paper_mdd import assert_paper_mdd
from experiments.scripts.run_input_full_sequences import windows, save_csv, sha
from experiments.input_histograms import descriptor_backend
from experiments.input_cuda_corruptions import CudaCorruptionPlan
from experiments.input_geometry import sample_params
from spikingjelly.clock_driven import functional
from spikingjelly.clock_driven.neuron import MultiStepParametricLIFNode
from utils.padding import InputPadderFromShape
from vmem_benchmark.monitor import VmemMonitor

INPUT = ROOT/'artifacts/runs/revision/input_full_sequences'
OUT = ROOT/'artifacts/runs/revision/free_rider_full_sequences'
WIDTHS = (1, 64, 128)
MEMBRANE_MODES = ('random',)
REPORT_MODES = ('input', 'random')
# This predecessor has identical extraction/corruption code. Only legacy hash
# metadata handling is corrected below; retain its completed clean feature banks.
COMPATIBLE_CACHE_SCRIPTS = {'0c50f4a9b9192050aa4b706f62fc7e4fb828072f70dabda686fc935d76d1f6c4'}


def cached_clean_hash(bank, is_test):
    if is_test and 'clean_input_sha256' in bank.files:
        return str(bank['clean_input_sha256'])
    hashes = bank['input_sha256']
    # Older all31 banks store one pixel-byte hash per condition, clean first.
    if is_test:
        assert hashes.shape == (31,)
        return str(hashes[0])
    assert hashes.ndim == 0
    return str(hashes)


def state_hash(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def build(mode, seed):
    torch.manual_seed(seed)
    stem = Stem().eval()
    if mode == 'trained':
        checkpoint = torch.load(ROOT/'HybridDetection/gen1_mAP36.ckpt', map_location='cpu', weights_only=False)
        state = checkpoint.get('state_dict', checkpoint)
        prefix = 'mdl.backbone.'
        weights = {k[len(prefix):]: v for k, v in state.items()
                   if k.startswith(prefix+'features_01.') or k.startswith(prefix+'features_23.')}
        stem.load_state_dict(weights, strict=True)
    # Random arm never loads any checkpoint, including BN buffers or PLIF tau.
    return stem.cuda()


class Extractor:
    def __init__(self, stem):
        self.stem = stem
        self.layers = [m for m in stem.modules() if isinstance(m, MultiStepParametricLIFNode)]
        assert len(self.layers) == 4
        self.monitor = descriptor_backend()
        self.monitor.set_valid_frac((240/256, 304/320))
        self.padder = InputPadderFromShape((256, 320))

    def new_sequence(self):
        functional.reset_net(self.stem)
        self.monitor.new_sequence()

    def frame(self, frame):
        functional.reset_net(self.stem)
        x = self.padder.pad_tensor_ev_repr(frame[None].float())
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            self.stem(x)
        self.monitor._v = {i: [layer.v.detach().float().unsqueeze(1)]
                           for i, layer in enumerate(self.layers)}
        with torch.inference_mode():
            p, s = self.monitor.collect_phi_and_spatial()
        return p[0].cpu().numpy().copy(), s[0].cpu().numpy().copy()


def smoke(manifest):
    """Check direct hook parity, no checkpoint leakage, repeatable fresh init."""
    random = build('random', 42)
    h = state_hash(random)
    again = build('random', 42)
    assert state_hash(again) == h
    del again
    trained = build('trained', 42)
    assert state_hash(trained) != h
    changed = [k for k, v in random.state_dict().items()
               if not torch.equal(v, trained.state_dict()[k])]
    assert any('running_mean' in k for k in changed)
    assert any('neuron.w' in k for k in changed)
    for layer in random.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            assert torch.count_nonzero(layer.running_mean) == 0
            assert torch.all(layer.running_var == 1)
            assert int(layer.num_batches_tracked) == 0
        if isinstance(layer, MultiStepParametricLIFNode):
            assert float(layer.w.detach()) == 0.0  # native init_tau=2
    source = manifest['sources'][0]
    with tables.open_file(source['path']) as file:
        inputs = torch.from_numpy(file.root.data[:16]).cuda()
    result = {}
    for mode, stem in [('random', random), ('trained', trained)]:
        extract = Extractor(stem)
        reference = VmemMonitor(stem)
        reference.set_valid_frac((240/256, 304/320))
        extract.new_sequence()
        reference.new_sequence()
        start = time.perf_counter()
        for frame in inputs:
            reference.reset()
            p, s = extract.frame(frame)
            pr, sr = reference.collect_phi_and_spatial()
            np.testing.assert_array_equal(p, pr[0].cpu().numpy())
            np.testing.assert_array_equal(s, sr[0].cpu().numpy())
        assert reference._pers_n == extract.monitor._pers_n == 16
        for key in reference._pers_acc:
            torch.testing.assert_close(reference._pers_acc[key], extract.monitor._pers_acc[key], rtol=0, atol=0)
        for hook in reference._hooks:
            hook.remove()
        assert p.shape == (2112,) and s.shape == (1488,)
        assert np.isfinite(p).all() and np.isfinite(s).all()
        result[mode] = dict(seconds_16_frames=time.perf_counter()-start, state_sha256=state_hash(stem),
                            moments=2112, spatial=1488, original_hook_descriptor_parity='bit_exact',
                            persistence_parity='bit_exact')
    result.update(status='pass', random_seed=42, changed_state_entries=len(changed),
                  random_definition='Fresh native initialization; no checkpoint weights, normalization buffers, or learned tau')
    (OUT/'smoke_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


def summarize(manifest):
    """Paired within-recording comparisons; verify AUROCs via independent ranks."""
    all_rows = []
    with (INPUT/'within_recording_auroc.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            if r['branch'] == 'fused' and int(r['window']) in WIDTHS:
                all_rows.append(dict(mode='input', recording=int(r['recording']), family=r['family'],
                                     severity=int(r['severity']), window=int(r['window']), auroc=float(r['auroc'])))
    conditions = manifest['conditions']
    checks = 0
    max_error = 0.
    for mode in MEMBRANE_MODES:
        for sid in manifest['pools']['final']:
            with np.load(OUT/mode/'scores'/f'{sid}.npz') as bank:
                scored = bank['fused']
            n = next(s['frames'] for s in manifest['sources'] if s['recording'] == sid)
            assert scored.shape == (31, n) and np.isfinite(scored).all()
            for lane, (family, severity) in enumerate(conditions[1:], 1):
                for width in WIDTHS:
                    neg, pos = windows(scored[0], width), windows(scored[lane], width)
                    auc = float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))
                    sorted_neg = np.sort(neg)
                    rank_auc = float(np.mean((np.searchsorted(sorted_neg, pos, side='left')+
                                              np.searchsorted(sorted_neg, pos, side='right'))/2/len(neg)))
                    max_error = max(max_error, abs(auc-rank_auc))
                    assert abs(auc-rank_auc) < 1e-12
                    checks += 1
                    all_rows.append(dict(mode=mode, recording=sid, family=family, severity=severity, window=width, auroc=auc))
    save_csv(OUT/'within_recording_auroc.csv', all_rows)
    summaries, differences = [], []
    ids = manifest['pools']['final']
    draws = np.random.default_rng(42).integers(0, len(ids), (2000, len(ids)))
    selections = [('ALL', 0)]+[('MACRO', s) for s in range(1, 6)]+[tuple(c) for c in conditions[1:]]
    for family, severity in selections:
        for width in WIDTHS:
            values = {}
            for mode in REPORT_MODES:
                vals = np.array([np.mean([r['auroc'] for r in all_rows if r['mode'] == mode and
                                          r['recording'] == sid and r['window'] == width and
                                          (family in ('ALL', 'MACRO') or family == r['family']) and
                                          (severity == 0 or severity == r['severity'])]) for sid in ids])
                assert np.isfinite(vals).all()
                values[mode] = vals
                ci = np.quantile(vals[draws].mean(1), [.025, .975])
                summaries.append(dict(mode=mode, family=family, severity=severity, window=width,
                                      mean_auroc=float(vals.mean()), ci_low=float(ci[0]), ci_high=float(ci[1])))
            for left, right in [('random', 'input')]:
                delta = values[left]-values[right]
                ci = np.quantile(delta[draws].mean(1), [.025, .975])
                differences.append(dict(comparison=left+' minus '+right, family=family, severity=severity,
                                        window=width, mean_gap=float(delta.mean()), ci_low=float(ci[0]), ci_high=float(ci[1])))
    save_csv(OUT/'summary.csv', summaries)
    save_csv(OUT/'paired_differences.csv', differences)
    report = ['# Random-SNN free-rider ablation versus input', '',
              'Full sequences, identical recording pools and corruption seed 42. '
              'AUROCs are computed within recording and then averaged equally. '
              'Each arm has independently clean-fitted/calibrated submitted MDD.', '',
              'Input PCA-3 (6 moments); random membranes PCA-64 '
              '(2112 moments, 1488 spatial features). Native random initialization, '
              'one seed (42), with no checkpoint or task training. Neurons reset per '
              'frame in the random SNN; descriptor persistence resets only at recording boundaries. '
              'No trained-membrane experiment is required by this run.', '',
              '## All 30 conditions', '',
              '| Window | Input | Random SNN |', '| ---: | ---: | ---: |']
    def mean(mode, family, severity, width):
        return next(r['mean_auroc'] for r in summaries if (r['mode'], r['family'], r['severity'], r['window']) == (mode, family, severity, width))
    for width in WIDTHS:
        report.append(f'| {width} | '+' | '.join(f'{mean(m,"ALL",0,width):.3f}' for m in REPORT_MODES)+' |')
    for width in WIDTHS:
        report += ['', f'## S5, W={width}', '', '| Corruption | Input | Random SNN |',
                   '| --- | ---: | ---: |']
        for family in [c[0] for c in conditions[1:] if c[1] == 5]+['MACRO']:
            report.append('| '+family+' | '+' | '.join(f'{mean(m,family,5,width):.3f}' for m in REPORT_MODES)+' |')
    report += ['', 'All severity-specific values are in summary.csv. Paired whole-recording '
               'bootstrap intervals (2000 draws) are in paired_differences.csv. '
               'These intervals capture recording variability, not random-initialization variability. '
               'The random arm measures untrained architecture/descriptor information; it cannot '
               'establish robustness across initialization seeds. Input and membrane dimensions '
               'differ; this is not a dimension-matched descriptor ablation.', '']
    (OUT/'RESULTS.md').write_text('\n'.join(report), encoding='utf-8')
    (OUT/'verification.json').write_text(json.dumps(dict(status='pass', independently_checked_membrane_aurocs=checks,
                                                       maximum_auroc_error=max_error, input_verification=json.loads((INPUT/'verification.json').read_text()),
                                                       matched_recordings=True, full_sequences=True), indent=2))
    print('\n'.join(report), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    source = json.loads((INPUT/'protocol.json').read_text())
    assert source['status'] == 'complete'
    if args.smoke:
        smoke(source)
        return
    if args.report_only:
        summarize(source)
        return
    validation = json.loads((OUT/'smoke_verification.json').read_text())
    assert validation['status'] == 'pass'
    start_time = time.perf_counter()
    manifest = dict(status='running', paper_mdd=assert_paper_mdd(), input_protocol_sha256=sha(INPUT/'protocol.json'),
                    pools=source['pools'], sources=source['sources'], conditions=source['conditions'],
                    windows=WIDTHS, random_seed=42, random_definition=validation['random_definition'],
                    execution='B1 neuron reset per frame, original descriptor methods, full-recording persistence',
                    precision='AMP float16 neural forward; float32 descriptors',
                    pca_rank=dict(input=3, random=64), membrane_modes=list(MEMBRANE_MODES),
                    script_sha256=sha(Path(__file__)), monitor_sha256=sha(CODE/'vmem_benchmark/monitor.py'),
                    checkpoint_loaded=False,
                    corruption_seed=42, full_sequences=True, warmup_exclusion=0)
    (OUT/'protocol.json').write_text(json.dumps(manifest, indent=2))
    sources = {s['recording']: s for s in source['sources']}
    conditions = source['conditions']

    def progress(**data):
        data['seconds_this_invocation'] = time.perf_counter()-start_time
        (OUT/'progress.json').write_text(json.dumps(data, indent=2))
        print(json.dumps(data), flush=True)

    for mode in MEMBRANE_MODES:
        stem = build(mode, 42)
        identity = state_hash(stem)
        mode_dir = OUT/mode
        (mode_dir/'features').mkdir(parents=True, exist_ok=True)
        (mode_dir/'scores').mkdir(exist_ok=True)
        torch.save(stem.state_dict(), mode_dir/'stem_state.pt')
        extract = Extractor(stem)

        def features(sid, family='clean', severity=0):
            source_info = sources[sid]
            n = source_info['frames']
            path = mode_dir/'features'/f'{sid}_{family}_L{severity}.npz'
            key = dict(state_sha256=identity, script_sha256=manifest['script_sha256'],
                       monitor_sha256=manifest['monitor_sha256'], source=source_info,
                       family=family, severity=severity, corruption_seed=42,
                       input_protocol_sha256=manifest['input_protocol_sha256'])
            meta = path.with_suffix('.json')
            previous = json.loads(meta.read_text()) if meta.exists() else None
            if previous is not None and previous.get('script_sha256') in COMPATIBLE_CACHE_SCRIPTS:
                previous['script_sha256'] = key['script_sha256']
            if path.exists() and previous == key:
                with np.load(path) as bank:
                    p, s = bank['phi'], bank['spatial']
                assert p.shape == (n, 2112) and s.shape == (n, 1488)
                return p, s
            stat = Path(source_info['path']).stat()
            assert stat.st_size == source_info['h5_bytes'] and stat.st_mtime_ns == source_info['h5_mtime_ns']
            plan = None if family == 'clean' else CudaCorruptionPlan(family, sample_params(family, severity, 42, sid, (n,20,240,304)), (n,20,240,304))
            p, s = np.empty((n,2112),np.float32), np.empty((n,1488),np.float32)
            extract.new_sequence()
            clean_hash = hashlib.sha256()
            with tables.open_file(source_info['path']) as file:
                assert len(file.root.data) == n
                for at in range(0, n, 8):
                    clean = file.root.data[at:at+8]
                    clean_hash.update(clean.tobytes())
                    frames = torch.from_numpy(clean).cuda()
                    if plan is not None:
                        frames = plan.apply(frames, at)
                    for offset, frame in enumerate(frames):
                        p[at+offset], s[at+offset] = extract.frame(frame)
                    if at % 128 == 0:
                        progress(mode=mode, recording=sid, family=family, severity=severity, frame=at, total=n)
            assert extract.monitor._pers_n == n
            assert np.isfinite(p).all() and np.isfinite(s).all()
            # Verify the clean bytes against the input experiment's existing bank.
            input_path = INPUT/'features'/f'{sid}_{"all31" if source_info["pool"] == "final" else "clean"}.npz'
            with np.load(input_path) as bank:
                assert cached_clean_hash(bank, source_info['pool'] == 'final') == clean_hash.hexdigest()
            np.savez_compressed(path, phi=p, spatial=s, clean_sha256=np.array(clean_hash.hexdigest()))
            meta.write_text(json.dumps(key, indent=2))
            progress(mode=mode, recording=sid, family=family, severity=severity, stage='features_saved', frames=n)
            return p, s

        banks = {}
        for pool in ('fit','calib'):
            parts = [features(sid) for sid in source['pools'][pool]]
            banks[pool] = tuple(np.concatenate([pair[i] for pair in parts]) for i in (0,1))
        model, diagnostics = fit_submitted(*banks['fit'], *banks['calib'], rank=64)
        save_model(model, mode_dir/'mdd.pkl')
        restored = MDD(mode_dir/'mdd.pkl')
        a, b = score_fixed(model, *banks['calib']), score_fixed(restored, *banks['calib'])
        for branch in a:
            np.testing.assert_array_equal(a[branch], b[branch])
        (mode_dir/'fit_diagnostics.json').write_text(json.dumps(dict(**diagnostics, state_sha256=identity,
                                                                  serialization_score_parity='bit_exact'), indent=2))
        del banks, parts
        for sid in source['pools']['final']:
            predicted = []
            for family, severity in conditions:
                p, s = features(sid, family, severity)
                predicted.append(score_fixed(restored, p, s))
            scored = {branch: np.stack([r[branch] for r in predicted]) for branch in predicted[0]}
            np.savez_compressed(mode_dir/'scores'/f'{sid}.npz', **scored)
            progress(mode=mode, recording=sid, stage='all_conditions_scored')
        assert state_hash(stem) == identity, 'No neural parameters or normalization buffers may adapt'
        del stem, extract, model, restored
        torch.cuda.empty_cache()
    summarize(source)
    manifest.update(status='complete', seconds_this_invocation=time.perf_counter()-start_time)
    (OUT/'protocol.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        import traceback
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT/'failure.json').write_text(json.dumps(dict(error=repr(error), traceback=traceback.format_exc()), indent=2))
        raise
