"""Matched small PLIF reset/carry pilot; no architecture or weight edits."""
from project_paths import ROOT as PROJECT_ROOT, CODE

import sys, json, time, hashlib, argparse
from pathlib import Path
ROOT = PROJECT_ROOT
sys.path.insert(0, str(ROOT))
import numpy as np
import torch, tables
from sklearn.metrics import roc_auc_score
from experiments.trained_representations import TrainedExtractor
from experiments.fit_submitted_mdd import fit_submitted, score_fixed, save_model
from experiments.input_cuda_corruptions import CudaCorruptionPlan
from experiments.input_geometry import sample_params
from experiments.scripts.run_input_full_sequences import windows, save_csv
from experiments.scripts.run_free_rider import state_hash
from spikingjelly.clock_driven import functional

OUT = ROOT / 'artifacts/runs/revision/plif_carry_pilot_2x128'
FRAMES = 128


class CarryExtractor(TrainedExtractor):
    def membrane_frame(self, frame, carry):
        if not carry:
            functional.reset_net(self.host.backbone)
        self.spikes.clear()
        x = self.padder.pad_tensor_ev_repr(frame[None].float())
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            self.host.backbone(x, self.h_c)
        maps = {i: [layer.v.detach().float().unsqueeze(1)] for i, layer in enumerate(self.layers)}
        monitor = self.monitors['membrane']
        with torch.inference_mode():
            monitor._v = maps
            p, s = monitor.collect_phi_and_spatial()
        return p[0].cpu().numpy().copy(), s[0].cpu().numpy().copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--recordings', type=int, default=2)
    parser.add_argument('--frames', type=int, default=128)
    args = parser.parse_args()
    if not 1 <= args.recordings <= 8 or args.frames < 65:
        parser.error('Use 1-8 recordings per pool and at least 65 frames')
    global OUT, FRAMES
    FRAMES = args.frames
    OUT = ROOT / f'artifacts/runs/revision/plif_carry_pilot_{args.recordings}x{FRAMES}'
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'features').mkdir(exist_ok=True)
    (OUT / 'scores').mkdir(exist_ok=True)
    source = json.loads((ROOT / 'artifacts/runs/revision/input_full_sequences/protocol.json').read_text())
    pools = {k: source['pools'][k][:args.recordings] for k in ('fit', 'calib', 'final')}
    sources = {s['recording']: s for s in source['sources']}
    assert all(sources[sid]['frames'] >= FRAMES for ids in pools.values() for sid in ids)
    conditions = [('clean', 0)] + [(c, 5) for c, s in source['conditions'][1:] if s == 5]
    protocol = dict(status='running', pools=pools, frames_per_recording=FRAMES,
        conditions=conditions, windows=[1, 64], seed=42, pca_rank=64,
        state='reset every frame versus carry between frames; reset at every recording/condition boundary',
        interpretation='Cross-frame PLIF state intervention; not sequential integration across histogram bins. No retraining.',
        fitting='Separate clean-only MDD geometry/calibration per state policy; identical disjoint recording pools.',
        descriptor='Unchanged membrane descriptors; persistence active in both arms.',
        corruption='Original operators, seed42, full original recording length before selecting prefix.',
        checkpoint_sha256=hashlib.sha256((ROOT/'HybridDetection/gen1_mAP36.ckpt').read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    meta = OUT / 'protocol.json'
    meta.write_text(json.dumps(protocol, indent=2))
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    ex = CarryExtractor()
    identity = state_hash(ex.host)
    start = time.perf_counter()
    # Verify adapter against the unchanged reference extraction and repeatability.
    with tables.open_file(sources[pools['fit'][0]]['path']) as f:
        probe = torch.from_numpy(f.root.data[:2]).cuda()
    ex.new_sequence()
    reference = [ex.frame(x)['membrane'] for x in probe]
    ex.new_sequence()
    baseline = [ex.membrane_frame(x, False) for x in probe]
    assert all(np.array_equal(a, b) for r, v in zip(reference, baseline) for a, b in zip(r, v))
    ex.new_sequence()
    carried = [ex.membrane_frame(x, True) for x in probe]
    assert all(np.array_equal(a, b) for a, b in zip(baseline[0], carried[0]))
    delta = float(np.max(np.abs(baseline[1][0] - carried[1][0])))
    assert delta > 0, 'State intervention had no effect'
    ex.new_sequence()
    replay = [ex.membrane_frame(x, True) for x in probe]
    assert all(np.array_equal(a, b) for r, v in zip(carried, replay) for a, b in zip(r, v))
    protocol['adapter_verification'] = dict(reference_reset_bit_exact=True, first_frame_equal=True,
        carry_replay_bit_exact=True, second_frame_max_moment_change=delta)
    meta.write_text(json.dumps(protocol, indent=2))

    def features(policy, sid, family='clean', severity=0):
        path = OUT/'features'/f'{policy}_{sid}_{family}_S{severity}.npz'
        ex.new_sequence()
        n = sources[sid]['frames']
        plan = None if family == 'clean' else CudaCorruptionPlan(family,
            sample_params(family, severity, 42, sid, (n,20,240,304)), (n,20,240,304))
        with tables.open_file(sources[sid]['path']) as f:
            frames = torch.from_numpy(f.root.data[:FRAMES]).cuda()
        if plan is not None:
            frames = plan.apply(frames, 0)
        values = [ex.membrane_frame(x, policy == 'carry') for x in frames]
        p = np.stack([x[0] for x in values]); s = np.stack([x[1] for x in values])
        assert np.isfinite(p).all() and np.isfinite(s).all()
        assert ex.monitors['membrane']._pers_n == FRAMES
        np.savez_compressed(path, phi=p, spatial=s)
        print(json.dumps(dict(policy=policy, recording=sid, family=family, severity=severity,
            seconds=round(time.perf_counter()-start,1))), flush=True)
        return p, s

    rows = []
    for policy in ('reset', 'carry'):
        fit = [features(policy, sid) for sid in pools['fit']]
        cal = [features(policy, sid) for sid in pools['calib']]
        pf, sf = [np.concatenate([v[i] for v in fit]) for i in (0,1)]
        pc, sc = [np.concatenate([v[i] for v in cal]) for i in (0,1)]
        model, diagnostic = fit_submitted(pf, sf, pc, sc, rank=64)
        save_model(model, OUT/f'{policy}_mdd.pkl')
        (OUT/f'{policy}_fit.json').write_text(json.dumps(diagnostic, indent=2))
        for sid in pools['final']:
            clean = None
            for family, severity in conditions:
                p, s = features(policy, sid, family, severity)
                scores = score_fixed(model, p, s)
                np.savez_compressed(OUT/'scores'/f'{policy}_{sid}_{family}_S{severity}.npz', **scores)
                if family == 'clean':
                    clean = scores['fused']
                    continue
                for width in (1,64):
                    neg, pos = windows(clean,width), windows(scores['fused'],width)
                    auc = float(roc_auc_score(np.r_[np.zeros(len(neg)),np.ones(len(pos))],np.r_[neg,pos]))
                    rows.append(dict(policy=policy,recording=sid,family=family,severity=severity,
                        window=width,auroc=auc,n_clean=len(neg),n_corrupt=len(pos)))
    assert state_hash(ex.host) == identity
    save_csv(OUT/'within_recording_auroc.csv', rows)
    summary = []
    report = ['# PLIF cross-frame state pilot', '',
        f'{args.recordings} disjoint fit, {args.recordings} calibration and {args.recordings} held-out test recordings; first {FRAMES} frames each. '
        'All six original corruptions at S5. Separate clean-fitted MDD per state policy. '
        'Descriptor persistence retained in both arms; no architecture or weight changes.', '',
        '| Corruption (S5) | Reset W=1 | Carry W=1 | Reset W=64 | Carry W=64 |',
        '|---|---:|---:|---:|---:|']
    for family in [c for c,s in conditions[1:]]+['ALL']:
        vals = []
        for w in (1,64):
            for policy in ('reset','carry'):
                value = float(np.mean([r['auroc'] for r in rows if r['policy']==policy and r['window']==w
                    and (family=='ALL' or r['family']==family)]))
                summary.append(dict(policy=policy,family=family,window=w,mean_auroc=value))
                vals.append(f'{value:.3f}')
        report.append('| '+family+' | '+' | '.join(vals)+' |')
    report += ['', 'This tests carrying PLIF state between frames, not sequential recurrence between the ten histogram bins. '
        f'W=64 has {len(windows(np.zeros(FRAMES),64))} windows per recording; this is an exploratory pilot. '
        'The checkpoint was evaluated without retraining for the carry policy. Task mAP is not measured here.', '']
    save_csv(OUT/'summary.csv', summary)
    (OUT/'RESULTS.md').write_text('\n'.join(report), encoding='utf-8')
    protocol.update(status='complete',seconds=time.perf_counter()-start,host_weights_unchanged=True,
        host_state_sha256=identity,auroc_rows=len(rows))
    meta.write_text(json.dumps(protocol,indent=2))
    print('\n'.join(report),flush=True)


if __name__ == '__main__':
    main()
