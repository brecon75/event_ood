"""Full-recording, repeated-seed input residual geometry on a fixed coarse grid."""
from experiments.paths import GEN1_TEST

import argparse
import json
from itertools import combinations

import numpy as np
import pandas as pd
import tables

from experiments.geometry import ROOT, OUT, CORRS
from event_corruption.corrupt.registry import apply_corruption
from event_corruption.corrupt.hot_pixel import HOT_PIXEL_PARAMS
from event_corruption.corrupt.event_flood import EVENT_FLOOD_PARAMS, BURST_RADIUS
from event_corruption.corrupt.temporal_jitter import TEMPORAL_JITTER_PARAMS
from event_corruption.corrupt.polarity_flip import POLARITY_FLIP_PARAMS
from event_corruption.corrupt.event_rate_shift import EVENT_RATE_PARAMS
from event_corruption.corrupt.spatial_dropout import SPATIAL_DROPOUT_PARAMS

SEEDS = (42, 43, 44)
T_BINS = 16
Y_BINS = 16
X_BINS = 19


def sample_params(name, severity, seed, sid, shape):
    n, _, h, w = shape
    rng = np.random.default_rng([seed, sid])
    if name == 'hot_pixel':
        count, add = HOT_PIXEL_PARAMS[severity]
        return (rng.integers(0, h, size=count), rng.integers(0, w, size=count), add)
    if name == 'event_flood':
        count, frac, add = EVENT_FLOOD_PARAMS[severity]
        ph, pw = max(1, int(h*frac)), max(1, int(w*frac))
        centers = rng.integers(0, n, size=count)
        ys = rng.integers(0, max(1, h-ph+1), size=count)
        xs = rng.integers(0, max(1, w-pw+1), size=count)
        return list(zip(centers, ys, xs)), ph, pw, add
    if name == 'temporal_jitter':
        limit = TEMPORAL_JITTER_PARAMS[severity]
        return int(rng.integers(-limit, limit+1)), int(rng.integers(-limit, limit+1))
    if name == 'polarity_flip':
        return rng.random(size=n) < POLARITY_FLIP_PARAMS[severity]
    if name == 'event_rate_shift':
        under, over = EVENT_RATE_PARAMS[severity]
        direction = int(rng.integers(0, 2))
        return (under if direction == 0 else over), ('under' if direction == 0 else 'over')
    if name == 'spatial_dropout':
        count, yf, xf = SPATIAL_DROPOUT_PARAMS[severity]
        rh, rw = max(1, int(h*yf)), max(1, int(w*xf))
        rects = [(int(rng.integers(0, max(1, h-rh+1))),
                  int(rng.integers(0, max(1, w-rw+1)))) for _ in range(count)]
        return rects, rh, rw
    raise ValueError(name)


def corrupt_chunk(clean, name, params, start):
    end = start + len(clean)
    if name in ('hot_pixel', 'event_flood'):
        out = clean.astype(np.int16)
        if name == 'hot_pixel':
            ys, xs, add = params
            for y, x in zip(ys, xs):
                out[:, :, y, x] += add
        else:
            bursts, ph, pw, add = params
            for center, y, x in bursts:
                lo, hi = max(start, int(center)-BURST_RADIUS), min(end, int(center)+BURST_RADIUS+1)
                if hi > lo:
                    out[lo-start:hi-start, :, y:y+ph, x:x+pw] += add
        return np.clip(out, 0, 255).astype(np.uint8)
    if name == 'temporal_jitter':
        out = np.zeros_like(clean)
        for offset, shift in ((0, params[0]), (10, params[1])):
            if shift == 0:
                out[:, offset:offset+10] = clean[:, offset:offset+10]
            elif shift > 0:
                out[:, offset+shift:offset+10] = clean[:, offset:offset+10-shift]
            else:
                out[:, offset:offset+10+shift] = clean[:, offset-shift:offset+10]
        return out
    if name == 'polarity_flip':
        out = clean.copy()
        mask = params[start:end]
        if mask.any():
            out[mask, :10] = clean[mask, 10:]
            out[mask, 10:] = clean[mask, :10]
        return out
    if name == 'event_rate_shift':
        return np.clip(np.rint(clean.astype(np.float32)*params[0]), 0, 255).astype(np.uint8)
    if name == 'spatial_dropout':
        out = clean.copy()
        rects, rh, rw = params
        for y, x in rects:
            out[:, :, y:y+rh, x:x+rw] = 0
        return out
    raise ValueError(name)


def validate_chunk_equivalence():
    rng = np.random.default_rng(7)
    sample = rng.integers(0, 20, size=(9, 20, 32, 32), dtype=np.uint8)
    for name in CORRS:
        for severity in range(1, 6):
            expected = apply_corruption(sample, None, name, severity, np.random.default_rng([42, 11]))
            params = sample_params(name, severity, 42, 11, sample.shape)
            actual = np.concatenate([corrupt_chunk(sample[i:i+3], name, params, i) for i in range(0, 9, 3)])
            if not np.array_equal(expected, actual):
                raise AssertionError(f'Chunk equivalence failed: {name} L{severity}')


def summarize_recording(sid, path, severities):
    with tables.open_file(str(path)) as file:
        source = file.root.data
        n, channels, h, w = source.shape
        assert channels == 20 and h % Y_BINS == 0 and w % X_BINS == 0
        keys = [(severity, seed, name) for severity in severities for seed in SEEDS for name in CORRS]
        params = {key: sample_params(key[2], key[0], key[1], sid, source.shape) for key in keys}
        vectors = {key: np.zeros((T_BINS, channels, Y_BINS, X_BINS), dtype=np.float64) for key in keys}
        for start in range(0, n, 8):
            clean = source[start:min(n, start+8)]
            time_bins = np.minimum((np.arange(start, start+len(clean))*T_BINS)//n, T_BINS-1)
            for key in keys:
                corrupted = corrupt_chunk(clean, key[2], params[key], start)
                delta = corrupted.astype(np.int16) - clean.astype(np.int16)
                reduced = delta.reshape(len(clean), channels, Y_BINS, h//Y_BINS, X_BINS, w//X_BINS).sum(axis=(3, 5))
                np.add.at(vectors[key], time_bins, reduced)
        return vectors, params, n


def cosine(a, b):
    den = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a, b)/den) if den > 0 else np.nan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--all-severities', action='store_true')
    parser.add_argument('--limit', type=int, default=0, help='Evenly spaced exploratory subset of final recordings')
    args = parser.parse_args()
    validate_chunk_equivalence()
    severities = tuple(range(1, 6)) if args.all_severities else (5,)
    final = json.loads((OUT/'protocol.json').read_text())['pool_sequence_ids']['final']
    # The final pool ends with an exceptional 17-frame recording (ID 385).
    # Exclude it from the evenly spaced small-sample run to keep duration comparable.
    eligible = [sid for sid in final if sid != 385] if args.limit else final
    ids = [eligible[i] for i in np.linspace(0, len(eligible)-1, args.limit, dtype=int)] if args.limit else final
    if args.limit == 6:
        # Retain the validated four-recording sample and add two intervening recordings.
        ids = [212, 225, 241, 270, 285, 313]
    paths = sorted((GEN1_TEST).glob('*/labels_v2/labels.npz'))
    stem = 'input_full_all' if args.all_severities else 'input_full_L5'
    if args.limit:
        stem += f'_dev{args.limit}'
    pair_rows, within_rows, magnitude_rows = [], [], []
    # Reuse a validated single-recording timing run when it belongs to this sample.
    if args.limit and (OUT/'input_full_L5_dev1_pairs.csv').exists() and 212 in ids and severities == (5,):
        for suffix, rows in [('pairs', pair_rows), ('within', within_rows), ('magnitudes', magnitude_rows)]:
            rows.extend(pd.read_csv(OUT/f'input_full_L5_dev1_{suffix}.csv').to_dict('records'))
    if args.limit == 6 and severities == (5,):
        for suffix, rows in [('pairs', pair_rows), ('within', within_rows), ('magnitudes', magnitude_rows)]:
            prior = pd.read_csv(OUT/f'input_full_L5_dev4_{suffix}.csv')
            rows.clear()
            rows.extend(prior.to_dict('records'))
    completed = {row['sequence_id'] for row in pair_rows}
    for index, sid in enumerate(ids, 1):
        if sid in completed:
            print(f'{index}/{len(ids)} recording {sid}: reused validated timing run', flush=True)
            continue
        folder = paths[sid].parent.parent/'event_representations_v2/stacked_histogram_dt=50_nbins=10'
        candidates = [folder/'event_representations_ds2_nearest.h5', folder/'event_representations.h5']
        path = next(p for p in candidates if p.exists())
        vectors, params, n = summarize_recording(sid, path, severities)
        for severity in severities:
            for seed in SEEDS:
                for name in CORRS:
                    vector = vectors[severity, seed, name].ravel()
                    magnitude_rows.append(dict(sequence_id=sid, frames=n, severity=severity, seed=seed,
                                               corruption=name, norm=float(np.linalg.norm(vector)),
                                               rate_direction=params[severity, seed, name][1] if name=='event_rate_shift' else ''))
                for a, b in combinations(CORRS, 2):
                    pair_rows.append(dict(sequence_id=sid, frames=n, severity=severity, seed=seed,
                                          a=a, b=b, cosine=cosine(vectors[severity, seed, a].ravel(),
                                                                vectors[severity, seed, b].ravel())))
            for name in CORRS:
                for seed_a, seed_b in combinations(SEEDS, 2):
                    within_rows.append(dict(sequence_id=sid, frames=n, severity=severity, corruption=name,
                                            seed_a=seed_a, seed_b=seed_b,
                                            cosine=cosine(vectors[severity, seed_a, name].ravel(),
                                                          vectors[severity, seed_b, name].ravel())))
        pd.DataFrame(pair_rows).to_csv(OUT/f'{stem}_pairs.csv', index=False)
        pd.DataFrame(within_rows).to_csv(OUT/f'{stem}_within.csv', index=False)
        pd.DataFrame(magnitude_rows).to_csv(OUT/f'{stem}_magnitudes.csv', index=False)
        print(f'{index}/{len(ids)} recording {sid}: {n} frames', flush=True)
    metadata = dict(status='exploratory; final pool previously examined', sequence_ids=ids, severities=severities,
                    seeds=SEEDS, grid=[T_BINS, 20, Y_BINS, X_BINS], spatial_bins='sum 15x16 pixels per cell',
                    temporal_bins='16 equal-duration frame-index groups',
                    metric='signed cosine of clean-subtracted full-recording input histogram residuals',
                    within='same family, different seeds on the same recording',
                    note='chunk implementation validated exactly against the original generators on short arrays; small-sample selection excludes exceptional 17-frame recording 385')
    (OUT/f'{stem}_protocol.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
