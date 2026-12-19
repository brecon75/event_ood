"""Gen1 histogram preparation and corruption."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
import tables
import torch
from .registry import apply_corruption, CORRUPTIONS
from .loader import load_histogram, H5_SUBPATH
from ..gen1.representations import StackedHistogram


def preprocess_events(events, timestamps, count_cutoff=10, fastmode=True):
    """Construct the original 50-ms, ten-bin Gen1 representation."""
    time = np.asarray(events['t']).copy()
    if len(time):
        if time[0] < 0:
            raise ValueError('Event timestamps must be nonnegative')
        np.maximum.accumulate(time, out=time)
    ts = np.asarray(timestamps)
    ends = ts[:, 1] if ts.ndim == 2 else ts
    starts = ends - 50000
    left = np.searchsorted(time, starts, side='left')
    right = np.searchsorted(time, ends, side='right')
    representation = StackedHistogram(10, 240, 304, count_cutoff, fastmode)
    for a, b in zip(left, right):
        window = {k: torch.from_numpy(np.asarray(events[k][a:b], np.int64).copy()) for k in ['x', 'y', 'p']}
        window['p'].clamp_(min=0)
        window['time'] = torch.from_numpy(time[a:b].astype(np.int64))
        yield representation.construct(window['x'], window['y'], window['p'], window['time']).numpy()


def corrupt_histogram(histogram, family, severity, sequence_index, base_seed=42):
    """Use the benchmark's per-recording random seed."""
    return apply_corruption(histogram, None, family, severity,
                            np.random.default_rng([base_seed, sequence_index]))


def write_histograms(path, frames, count=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tables.open_file(str(path), 'w') as file:
        data = file.create_earray('/', 'data', tables.UInt8Atom(), (0, 20, 240, 304),
                                 expectedrows=count or 1000,
                                 filters=tables.Filters(complevel=1, complib='blosc', shuffle=True))
        for frame in frames:
            data.append(np.asarray(frame, np.uint8)[None])


def process_sequence(sequence, destination, family, severity, sequence_index, base_seed=42):
    """Copy metadata and save one corrupted recording in Gen1 layout."""
    sequence, destination = Path(sequence), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    histogram, timestamps = load_histogram(sequence)
    corrupted = corrupt_histogram(histogram, family, severity, sequence_index, base_seed)
    destination.mkdir(parents=True)
    source_repr = sequence / H5_SUBPATH
    target_repr = destination / H5_SUBPATH
    target_repr.mkdir(parents=True)
    for metadata in source_repr.glob('*.npy'):
        shutil.copy2(metadata, target_repr / metadata.name)
    if (sequence / 'labels_v2').exists():
        shutil.copytree(sequence / 'labels_v2', destination / 'labels_v2')
    write_histograms(target_repr / 'event_representations.h5', corrupted, len(corrupted))
    protocol = dict(family=family, severity=f'S{severity}', sequence_index=sequence_index,
                    seed=[base_seed, sequence_index], frames=len(histogram))
    (destination / 'corruption.json').write_text(json.dumps(protocol, indent=2))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    dataset = commands.add_parser('corrupt')
    dataset.add_argument('gen1_root', type=Path)
    dataset.add_argument('output_root', type=Path)
    dataset.add_argument('--family', choices=list(CORRUPTIONS), required=True)
    dataset.add_argument('--severity', type=int, choices=range(1, 6), required=True)
    dataset.add_argument('--split', default='test')
    dataset.add_argument('--seed', type=int, default=42)
    dataset.add_argument('--limit', type=int)
    raw = commands.add_parser('preprocess')
    raw.add_argument('events', type=Path, help='Event NPZ or HDF5 with events/x,y,p,t')
    raw.add_argument('timestamps', type=Path, help='Original representation timestamps NPY')
    raw.add_argument('output_sequence', type=Path)
    raw.add_argument('--count-cutoff', type=int, default=10)
    args = parser.parse_args()
    if args.command == 'preprocess':
        if args.output_sequence.exists():
            raise FileExistsError(args.output_sequence)
        ts = np.load(args.timestamps)
        if args.events.suffix.lower() == '.npz':
            with np.load(args.events) as archive:
                events = {key: archive[key] for key in ['x', 'y', 'p', 't']}
        else:
            with tables.open_file(str(args.events), 'r') as file:
                events = {key: file.get_node('/events/' + key).read() for key in ['x', 'y', 'p', 't']}
        write_histograms(args.output_sequence / H5_SUBPATH / 'event_representations.h5',
                         preprocess_events(events, ts, args.count_cutoff), len(ts))
        shutil.copy2(args.timestamps, args.output_sequence / H5_SUBPATH / 'timestamps_us.npy')
    else:
        labels = sorted((args.gen1_root / args.split).glob('*/labels_v2/labels.npz'))
        if not labels:
            raise FileNotFoundError('No Gen1 sequence labels found')
        for index, label in enumerate(labels[:args.limit]):
            sequence = label.parent.parent
            process_sequence(sequence, args.output_root / args.split / sequence.name,
                             args.family, args.severity, index, args.seed)
            print(sequence.name, flush=True)


if __name__ == '__main__':
    main()
