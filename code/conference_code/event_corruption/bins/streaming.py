"""Apply submitted operators to chunks using full-recording random decisions."""
import numpy as np
from .registry import apply_corruption


def submitted_frames(frames, family, severity, sequence_index, total_frames):
    """Yield exact submitted histograms without materializing a full recording.

    Flood centers and polarity masks depend on the FULL recording length, even
    when the caller requests only a prefix. Other operators draw no frame-sized
    randomness, so resetting their seed for each frame preserves their spatial
    locations, temporal shifts and rate factor.
    """
    seed = [42, sequence_index]
    if family == 'clean':
        yield from frames
        return
    if family == 'event_flood':
        from .event_flood import EVENT_FLOOD_PARAMS, BURST_RADIUS
        rng = np.random.default_rng(seed)
        count, fraction, add = EVENT_FLOOD_PARAMS[severity]
        centers = rng.integers(0, total_frames, size=count)
        # The benchmark Gen1 shape is fixed at 240 x 304.
        ph, pw = max(1, int(240*fraction)), max(1, int(304*fraction))
        rows = rng.integers(0, max(1, 240-ph+1), size=count)
        cols = rng.integers(0, max(1, 304-pw+1), size=count)
    elif family == 'polarity_flip':
        from .polarity_flip import POLARITY_FLIP_PARAMS
        mask = np.random.default_rng(seed).random(total_frames) < POLARITY_FLIP_PARAMS[severity]
    for index, frame in enumerate(frames):
        if index >= total_frames:
            raise ValueError('More frames than the declared recording length')
        if family == 'event_flood':
            out = frame.astype(np.int16)
            for center, row, col in zip(centers, rows, cols):
                if abs(index-int(center)) <= BURST_RADIUS:
                    out[:, row:row+ph, col:col+pw] += add
            yield np.clip(out, 0, 255).astype(np.uint8)
        elif family == 'polarity_flip':
            yield np.concatenate([frame[10:], frame[:10]]) if mask[index] else frame.copy()
        else:
            yield apply_corruption(frame[None], None, family, severity,
                                   np.random.default_rng(seed))[0]
