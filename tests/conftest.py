from __future__ import annotations

import numpy as np
import pytest

from replay.data import Inputs
from replay.groundtruth import LabelSet


def synthetic(fs: float = 2500.0, seconds: float = 120.0, seed: int = 0, ripple_every: float = 1.5):
    """Noise, ripples at known times, a common-mode artefact every 4th ripple slot (on the noise channel
    too), a movement bout on a 100 Hz accelerometer, and the labels a careful rater would give."""
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    t = np.arange(n) / fs
    sig = rng.normal(0, 15, n)
    noise = rng.normal(0, 15, n)
    deep = rng.normal(0, 15, n)
    starts, ends, labels = [], [], []
    for k, o in enumerate(np.arange(21.0, seconds - 1, ripple_every)):
        dur = 0.04 + 0.03 * rng.random()
        m = (t >= o) & (t < o + dur)
        w = np.hanning(m.sum())
        if k % 4 == 3:          # artefact: on both channels, broadband
            burst = rng.normal(0, 90, m.sum()) * w
            sig[m] += burst
            noise[m] += burst
            labels.append("no")
        else:
            sig[m] += rng.uniform(50, 110) * np.sin(2 * np.pi * rng.uniform(140, 210) * (t[m] - o)) * w
            sw = (t >= o - 0.01) & (t < o + dur + 0.02)
            deep[sw] -= 120 * np.hanning(sw.sum())          # sharp wave under the ripple
            labels.append("yes")
        starts.append(o)
        ends.append(o + dur)
    acc_fs = 100.0
    acc_t = np.arange(int(seconds * acc_fs)) / acc_fs
    acc = np.tile([0.2, -0.3, 9.81], (acc_t.size, 1)) + rng.normal(0, 0.02, (acc_t.size, 3))
    mv = (acc_t > 60) & (acc_t < 75)
    acc[mv] += rng.normal(0, 3.0, (mv.sum(), 3))
    inputs = Inputs(sig.astype(np.float32), fs, 0.0, noise.astype(np.float32), acc.astype(np.float32), acc_fs, acc_t,
                    {"DEEP": deep.astype(np.float32)}, "synthetic")
    s, e = np.array(starts), np.array(ends)
    lab = LabelSet(t=s, start=s, end=e, label=np.array(labels), peak=(s + e) / 2, span=(0.0, seconds), exhaustive=True,
                   source="synthetic")
    return inputs, lab


@pytest.fixture(scope="session")
def synth():
    return synthetic()
