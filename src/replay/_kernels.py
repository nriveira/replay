"""Compiled forms of the simulator's two sequential loops (the adaptive baseline's state machines).

``plugin_sim._sample_events`` and ``plugin_sim._rms_events`` walk a recording sample by sample
(window by window) when the baseline adapts, because each step's threshold depends on every step
before it. In Python that is about a minute per configuration on a 30-minute recording at 30 kHz,
which makes a parameter search impractical. With numba installed (``uv sync --extra fast``) the same
loops run compiled; without it the Python loops run. Both do the same float64 arithmetic in the same
order (``BaselineStats`` is double in the plugin), and ``tests/test_kernels.py`` holds them equal,
so the parity test against the plugin covers both.
"""
from __future__ import annotations

import math

import numpy as np

try:
    from numba import njit
    AVAILABLE = True
except ImportError:          # pragma: no cover - exercised where numba is missing
    AVAILABLE = False

    def njit(*a, **k):
        def wrap(f):
            return f
        return wrap(a[0]) if a and callable(a[0]) else wrap


@njit(cache=True)
def sample_events_adaptive(feat, start, mean, var, onset_sd, off_sd, min_dur, max_dur, refr, alpha, adapt_ok, use_ok):
    """SampleFeatureMethod::process with an adaptive baseline. Returns (events (k, 3): onset, offset,
    run start; history mean; history SD; final mean; final variance)."""
    n = feat.size
    ev = np.empty((max(16, n // 64), 3), np.int64)
    ne = 0
    hm = np.full(n, mean)
    hs = np.full(n, math.sqrt(var))
    cnt = 0
    active = False
    refr_until = -1
    p0 = 0
    k0 = 0
    for i in range(start, n):
        f = np.float64(feat[i])
        sd = math.sqrt(var)
        hm[i] = mean
        hs[i] = sd
        if not active:
            if f > mean + onset_sd * sd:
                cnt += 1
            else:
                cnt = 0
                if (not use_ok) or adapt_ok[i]:
                    d = f - mean
                    mean += alpha * d
                    var = max(0.0, var + alpha * (d * d - var))
            if cnt >= min_dur and i >= refr_until:
                active = True
                p0 = i - cnt + 1
                k0 = i
                cnt = 0
        else:
            too_long = max_dur > 0 and (i - p0) >= max_dur
            if f < mean + off_sd * sd or too_long:
                if ne == ev.shape[0]:
                    ev2 = np.empty((ev.shape[0] * 2, 3), np.int64)
                    ev2[:ne] = ev[:ne]
                    ev = ev2
                ev[ne, 0] = k0
                ev[ne, 1] = i
                ev[ne, 2] = p0
                ne += 1
                active = False
                refr_until = i + refr
    if active:
        if ne == ev.shape[0]:
            ev2 = np.empty((ev.shape[0] + 1, 3), np.int64)
            ev2[:ne] = ev[:ne]
            ev = ev2
        ev[ne, 0] = k0
        ev[ne, 1] = n
        ev[ne, 2] = p0
        ne += 1
    return ev[:ne], hm, hs, mean, var


@njit(cache=True)
def rms_events(starts, rms, w_end, first_window, mean, var, onset_sd, min_dur, refr, alpha_per_window, adapt_ok, use_ok):
    """RmsWindowMethod::process. Returns (onset window indices, per-window threshold, history mean,
    history SD, final mean, final variance)."""
    m = rms.size
    on = np.empty(max(16, m // 16), np.int64)
    no = 0
    thr = np.full(m, np.nan)
    hm = np.full(m, mean)
    hs = np.full(m, math.sqrt(var))
    above_n = 0
    reached = False
    refr_until = -1
    for w in range(first_window, m):
        sd = math.sqrt(var)
        t = mean + onset_sd * sd
        thr[w] = t
        hm[w] = mean
        hs[w] = sd
        if rms[w] > t:
            above_n += w_end[w] - starts[w]
        else:
            above_n = 0
            reached = False
            if alpha_per_window[w] > 0 and ((not use_ok) or adapt_ok[w]):
                a = alpha_per_window[w]
                d = rms[w] - mean
                mean += a * d
                var = max(0.0, var + a * (d * d - var))
        if above_n > min_dur:
            reached = True
        if reached and starts[w] >= refr_until:
            if no == on.size:
                on2 = np.empty(on.size * 2, np.int64)
                on2[:no] = on[:no]
                on = on2
            on[no] = w
            no += 1
            refr_until = starts[w] + refr
    return on[:no], thr, hm, hs, mean, var
