"""The Ripple Detector plugin's online path, sample for sample, in Python.

This mirrors ``ripple-detector/Source`` (``RippleDetector::process`` / ``processRipples`` and
``Source/DetectionMethods``) closely enough that the same input gives the same onsets on the same
samples; ``tests/test_plugin_parity.py`` compiles the plugin's own C++ detection code and checks it.
What is reproduced, in the plugin's order:

1. **Noise Use: Subtract / Both** - the noise channel is subtracted from the ripple channel (float32).
2. **Filter** - mains notches (Q 30, ``iirnotch``) then a Butterworth band-pass of ``filt_order``
   sections, causal, one pass; the plugin computes in double and hands the method float32.
3. **Feature** - RMS of consecutive windows *inside each block* (so the block size matters), or a
   per-sample feature (Envelope |x|, TKEO, Hilbert I^2+Q^2 from the all-pass pair or an FIR
   transformer) smoothed by a trailing moving average of ``ceil(fs * smooth_ms / 1000)`` samples.
4. **Calibration** - whole blocks from the start until 20 s of samples have been added (Fixed interval)
   or 20 s of *immobile* samples (Calibrate On: Immobility, ripple-detector PR 2): Welford mean and
   sample SD of the feature. Nothing is detected while calibrating.
5. **Detection** - onset once the feature has been above mean + ripple_std x SD for ``time_thresh``
   (RMS: one window-long TTL, refractory from the onset; the others: TTL until the feature falls under
   the offset threshold or ``max_dur``, refractory from the offset). ``Baseline: Adaptive`` tracks the
   statistics outside events.
6. **Vetoes** - the noise channel's own method (onset ``noise_std``, no time threshold, no refractory)
   being in an event at the onset sample; movement blocking (``ACC m/s2``: mean |acc - gravity| over
   ``acc_window`` >= ``acc_thresh``) as it stands after the block's accelerometer samples.

Every onset after calibration becomes one row of ``SimResult.decisions``, with the columns of the
plugin's decision log plus timing fields the log cannot have (``block_end`` - when the GUI could act).

Not simulated: the SD-based ACC / EMG movement modes, Pulse (test), the laser and Stim. Output path,
TTL relays between streams. Inputs are expected on the detection stream's clock (resample an LFP
stream yourself, ``replay.data`` does it for recordings).
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, group_delay, iirnotch, lfilter, sosfilt, sosfilt_zi, tf2sos

from . import _kernels
from .params import CALIBRATION_GUARD_SECONDS, CALIBRATION_SECONDS, PluginParams

f32 = np.float32
USE_COMPILED = True     # the adaptive loops compiled with numba when it is installed (replay._kernels)

# Olli Niemitalo's 90-degree phase-difference network, as in HilbertMethod.h (a^2 of each section)
_ALLPASS = (
    (0.6923878, 0.9360654322959, 0.9882295226860, 0.9987488452737),
    (0.4021921162426, 0.8561710882420, 0.9722909545651, 0.9952884791278),
)


def _ms_to_samples(fs32: np.float32, ms: float) -> int:
    """DetectionMethod::msToSamples: ceil(float sampleRate * ms / 1000) in double."""
    return int(math.ceil(float(fs32) * float(ms) / 1000.0))


def _lround(x: float) -> int:
    return int(math.floor(abs(x) + 0.5)) * (1 if x >= 0 else -1)


# ---------------------------------------------------------------------------------------- filters
def filter_sos(p: PluginParams, fs: float) -> np.ndarray | None:
    """Second-order sections of the in-plugin filter (RippleBandFilter), notches first; None = Off."""
    if p.filter == "Off":
        return None
    secs = []
    for f in p.notch_hz:
        if 0 < f < fs / 2:
            b, a = iirnotch(f, 30.0, fs=fs)
            secs.append(tf2sos(b, a))
    if p.filter == "Band+Notch" and 0 < p.filt_lo < p.filt_hi < fs / 2 and p.filt_order >= 1:
        secs.append(butter(p.filt_order, [p.filt_lo, p.filt_hi], "bandpass", fs=fs, output="sos"))
    return np.vstack(secs) if secs else None


def apply_filter(x: np.ndarray, sos: np.ndarray | None) -> np.ndarray:
    if sos is None:
        return np.asarray(x, f32)
    return sosfilt(sos, np.asarray(x, np.float64)).astype(f32)


def filter_delay_ms(sos: np.ndarray | None, f_hz: float, fs: float) -> float:
    if sos is None:
        return 0.0
    tot = 0.0
    for s in sos:
        _, gd = group_delay((s[:3], s[3:]), w=[f_hz], fs=fs)
        tot += float(gd[0])
    return 1000.0 * tot / fs


# ---------------------------------------------------------------------------------------- features
def _allpass_chain(x: np.ndarray, path: int) -> np.ndarray:
    y = x
    for c in _ALLPASS[path]:
        a2 = c * c
        y = lfilter([a2, 0.0, -1.0], [1.0, 0.0, -a2], y)
    return y


def hilbert_iq(x: np.ndarray, fs32: np.float32, hilbert_ms: float) -> tuple[np.ndarray, np.ndarray]:
    """(I, Q) as HilbertMethod computes them: the all-pass pair (I one sample late) or the FIR."""
    x = np.asarray(x, np.float64)
    if hilbert_ms <= 0:
        i = np.r_[0.0, _allpass_chain(x, 0)[:-1]]
        q = _allpass_chain(x, 1)
        return i, q
    half = max(1, _lround(hilbert_ms / 1000.0 * float(fs32) / 2.0))
    n = 2 * half + 1
    h = np.zeros(n)
    for j in range(n):
        k = j - half
        if k % 2:
            h[j] = 2.0 / (math.pi * k) * (0.54 - 0.46 * math.cos(2.0 * math.pi * j / (n - 1)))
    q = np.convolve(x, h)[: x.size]
    i = np.r_[np.zeros(half), x[: x.size - half]]
    return i, q


def hilbert_delay_ms(p: PluginParams, fs: float, f_hz: float) -> float:
    if p.hilbert_ms > 0:
        return 1000.0 * max(1, _lround(p.hilbert_ms / 1000.0 * fs / 2.0)) / fs
    gd = 0.0
    for c in _ALLPASS[1]:
        a2 = c * c
        gd += float(group_delay(([a2, 0.0, -1.0], [1.0, 0.0, -a2]), w=[f_hz], fs=fs)[1][0])
    return 1000.0 * gd / fs


def raw_feature(x: np.ndarray, method: str, fs32: np.float32, hilbert_ms: float) -> np.ndarray:
    x = np.asarray(x, f32).astype(np.float64)
    if method == "Envelope":
        return np.abs(x)
    if method == "TKEO":
        prev1 = np.r_[0.0, x[:-1]]
        prev2 = np.r_[0.0, 0.0, x[:-2]]
        return prev1 * prev1 - prev2 * x
    if method == "Hilbert":
        i, q = hilbert_iq(x, fs32, hilbert_ms)
        return i * i + q * q
    raise ValueError(method)


def smooth(v: np.ndarray, length: int) -> np.ndarray:
    """SampleFeatureMethod::smooth: trailing mean over ``length`` samples, over fewer at the start."""
    c = np.r_[0.0, np.cumsum(v)]
    k = np.arange(1, v.size + 1)
    lo = np.maximum(k - length, 0)
    return (c[k] - c[lo]) / (k - lo)


def rms_windows(x: np.ndarray, rms_samples: int, block: int) -> tuple[np.ndarray, np.ndarray]:
    """(starts, rms) of RmsWindowMethod's windows: consecutive windows of min(rms_samples, block)
    samples restarting at every block boundary (the last one of a block may be shorter)."""
    x = np.asarray(x, f32).astype(np.float64)
    w = max(1, min(rms_samples, block))
    n = x.size
    b0 = np.arange(0, n, block)
    s = (b0[:, None] + np.arange(0, block, w)[None, :]).ravel()
    b1 = np.minimum(np.repeat(b0, -(-block // w)) + block, n)
    keep = s < b1
    s, b1 = s[keep], b1[keep]
    e = np.minimum(s + w, b1)
    c = np.r_[0.0, np.cumsum(x * x)]
    return s, np.sqrt((c[e] - c[s]) / (e - s))


# ---------------------------------------------------------------------------------------- accelerometer
def acc_score(acc: np.ndarray, acc_fs: float, window_ms: float, scale: float = 1.0, gravity_hz: float = 1.0) -> np.ndarray:
    """AccelerometerVeto: mean |acc - gravity| over the trailing window, per accelerometer sample (m/s^2)."""
    a = np.asarray(acc, f32).astype(np.float64) * scale
    if a.ndim == 1:
        a = a[:, None]
    sos = butter(2, min(gravity_hz, 0.45 * acc_fs), "low", fs=acc_fs, output="sos")
    zi = sosfilt_zi(sos)
    g = np.column_stack([sosfilt(sos, a[:, k], zi=zi * a[0, k])[0] for k in range(a.shape[1])])
    dyn = np.sqrt(np.sum((a - g) ** 2, axis=1))
    return smooth(dyn, max(1, _lround(window_ms / 1000.0 * acc_fs)))


def legacy_movement(acc: np.ndarray, acc_t: np.ndarray, acc_fs: float, p: PluginParams, edges: np.ndarray, fs: float,
                    t0: float, calib_blocks: int) -> tuple[np.ndarray, np.ndarray]:
    """Mov. Detect ACC / EMG (RippleDetector::processMovement and evalMovement): per processing block,
    the movement samples that arrived in it are cut into windows of min(RMS Samples, their number);
    ACC takes the magnitude of all axes (gravity included, no scale), EMG the first channel. During
    calibration the windows' RMS build the baseline; after it, time above mean + Mov. Std Dev SD for
    more than Min Move Time blocks detection and time below it for more than Min Time Steady
    re-enables it. Returns (blocked after each block, the last window's RMS in each block).

    Not covered by the parity test (the harness drives DetectionMethods only); checked against the
    plugin's code by reading, in ``tests/test_plugin_space.py``."""
    a = np.asarray(acc, f32)
    if a.ndim == 1:
        a = a[:, None]
    if p.mov_detect == "ACC":
        m = np.sqrt(np.sum(a.astype(f32) * a.astype(f32), axis=1, dtype=f32)).astype(np.float64)
    else:
        m = a[:, 0].astype(np.float64)
    nb = edges.size - 1
    block_end_t = t0 + (edges[1:] - 1) / fs
    arrived = np.searchsorted(acc_t, block_end_t, "right")       # movement samples arrived by each block's end
    to_this = fs / acc_fs
    min_above = int(math.ceil(fs * int(p.min_time_mov) / 1000))
    min_below = int(math.ceil(fs * int(p.min_time_st) / 1000))
    calib: list[float] = []
    last_rms = np.full(nb, np.nan)
    thr = math.nan
    up = down = 0
    flag_up = flag_down = False
    enabled = True
    state = np.zeros(nb, np.int8)          # 0: no movement samples in the block, 1: enabled after it, 2: blocked
    firsts = np.r_[0, arrived[:-1]]
    for b in np.flatnonzero(arrived > firsts):
        b = int(b)
        prev, k1 = int(firsts[b]), int(arrived[b])
        cnt = k1 - prev
        w = max(1, min(p.rms_samples, cnt))
        for s0 in range(prev, k1, w):
            s1 = min(s0 + w, k1)
            seg = m[s0:s1]
            rms = math.sqrt(float(np.sum(seg * seg)) / (s1 - s0))
            last_rms[b] = rms
            if b < calib_blocks:
                calib.append(rms)
                continue
            if thr != thr:
                base = Baseline.of(np.array(calib))
                thr = base.mean + float(f32(p.mov_std)) * base.sd
            samples = max(1, _lround((s1 - s0) * to_this))
            if rms > thr:
                up += samples
                flag_down = False
            else:
                down += samples
                flag_up = False
                up = 0
            if up > min_above:
                flag_up = True
                down = 0
            if down > min_below:
                flag_down = True
            if enabled and flag_up:
                enabled = False
            if not enabled and flag_down:
                enabled = True
        state[b] = 1 if enabled else 2
    # the state holds through blocks in which no movement sample arrived
    idx = np.where(state > 0, np.arange(nb), -1)
    np.maximum.accumulate(idx, out=idx)
    blocked = np.where(idx >= 0, state[np.maximum(idx, 0)] == 2, False)
    return blocked, last_rms


# ---------------------------------------------------------------------------------------- baseline
@dataclass
class Baseline:
    """BaselineStats: Welford mean / sample variance during calibration, EMA when adaptive."""
    mean: float = 0.0
    var: float = 0.0
    count: int = 0

    @classmethod
    def of(cls, values: np.ndarray) -> "Baseline":
        v = np.asarray(values, np.float64)
        n = v.size
        return cls(float(v.mean()) if n else 0.0, float(v.var(ddof=1)) if n > 1 else 0.0, n)

    @property
    def sd(self) -> float:
        return math.sqrt(self.var)

    def adapt(self, value: float, alpha: float) -> None:
        # double, as BaselineStats: a float32 feature value would otherwise turn the state into
        # float32 (NumPy 2 keeps np.float32 - float in float32)
        d = float(value) - self.mean
        self.mean += alpha * d
        self.var = max(0.0, self.var + alpha * (d * d - self.var))


# ---------------------------------------------------------------------------------------- state machines
def _sample_events(feat: np.ndarray, start: int, base: Baseline, onset_sd: float, offset_sd: float,
                   min_dur: int, max_dur: int, refr: int, alpha: float, adapt_ok: np.ndarray | None,
                   history: dict | None = None) -> list[tuple[int, int, int]]:
    """SampleFeatureMethod::process from sample ``start`` on. Returns (onset, offset, run_start) per event;
    offset = feat.size when the event never ends. ``base`` is updated in place when adaptive, and
    ``history`` (if given) receives the baseline mean and SD in force at each sample."""
    n = feat.size
    out: list[tuple[int, int, int]] = []
    off_sd = min(offset_sd, onset_sd)
    if alpha <= 0.0:
        on_thr = base.mean + onset_sd * base.sd
        off_thr = base.mean + off_sd * base.sd
        above = feat > on_thr
        up = np.flatnonzero(above)
        not_above = np.flatnonzero(~above)
        below_off = np.flatnonzero(feat < off_thr)
        i, refr_until = start, -1
        while True:
            j = np.searchsorted(up, i)
            if j >= up.size:
                break
            p = int(up[j])
            jq = np.searchsorted(not_above, p)
            q = int(not_above[jq]) if jq < not_above.size else n
            k = max(p + min_dur - 1, refr_until)
            if k >= q:
                i = q
                continue
            jo = np.searchsorted(below_off, k + 1)
            e = int(below_off[jo]) if jo < below_off.size else n
            if max_dur > 0:
                e = min(e, max(k + 1, p + max_dur))
            out.append((k, e, p))
            if e >= n:
                break
            refr_until = e + refr
            i = e + 1
        return out
    # adaptive: sequential
    if USE_COMPILED and _kernels.AVAILABLE:
        ok = adapt_ok if adapt_ok is not None else np.zeros(1, bool)
        ev, hm, hs, base.mean, base.var = _kernels.sample_events_adaptive(
            feat, int(start), float(base.mean), float(base.var), float(onset_sd), float(off_sd), int(min_dur),
            int(max_dur), int(refr), float(alpha), ok, adapt_ok is not None)
        base.mean, base.var = float(base.mean), float(base.var)
        if history is not None:
            history["mean"], history["sd"] = hm, hs
        return [(int(a), int(b), int(c)) for a, b, c in ev]
    cnt, active, refr_until, p0, k0 = 0, False, -1, 0, 0
    hm = np.full(n, base.mean)
    hs = np.full(n, base.sd)
    for i in range(start, n):
        f = feat[i]
        sd = base.sd
        hm[i], hs[i] = base.mean, sd
        if not active:
            if f > base.mean + onset_sd * sd:
                cnt += 1
            else:
                cnt = 0
                if adapt_ok is None or adapt_ok[i]:
                    base.adapt(f, alpha)
            if cnt >= min_dur and i >= refr_until:
                active, p0, k0, cnt = True, i - cnt + 1, i, 0
        else:
            too_long = max_dur > 0 and (i - p0) >= max_dur
            if f < base.mean + off_sd * sd or too_long:
                out.append((k0, i, p0))
                active = False
                refr_until = i + refr
    if active:
        out.append((k0, n, p0))
    if history is not None:
        history["mean"], history["sd"] = hm, hs
    return out


def _rms_events(starts: np.ndarray, rms: np.ndarray, w_end: np.ndarray, first_window: int, base: Baseline,
                onset_sd: float, min_dur: int, refr: int, alpha_per_window: np.ndarray, adapt_ok: np.ndarray | None,
                ) -> tuple[list[int], np.ndarray]:
    """RmsWindowMethod::process from window ``first_window`` on: onset window indices, and the
    per-window threshold (for the noise channel's 'in an event' test)."""
    if USE_COMPILED and _kernels.AVAILABLE:
        ok = adapt_ok if adapt_ok is not None else np.zeros(1, bool)
        on, thr, hm, hs, m_, v_ = _kernels.rms_events(
            np.asarray(starts, np.int64), np.asarray(rms, np.float64), np.asarray(w_end, np.int64), int(first_window),
            float(base.mean), float(base.var), float(onset_sd), int(min_dur), int(refr),
            np.asarray(alpha_per_window, np.float64), ok, adapt_ok is not None)
        base.mean, base.var = float(m_), float(v_)
        return [int(w) for w in on], thr, hm, hs
    onsets: list[int] = []
    thr = np.full(rms.size, np.nan)
    hm = np.full(rms.size, base.mean)
    hs = np.full(rms.size, base.sd)
    above_n, reached, refr_until = 0, False, -1
    for w in range(first_window, rms.size):
        t = base.mean + onset_sd * base.sd
        thr[w] = t
        hm[w], hs[w] = base.mean, base.sd
        if rms[w] > t:
            above_n += int(w_end[w] - starts[w])
        else:
            above_n, reached = 0, False
            if alpha_per_window[w] > 0 and (adapt_ok is None or adapt_ok[w]):
                base.adapt(float(rms[w]), float(alpha_per_window[w]))
        if above_n > min_dur:
            reached = True
        if reached and starts[w] >= refr_until:
            onsets.append(w)
            refr_until = int(starts[w]) + refr
    return onsets, thr, hm, hs


# ---------------------------------------------------------------------------------------- the simulation
@dataclass
class SimResult:
    params: PluginParams
    fs: float
    t0: float
    n_samples: int
    calib_end: int                    # first sample detected on (scoring must start here)
    calib_elapsed_s: float
    baseline_mean: float
    baseline_sd: float
    noise_baseline: tuple[float, float] | None
    decisions: list[dict[str, Any]]   # one per onset after calibration, like the plugin's decision log
    feature: np.ndarray               # the method's feature, float32, per sample
    delays_ms: dict[str, float] = field(default_factory=dict)

    @property
    def fired(self) -> list[dict[str, Any]]:
        return [d for d in self.decisions if d["decision"] == "fired"]

    def trigger_times(self) -> np.ndarray:
        return np.array([d["time_s"] for d in self.fired])

    @property
    def scored_span_s(self) -> tuple[float, float]:
        return self.t0 + self.calib_end / self.fs, self.t0 + self.n_samples / self.fs

    def write_decisions(self, path: str | Path) -> Path:
        """The decisions as the plugin's decision-log CSV (comment header, same columns), plus the
        simulation-only timing columns after them."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cols = ["sample_number", "time_s", "decision", "veto", "ripple_z", "noise_z", "acc_mean_ms2", "stim_sent",
                "end_sample", "decided_sample", "block_end_sample"]
        with open(path, "w", newline="") as fh:
            fh.write(f"# replay simulation of the Ripple Detector, {self.params.detect_method}, fs {self.fs:g} Hz\n")
            fh.write("# params " + "; ".join(f"{k}={v}" for k, v in self.params.to_dict().items()) + "\n")
            w = csv.DictWriter(fh, cols, extrasaction="ignore")
            w.writeheader()
            for d in self.decisions:
                w.writerow({k: ("" if v is None or (isinstance(v, float) and math.isnan(v)) else v) for k, v in d.items()})
        return path


def _blocks(n: int, block: int) -> np.ndarray:
    """Block edges: [0, block, 2 block, ..., n]."""
    return np.r_[np.arange(0, n, block), n]


def simulate(signal: np.ndarray, fs: float, params: PluginParams, noise: np.ndarray | None = None,
             acc: np.ndarray | None = None, acc_fs: float | None = None, acc_t: np.ndarray | None = None,
             t0: float = 0.0, baseline: tuple[float, float] | None = None,
             noise_baseline: tuple[float, float] | None = None, cache: dict | None = None) -> SimResult:
    """Run the plugin on ``signal`` (the Ripple Input channel at the detection rate ``fs``, µV).

    ``baseline`` (mean, SD of the feature): the plugin had already calibrated before ``signal`` starts
    (it calibrates at acquisition start, and Record is often pressed later). No calibration is run,
    detection starts at sample 0 and the baseline starts from these values (``noise_baseline`` for the
    noise channel, required when the noise veto is on). For fidelity checks against a decision log
    (``replay.openephys.fit_baseline_from_log``), never for choosing parameters: the values are
    fitted to the plugin's own outputs over the recording.

    ``noise``: the Noise Input channel, same samples. ``acc``: (m, k) accelerometer axes in the
    plugin's input units (``acc_scale`` converts), sampled at ``acc_fs`` with times ``acc_t`` on the
    same clock as ``t0 + i / fs`` (default: starting together). Acquisition (and calibration) starts
    at sample 0.

    ``cache``: a dict kept between calls on the same ``signal`` / ``noise`` (a parameter search): the
    filtered channels and the method's feature are reused when the parameters they depend on are
    unchanged. The results are identical with or without it."""
    p = params
    x = np.asarray(signal, f32)
    n = x.size
    fs32 = f32(fs)
    if noise is not None:
        noise = np.asarray(noise, f32)
        if noise.shape != x.shape:
            raise ValueError("noise must have the same samples as signal")
    if p.noise_channel is not None and noise is None:
        raise ValueError("params name a noise channel but no noise samples were given")
    use_noise = noise if p.noise_channel is not None else None
    if baseline is not None and use_noise is not None and p.noise_vetoes and noise_baseline is None:
        raise ValueError("a forced baseline with the noise veto on needs noise_baseline too")

    # 1-2. subtract, filter
    sos = filter_sos(p, fs)
    fkey = ("filter", p.filter, p.filt_lo, p.filt_hi, p.filt_order, p.notch_hz,
            use_noise is not None and p.noise_subtracts, use_noise is not None and p.noise_vetoes)
    if cache is not None and fkey in cache:
        sig, nsig = cache[fkey]
    else:
        sig = (x - use_noise).astype(f32) if (use_noise is not None and p.noise_subtracts) else x
        sig = apply_filter(sig, sos)
        nsig = apply_filter(use_noise, sos) if (use_noise is not None and p.noise_vetoes) else None
        if cache is not None:
            for k in [k for k in cache if k[0] == "filter"]:
                for k2 in [k2 for k2 in cache if k2[0] == "feature" and k2[1] == k]:
                    del cache[k2]
                del cache[k]
            cache[fkey] = (sig, nsig)

    def cached(key, make):
        if cache is None:
            return make()
        k = ("feature", fkey, key)
        if k not in cache:
            # one feature (and its noise twin) at a time: each is a whole recording
            for old in [o for o in cache if o[0] == "feature" and o[2][1:] != key[1:]]:
                del cache[old]
            cache[k] = make()
        return cache[k]

    edges = _blocks(n, p.block_size)
    nb = edges.size - 1

    # 6a. movement, per block: blocked during block b = state after b's accelerometer samples
    blocked = np.zeros(nb, bool)
    moved_in_block = np.zeros(nb, bool)
    acc_at_block = np.full(nb, np.nan)
    if p.acc_veto and acc is not None:
        if acc_fs is None:
            raise ValueError("acc_fs is required with acc")
        score = acc_score(acc, acc_fs, p.acc_window, p.acc_scale)
        moving = score >= p.acc_thresh
        at = np.asarray(acc_t, float) if acc_t is not None else t0 + np.arange(score.size) / acc_fs
        block_end_t = t0 + (edges[1:] - 1) / fs
        last = np.searchsorted(at, block_end_t, "right") - 1          # last accelerometer sample arrived
        ok = last >= 0
        acc_at_block[ok] = score[last[ok]]
        blocked[ok] = moving[last[ok]]
        cm = np.r_[0, np.cumsum(moving)]
        upto = cm[last + 1]                                            # moving samples arrived by each block's end
        any_moving = np.diff(np.r_[0, upto]) > 0
        moved_in_block = np.r_[False, blocked[:-1]] | any_moving
    gated = p.calib_on == "Immobility" and p.acc_veto and acc is not None

    # 4. calibration: which blocks, and which samples they add
    calib_points = int(np.float32(fs32 * f32(CALIBRATION_SECONDS)))
    guard = 0
    include_block = np.ones(nb, bool)
    points, calib_blocks = 0, nb
    for b in range(nb):
        if gated:
            if moved_in_block[b]:
                guard = int(CALIBRATION_GUARD_SECONDS * float(fs32))
            include_block[b] = (not moved_in_block[b]) and guard <= 0
            if not moved_in_block[b]:
                guard -= int(edges[b + 1] - edges[b])
        if include_block[b]:
            points += int(edges[b + 1] - edges[b])
        if points >= calib_points:
            calib_blocks = b + 1
            break
    if baseline is not None:
        calib_blocks = 0                 # calibrated before this recording began
    calib_end = int(edges[calib_blocks])
    if p.legacy_movement and acc is not None:
        if acc_fs is None:
            raise ValueError("acc_fs is required with acc")
        at = np.asarray(acc_t, float) if acc_t is not None else t0 + np.arange(len(acc)) / acc_fs
        blocked, acc_at_block = legacy_movement(acc, at, acc_fs, p, edges, fs, t0, calib_blocks)
    sample_block = np.repeat(np.arange(nb), np.diff(edges))
    adapt_ok_samples = include_block[sample_block] if gated else None   # immobile blocks also gate adaptation
    if gated:
        # after calibration, adaptation follows the same per-block rule
        guard_after = np.zeros(nb, bool)
        g = guard
        for b in range(calib_blocks, nb):
            if moved_in_block[b]:
                g = int(CALIBRATION_GUARD_SECONDS * float(fs32))
            guard_after[b] = (not moved_in_block[b]) and g <= 0
            if not moved_in_block[b]:
                g -= int(edges[b + 1] - edges[b])
        include_after = include_block.copy()
        include_after[calib_blocks:] = guard_after[calib_blocks:]
        adapt_ok_samples = include_after[sample_block]

    onset_sd = float(f32(p.ripple_std))
    offset_sd = float(f32(p.ripple_std_off))
    noise_sd = float(f32(p.noise_std))
    refr = _ms_to_samples(fs32, int(p.refr_time))
    adaptive = p.baseline == "Adaptive" and p.adapt_tau > 0

    decisions: list[dict[str, Any]] = []
    noise_base = None

    if p.detect_method == "RMS":
        rs = max(1, p.rms_samples)
        starts, rms = cached(("rms", rs, p.block_size), lambda: rms_windows(sig, rs, p.block_size))
        blk_end = edges[np.searchsorted(edges, starts, "right")]
        w_end = np.minimum(starts + max(1, min(rs, p.block_size)), blk_end)
        in_calib = starts < calib_end
        w_block = np.searchsorted(edges, starts, "right") - 1
        inc = include_block[w_block] & in_calib
        base = Baseline.of(rms[inc]) if baseline is None else _forced(baseline)
        feature = np.repeat(rms, w_end - starts).astype(f32)
        first_w = int(np.searchsorted(starts, calib_end))
        alpha = (np.minimum(rs, edges[w_block + 1] - edges[w_block]).astype(float) / (p.adapt_tau * float(fs32))
                 if adaptive else np.zeros(rms.size))
        adapt_w = adapt_ok_samples[starts] if adapt_ok_samples is not None else None
        min_dur = _ms_to_samples(fs32, int(p.time_thresh))
        onsets, _, bm, bs = _rms_events(starts, rms, w_end, first_w, base, onset_sd, min_dur, refr, alpha, adapt_w)
        noisy_w = None
        if nsig is not None:
            ns, nr = cached(("nrms", rs, p.block_size), lambda: rms_windows(nsig, rs, p.block_size))
            nbase = Baseline.of(nr[inc]) if baseline is None else _forced(noise_baseline)
            nsd = noise_sd if noise_sd > 0 else onset_sd
            _, nthr, nbm, nbs = _rms_events(ns, nr, w_end, first_w, nbase, nsd, 0, 0, alpha, adapt_w)
            noisy_w = nr > nthr
            noise_base = (nbase.mean, nbase.sd)
            nfeat = np.repeat(nr, w_end - starts).astype(f32)
        for w in onsets:
            s = int(starts[w])
            b = int(w_block[w])
            nw = int(np.searchsorted(starts, edges[b + 1]))      # first window after the block
            bk = (bm[nw], bs[nw]) if nw < rms.size else (base.mean, base.sd)
            nbk = None
            if nsig is not None:
                nbk = (nbm[nw], nbs[nw]) if nw < rms.size else noise_base
            rec = _decision(s, b, edges, feature, bk, nfeat if nsig is not None else None, nbk,
                            noisy=bool(noisy_w[w]) if noisy_w is not None else False, blocked=bool(blocked[b]),
                            acc=acc_at_block[b] if (p.acc_veto or p.legacy_movement) else math.nan, fs=fs, t0=t0)
            rec["end_sample"] = int(w_end[w])
            rec["decided_sample"] = int(min(s + max(1, min(rs, p.block_size)), edges[b + 1]))
            decisions.append(rec)
        delays = {"filter": filter_delay_ms(sos, _centre(p), fs), "rms_window": 1000.0 * min(rs, p.block_size) / fs}
    else:
        L = max(1, _ms_to_samples(fs32, float(f32(p.smooth_ms))))
        feat = cached(("feat", p.detect_method, L, p.hilbert_ms),
                      lambda: smooth(raw_feature(sig, p.detect_method, fs32, p.hilbert_ms), L))
        inc_s = include_block[sample_block][:calib_end]
        base = Baseline.of(feat[:calib_end][inc_s]) if baseline is None else _forced(baseline)
        alpha = 1.0 / (p.adapt_tau * float(fs32)) if adaptive else 0.0
        min_dur = max(1, _ms_to_samples(fs32, int(p.time_thresh)))
        max_dur = _ms_to_samples(fs32, int(p.max_dur)) if p.max_dur > 0 else 0
        hist: dict = {}
        events = _sample_events(feat, calib_end, base, onset_sd, offset_sd, min_dur, max_dur, refr, alpha, adapt_ok_samples, hist)
        noisy = None
        nfeat = None
        if nsig is not None:
            nfeat = cached(("nfeat", p.detect_method, L, p.hilbert_ms),
                           lambda: smooth(raw_feature(nsig, p.detect_method, fs32, p.hilbert_ms), L))
            nbase = Baseline.of(nfeat[:calib_end][inc_s]) if baseline is None else _forced(noise_baseline)
            noise_base = (nbase.mean, nbase.sd)
            n_on = noise_sd if noise_sd > 0 else onset_sd
            n_off = min(offset_sd, noise_sd) if noise_sd > 0 else offset_sd
            nhist: dict = {}
            nev = _sample_events(nfeat, calib_end, nbase, n_on, n_off, 1, max_dur, 0, alpha, adapt_ok_samples, nhist)
            noisy = np.zeros(n + 1, np.int32)
            for k, e, _ in nev:
                noisy[k] += 1
                noisy[min(e, n)] -= 1
            noisy = np.cumsum(noisy)[:n] > 0
        feature = feat.astype(f32)
        for k, e, _p in events:
            b = int(sample_block[k])
            # the plugin logs z against the baseline as it stands after the whole block
            be = int(edges[b + 1])
            bk = (hist["mean"][be], hist["sd"][be]) if hist and be < n else (base.mean, base.sd)
            nbk = None
            if nfeat is not None:
                nbk = (nhist["mean"][be], nhist["sd"][be]) if nhist and be < n else noise_base
            rec = _decision(k, b, edges, feature, bk, nfeat.astype(f32) if nfeat is not None else None, nbk,
                            noisy=bool(noisy[k]) if noisy is not None else False, blocked=bool(blocked[b]),
                            acc=acc_at_block[b] if (p.acc_veto or p.legacy_movement) else math.nan, fs=fs, t0=t0)
            rec["end_sample"] = int(e)
            rec["decided_sample"] = int(k)
            decisions.append(rec)
        delays = {"filter": filter_delay_ms(sos, _centre(p), fs), "smoothing": 1000.0 * (L - 1) / 2 / fs}
        if p.detect_method == "Hilbert":
            delays["hilbert"] = hilbert_delay_ms(p, fs, _centre(p))
    # Stim. Lockout runs on the wall clock; a block is handled when it arrives, so its end stands in for "now"
    lock = p.stim_lockout / 1000.0 * fs
    last_sent = None
    for d in decisions:
        if d["decision"] != "fired":
            continue
        now = d["block_end_sample"]
        if lock > 0 and last_sent is not None and now - last_sent < lock:
            d["stim_sent"] = 0
        else:
            last_sent = now
    delays["time_thresh"] = 1000.0 * min_dur / fs if p.detect_method != "RMS" else float(p.time_thresh)
    delays["block_mean"] = 1000.0 * (p.block_size - 1) / 2 / fs

    return SimResult(params=p, fs=float(fs), t0=float(t0), n_samples=n, calib_end=calib_end,
                     calib_elapsed_s=calib_end / fs, baseline_mean=base.mean, baseline_sd=base.sd,
                     noise_baseline=noise_base, decisions=decisions, feature=feature, delays_ms=delays)


def _forced(mean_sd: tuple[float, float]) -> Baseline:
    m, sd = (float(v) for v in mean_sd)
    return Baseline(m, sd * sd, 1)


def _centre(p: PluginParams) -> float:
    return math.sqrt(p.filt_lo * p.filt_hi)


def _decision(k: int, b: int, edges: np.ndarray, feature: np.ndarray, base: tuple[float, float], nfeat: np.ndarray | None,
              nbase: tuple[float, float] | None, noisy: bool, blocked: bool, acc: float, fs: float, t0: float) -> dict[str, Any]:
    veto = "+".join(v for v, on in (("noise", noisy), ("movement", blocked)) if on)
    rz = (float(feature[k]) - base[0]) / base[1] if base[1] > 0 else math.nan
    nz = math.nan
    if nfeat is not None and nbase is not None and nbase[1] > 0:
        nz = (float(nfeat[k]) - nbase[0]) / nbase[1]
    return {"sample_number": int(k), "time_s": t0 + k / fs, "decision": "vetoed" if veto else "fired",
            "veto": veto, "ripple_z": rz, "noise_z": nz, "acc_mean_ms2": float(acc), "stim_sent": int(not veto),
            "block_end_sample": int(edges[b + 1])}
