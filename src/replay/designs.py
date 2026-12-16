"""The detector design space beyond the plugin as built: filter family, feature, window, decision rate,
each with what it costs, so a result says not only how well a design detects but where it can run.

A ``Design`` is a causal pipeline on the Ripple Input channel:

    filter      none | IIR (Butterworth / Chebyshev II / elliptic, order n) | FIR (n taps, linear or
                minimum phase), on a band
    feature     rms:<ms>          sliding RMS over the window
                envelope          |x| smoothed
                tkeo              Teager-Kaiser energy x[n]^2 - x[n-1] x[n+1] (one sample late, so causal)
                hilbert:<taps>    |analytic signal| from a type-III FIR Hilbert transformer
                wavelet:<cycles>  causal complex Morlet bank over the band (power summed over 5 frequencies)
                bandratio:<ms>    ripple-band power / broadband power, both over the window (scale free)
    smooth_ms   moving average of the feature
    threshold   z against the calibration stretch (first ``calib_s``), onset / offset SD, minimum
                duration, refractory
    hop         samples between decisions: 1 = a sliding window evaluated every sample (FPGA style);
                a GUI block (e.g. 1024) = the PC's block processing, triggers wait for the block's end

Everything is single-pass and causal (``tests/test_designs.py`` feeds impulses and checks that
the future never changes past decisions). FIR and wavelet kernels delay the output by their group
delay, and the latency model counts it.

**Cost model.** ``cost(design, fs)`` gives multiply-accumulates per input sample, the latency parts
(filter group delay at the band centre, feature delay, smoothing, minimum duration, mean decision
wait), and ``platform``: ``pc`` when the decision hop is at least ``Budget.pc_min_hop`` samples (the
GUI hands the plugin blocks, it cannot decide per sample) and the MAC rate fits ``Budget.pc_macs_per_s``;
``fpga`` when it fits ``Budget.fpga_dsp x Budget.fpga_clock_hz`` (one MAC per DSP slice per clock);
else ``offline``. The budgets are assumptions to set per machine and board, not measurements.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
from scipy import signal as sps

f32 = np.float32


@dataclass(frozen=True)
class Design:
    name: str = ""
    filter: str = "iir:butter:2"          # none | iir:<butter|cheby2|ellip>:<order> | fir:<taps>[:min]
    band: tuple[float, float] = (150.0, 250.0)
    feature: str = "hilbert:31"
    smooth_ms: float = 4.0
    onset_sd: float = 3.0
    offset_sd: float = 2.0
    min_ms: float = 1.0
    refr_ms: float = 140.0
    hop: int = 1
    calib_s: float = 20.0
    decim: str = ""                       # "" | cic:<R>:<N>: CIC decimator (N stages, by R) before the filter
    gate: str = ""                        # movement gate on triggers (replay.movement), e.g. "acc:500:1.2|hang:300"

    @property
    def R(self) -> int:
        return int(self.decim.split(":")[1]) if self.decim else 1

    def label(self) -> str:
        return self.name or ((f"{self.decim} -> " if self.decim else "") + (f"[{self.gate}] " if self.gate else "") + f"{self.filter} {self.band[0]:g}-{self.band[1]:g} | {self.feature} | sm {self.smooth_ms:g} | "
                             f"{self.onset_sd:g}/{self.offset_sd:g} SD | {self.min_ms:g} ms | hop {self.hop}")

    def with_(self, **kw: Any) -> "Design":
        if "band" in kw:
            kw["band"] = tuple(float(v) for v in kw["band"])
        return replace(self, **kw)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["band"] = f"{self.band[0]:g}-{self.band[1]:g}"
        d["label"] = self.label()
        return d


@dataclass(frozen=True)
class Budget:
    pc_macs_per_s: float = 2e8        # per channel, one core, with headroom for the GUI
    pc_min_hop: int = 20              # the GUI's smallest block (64 audio samples at 96 kHz -> 20 at 30 kHz)
    fpga_clock_hz: float = 100e6
    fpga_dsp: int = 80                # DSP slices given to the detector


# ---------------------------------------------------------------------------------------- stages
def _ms(fs: float, ms: float) -> int:
    return max(1, int(math.ceil(fs * ms / 1000.0)))


def filter_stage(d: Design, fs: float) -> tuple[str, Any]:
    """('sos', sos) | ('fir', taps) | ('none', None)."""
    kind = d.filter.split(":")
    lo, hi = d.band
    if kind[0] == "none":
        return "none", None
    if kind[0] == "iir":
        fam, order = kind[1], int(kind[2])
        if fam == "butter":
            sos = sps.butter(order, [lo, hi], "bandpass", fs=fs, output="sos")
        elif fam == "cheby2":
            sos = sps.cheby2(order, 40, [lo * 0.85, hi * 1.15], "bandpass", fs=fs, output="sos")
        elif fam == "ellip":
            sos = sps.ellip(order, 0.5, 40, [lo, hi], "bandpass", fs=fs, output="sos")
        else:
            raise ValueError(f"unknown IIR family {fam!r}")
        return "sos", sos
    if kind[0] == "fir":
        n = int(kind[1])
        taps = sps.firwin(n | 1, [lo, hi], pass_zero=False, fs=fs)
        if len(kind) > 2 and kind[2] == "min":
            taps = sps.minimum_phase(taps, method="homomorphic", half=False)
        return "fir", taps
    raise ValueError(f"unknown filter {d.filter!r}")


def _fir(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Causal FIR: y[n] = sum_k h[k] x[n-k], truncated to the input's length. Short kernels directly
    (exact), long ones by overlap-add FFT, whose output before an impulse is rounding noise only."""
    if h.size <= 64:
        return sps.lfilter(h, [1.0], x)
    return sps.oaconvolve(x, h)[: x.size]


def apply_filter(x: np.ndarray, d: Design, fs: float) -> np.ndarray:
    kind, coef = filter_stage(d, fs)
    if kind == "sos":
        return sps.sosfilt(coef, x)
    if kind == "fir":
        return _fir(x, coef)
    return np.asarray(x, float)


def hilbert_taps(n: int) -> np.ndarray:
    n = n | 1
    k = np.arange(n) - (n - 1) // 2
    h = np.where(k % 2 != 0, 2.0 / (np.pi * np.where(k == 0, 1, k)), 0.0)
    return h * np.hamming(n)


def morlet_bank(d: Design, fs: float, cycles: float, n_freq: int = 5) -> list[np.ndarray]:
    """Complex Morlet kernels over the band, each normalised to unit gain at its frequency; length
    covers +-3 SD of the Gaussian, so each delays by half its length."""
    out = []
    for f in np.geomspace(d.band[0], d.band[1], n_freq):
        sd = cycles / (2 * np.pi * f)
        L = int(math.ceil(6 * sd * fs)) | 1
        t = (np.arange(L) - (L - 1) / 2) / fs
        w = np.exp(2j * np.pi * f * t) * np.exp(-t ** 2 / (2 * sd ** 2))
        out.append(w / np.abs(np.sum(w * np.exp(-2j * np.pi * f * t))))
    return out


def feature_stage(y: np.ndarray, x: np.ndarray, d: Design, fs: float) -> np.ndarray:
    """``y`` the filtered signal, ``x`` the raw one (for the band ratio)."""
    name, *arg = d.feature.split(":")
    if name == "rms":
        w = _ms(fs, float(arg[0]) if arg else 2.0)
        return np.sqrt(np.maximum(_fir(y * y, np.ones(w) / w), 0))
    if name == "envelope":
        return np.abs(y)
    if name == "tkeo":
        out = np.zeros_like(y)
        out[2:] = y[1:-1] ** 2 - y[:-2] * y[2:]       # the operator centred one sample back: causal
        return np.abs(out)
    if name == "hilbert":
        h = hilbert_taps(int(arg[0]) if arg else 31)
        delay = (h.size - 1) // 2
        q = _fir(y, h)
        i = np.zeros_like(y)
        i[delay:] = y[: y.size - delay]                 # real part delayed to line up with the FIR's output
        return np.hypot(i, q)
    if name == "wavelet":
        bank = morlet_bank(d, fs, float(arg[0]) if arg else 5.0)
        Lmax = max(k.size for k in bank)
        p = np.zeros(y.size)
        for k in bank:
            c = _fir(y, k)
            sh = (Lmax - k.size) // 2                   # align every kernel to the longest one's delay
            p[sh:] += np.abs(c[: c.size - sh]) ** 2
        return np.sqrt(p / len(bank))
    if name == "plugin":
        from .plugin_sim import raw_feature
        return raw_feature(y, arg[0], f32(fs), 0.0)      # the plugin's own Envelope / TKEO / Hilbert (all-pass)
    if name == "bandratio":
        w = _ms(fs, float(arg[0]) if arg else 10.0)
        k = np.ones(w) / w
        return _fir(y * y, k) / np.maximum(_fir(np.asarray(x, float) ** 2, k), 1e-12)
    raise ValueError(f"unknown feature {d.feature!r}")


def cic(x: np.ndarray, R: int, N: int) -> np.ndarray:
    """CIC decimator: N cascaded length-R moving sums (integrator-comb pairs, differential delay 1), then
    every R-th output, aligned to the last input sample it has seen (output k <- input (k+1) R - 1), gain
    normalised to 1. Multiplier-free in hardware: N adds at the input rate and N at the output rate."""
    y = np.asarray(x, float)
    for _ in range(N):
        c = np.r_[0.0, np.cumsum(y)]
        y = (c[1:] - c[np.maximum(np.arange(1, y.size + 1) - R, 0)]) / R
    return y[R - 1::R]


def feature(x: np.ndarray, d: Design, fs: float) -> np.ndarray:
    """The feature trace; at fs / R when the design decimates."""
    x = np.asarray(x, float)
    if d.decim:
        _, R, N = d.decim.split(":")
        x, fs = cic(x, int(R), int(N)), fs / int(R)
    y = apply_filter(x, d, fs)
    f = feature_stage(y, x, d, fs)
    if d.smooth_ms > 0:
        f = _fir(f, np.ones(_ms(fs, d.smooth_ms)) / _ms(fs, d.smooth_ms))
    return f.astype(f32)


# ---------------------------------------------------------------------------------------- detection
def detect(x: np.ndarray, d: Design, fs: float, t0: float = 0.0, feat: np.ndarray | None = None) -> dict[str, Any]:
    """Onsets of ``d`` on ``x``. Baseline: mean / SD of the feature over the first ``calib_s`` (only
    trailing samples, as online); nothing is detected before calibration ends. An onset (``min_ms``
    above ``onset_sd``) is acted on at the end of its hop (``hop`` > 1: block processing). Returns decisions shaped like ``plugin_sim`` rows."""
    f = feature(x, d, fs) if feat is None else feat
    R = d.R
    n_in = len(x)
    fs = fs / R                                         # the feature's rate
    n = f.size
    cal = min(n, int(round(d.calib_s * fs)))
    if d.hop > 1 and R == 1:
        cal = min(n, int(math.ceil(cal / d.hop) * d.hop))
    mu, sd = float(np.mean(f[:cal])), float(np.std(f[:cal], ddof=1)) if cal > 1 else 1.0
    z = (f - mu) / sd if sd > 0 else np.zeros(n)
    above = z > d.onset_sd
    m = _ms(fs, d.min_ms)
    # run length of 'above' ending at each sample
    idx = np.arange(n)
    last_below = np.maximum.accumulate(np.where(~above, idx, -1))
    run = idx - last_below
    # the onset: where a run above onset_sd first reaches the minimum duration. A block-processing host
    # handles a whole block at once: the onset is found when the block arrives, so the trigger waits for
    # the end of its hop.
    cand = np.flatnonzero(run == m)
    cand = cand[cand >= cal]
    below_off = np.flatnonzero(z < d.offset_sd)
    refr = _ms(fs, d.refr_ms)
    decisions, free_from = [], cal
    for k in cand:
        if k < free_from:
            continue
        j = int(np.searchsorted(below_off, k))
        end = int(below_off[j]) if j < below_off.size else n
        k_in = (int(k) + 1) * R - 1                     # the input sample at which the decimated value exists
        dec = int(min(n_in - 1, (k_in // d.hop + 1) * d.hop - 1)) if d.hop > 1 else k_in
        decisions.append({"sample_number": k_in, "decided_sample": dec, "time_s": t0 + dec / (fs * R),
                          "onset_time_s": t0 + k_in / (fs * R), "decision": "fired", "veto": "", "ripple_z": float(z[k]),
                          "end_sample": min(n_in, (end + 1) * R - 1), "stim_sent": 1})
        free_from = end + refr
    return {"decisions": decisions, "calib_end": min(n_in - 1, cal * R), "baseline": (mu, sd), "feature": f}


# ---------------------------------------------------------------------------------------- cost
def group_delay_ms(kind: str, coef: Any, f0: float, fs: float) -> float:
    if kind == "none":
        return 0.0
    if kind == "fir":
        w, gd = sps.group_delay((coef, [1.0]), w=[f0], fs=fs)
        return 1000.0 * float(gd[0]) / fs
    total = 0.0
    for s in coef:
        w, gd = sps.group_delay((s[:3], s[3:]), w=[f0], fs=fs)
        total += float(gd[0])
    return 1000.0 * total / fs


def cost(d: Design, fs: float, budget: Budget = Budget()) -> dict[str, Any]:
    fs_in, R = fs, d.R
    fs = fs / R                                        # filter and feature run at the decimated rate
    kind, coef = filter_stage(d, fs)
    f0 = math.sqrt(d.band[0] * d.band[1])
    macs = {"none": 0.0, "sos": 5.0 * (len(coef) if kind == "sos" else 0), "fir": 0.0}[kind]
    if kind == "fir":
        macs = float(coef.size) if d.filter.endswith(":min") else (coef.size + 1) / 2   # linear phase folds in half
    name, *arg = d.feature.split(":")
    feat_delay = 0.0
    if name == "rms":
        macs += 3
        feat_delay = 1000.0 * (_ms(fs, float(arg[0]) if arg else 2.0) - 1) / 2 / fs
    elif name in ("envelope",):
        macs += 1
    elif name == "tkeo":
        macs += 3
        feat_delay = 1000.0 / fs
    elif name == "hilbert":
        n = hilbert_taps(int(arg[0]) if arg else 31).size
        macs += (n + 1) / 4 + 2                         # odd taps only, antisymmetric: a quarter of the taps
        feat_delay = 1000.0 * ((n - 1) // 2) / fs
    elif name == "wavelet":
        bank = morlet_bank(d, fs, float(arg[0]) if arg else 5.0)
        macs += sum(2 * k.size for k in bank) + 3 * len(bank)
        feat_delay = 1000.0 * (max(k.size for k in bank) - 1) / 2 / fs
    elif name == "plugin":
        macs += {"Envelope": 1, "TKEO": 3, "Hilbert": 14}.get(arg[0], 0)     # all-pass Hilbert: 6 second-order sections
        if arg[0] == "Hilbert":
            from .params import PluginParams
            from .plugin_sim import hilbert_delay_ms
            feat_delay = hilbert_delay_ms(PluginParams(), fs, f0)
        elif arg[0] == "TKEO":
            feat_delay = 1000.0 / fs
    elif name == "bandratio":
        macs += 6
        feat_delay = 1000.0 * (_ms(fs, float(arg[0]) if arg else 10.0) - 1) / 2 / fs
    if d.smooth_ms > 0:
        macs += 2
    macs = macs / R                                     # per input sample
    adds = 0.0
    cic_delay = 0.0
    if R > 1:
        N = int(d.decim.split(":")[2])
        adds = N + N / R
        cic_delay = 1000.0 * N * (R - 1) / 2 / fs_in
    rate = macs * fs_in
    fs_for_wait = fs_in
    parts = {"decimation": cic_delay, "filter": group_delay_ms(kind, coef, f0, fs), "feature": feat_delay,
             "smoothing": 1000.0 * (_ms(fs, d.smooth_ms) - 1) / 2 / fs if d.smooth_ms > 0 else 0.0,
             "min_duration": 1000.0 * _ms(fs, d.min_ms) / fs, "decision_wait": 1000.0 * (d.hop - 1) / 2 / fs_for_wait}
    if d.hop >= budget.pc_min_hop and rate <= budget.pc_macs_per_s:
        platform = "pc"
    elif rate <= budget.fpga_dsp * budget.fpga_clock_hz:
        platform = "fpga"
    else:
        platform = "offline"
    return {"macs_per_sample": macs, "adds_per_sample": adds, "macs_per_s": rate, "platform": platform,
            "latency_model_ms": sum(parts.values()), **{f"delay_{k}_ms": v for k, v in parts.items()}}


def grid(base: Design, axes: dict[str, list[Any]]) -> list[Design]:
    import itertools
    names = list(axes)
    return [base.with_(**dict(zip(names, vals))) for vals in itertools.product(*(axes[n] for n in names))] or [base]


__all__ = ["Design", "Budget", "feature", "detect", "cost", "grid", "filter_stage", "hilbert_taps", "morlet_bank"]


def run_designs(inputs, designs: list[Design], labels, budget: Budget = Budget(), pre_ms: float = 20.0,
                post_ms: float = 0.0, reference: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Detect with every design on ``inputs.signal`` and score them all from the same start (the latest
    calibration end). Trigger time = the decision sample (what a stimulus could follow). ``reference``:
    extra rows ``{"label", "decisions", "calib_end_s"}`` (e.g. the plugin simulation) scored alike."""
    from .scoring import score

    fs = float(inputs.fs)
    runs = []
    cache: dict[tuple, np.ndarray] = {}
    for d in designs:
        key = (d.filter, d.band, d.feature, d.smooth_ms)       # the feature does not depend on thresholds or hop
        if key not in cache:
            cache.clear()                                       # designs come grouped: keep one trace in memory
            cache[key] = feature(inputs.signal, d, fs)
        r = detect(inputs.signal, d, fs, feat=cache[key])
        for row in r["decisions"]:
            row["time_s"] = float(inputs.times(row["decided_sample"]))
        runs.append((d, r["decisions"], float(inputs.times(min(r["calib_end"], inputs.signal.size - 1)))))
    start = max([c for _, _, c in runs] + [x["calib_end_s"] for x in reference or []])
    end = float(inputs.times(inputs.signal.size - 1))
    rows = []
    for i, (d, dec, _) in enumerate(runs):
        m = score(dec, labels, start, end, pre_ms, post_ms).metrics
        rows.append({"run": f"d{i:04d}", **{f"d.{k}": v for k, v in d.to_dict().items()}, **cost(d, fs, budget), **m})
    for j, ref in enumerate(reference or []):
        m = score(ref["decisions"], labels, start, end, pre_ms, post_ms).metrics
        rows.append({"run": f"ref{j}", "d.label": ref["label"], "platform": ref.get("platform", ""), **m})
    return rows
