"""Candidate plugin features, prototyped in Python before anyone writes C++.

A prototype is an extra veto applied to the simulated decisions: ``fn(sim, inputs) -> bool array``,
True where the decision should be vetoed. ``replay.gaps.rank`` scores each one against the hand labels
exactly like a plugin parameter change, and the ones that pay for themselves are what to build next in
ripple-detector (``Source/DetectionMethods`` is JUCE-free, so a port gets a parity test here for free).

Every prototype must be causal - it may use samples up to the decision sample and statistics from the
calibration stretch only (``tests/test_causality.py`` checks the ones below with an impulse).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.signal import butter, sosfilt

from .data import Inputs
from .plugin_sim import SimResult, raw_feature, smooth


@dataclass(frozen=True)
class Prototype:
    name: str
    description: str
    fn: Callable[[SimResult, Inputs], np.ndarray]
    needs: tuple[str, ...] = ()        # extra channels it reads


def _calib_z(x: np.ndarray, calib_end: int) -> np.ndarray:
    ref = x[:calib_end]
    sd = float(np.std(ref, ddof=1)) if ref.size > 1 else 0.0
    return (x - float(np.mean(ref))) / sd if sd > 0 else np.zeros_like(x)


def _samples(sim: SimResult) -> np.ndarray:
    return np.array([d["sample_number"] for d in sim.decisions], int)


def sharp_wave(channel: str, band: tuple[float, float] = (2.0, 40.0), threshold_sd: float = -1.0,
               lookback_ms: float = 20.0) -> Prototype:
    """Sharp-wave conjunction: keep an onset only if ``channel`` (a stratum radiatum contact) was
    deflected below ``threshold_sd`` (calibration SDs of its causal 2-40 Hz band) at some point in the
    ``lookback_ms`` up to the onset. Costs a second channel at a specific depth."""
    def fn(sim: SimResult, inp: Inputs) -> np.ndarray:
        x = inp.extra[channel].astype(np.float64)
        sos = butter(2, band, "bandpass", fs=inp.fs, output="sos")
        z = _calib_z(sosfilt(sos, x), sim.calib_end)
        k = _samples(sim)
        w = max(1, int(round(lookback_ms / 1000 * inp.fs)))
        lo = np.maximum(k - w + 1, 0)
        return np.array([z[a:b + 1].min() > threshold_sd if b < z.size else True for a, b in zip(lo, k)], bool)
    return Prototype(f"sharp_wave[{channel}<{threshold_sd:g}SD]", sharp_wave.__doc__ or "", fn, (channel,))


def coincidence(channels: tuple[str, ...], k_of_n: int, threshold_sd: float = 3.0) -> Prototype:
    """Multichannel coincidence: keep an onset only if at least ``k_of_n`` of ``channels`` also have
    their own feature (the plugin's method and smoothing, through the plugin's filter) above
    ``threshold_sd`` calibration SDs at the onset sample. The dual-threshold + coincidence detector of
    deployed closed-loop rigs; costs one feature per extra channel."""
    def fn(sim: SimResult, inp: Inputs) -> np.ndarray:
        from .plugin_sim import _ms_to_samples, apply_filter, filter_sos
        p = sim.params
        sos = filter_sos(p, inp.fs)
        k = _samples(sim)
        votes = np.zeros(k.size, int)
        meth = p.detect_method if p.detect_method != "RMS" else "Envelope"
        L = max(1, _ms_to_samples(np.float32(inp.fs), float(np.float32(p.smooth_ms))))
        for c in channels:
            f = smooth(raw_feature(apply_filter(inp.extra[c], sos), meth, np.float32(inp.fs), p.hilbert_ms), L)
            votes += _calib_z(f, sim.calib_end)[k] >= threshold_sd
        return votes < k_of_n
    return Prototype(f"coincidence[{k_of_n}of{len(channels)}>{threshold_sd:g}SD]", coincidence.__doc__ or "", fn, tuple(channels))

