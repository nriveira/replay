"""The two mandatory tests for anything in the streaming path (CLAUDE.md).

1. Causality: an impulse at t0 leaves every output identically zero before t0, and nothing a
   detector decides before a sample can change when that sample (or anything after it) changes.
2. Baseline leakage: running statistics come from trailing samples only - the baseline is the
   calibration stretch's - and the warm-up window is never scored.
"""
from __future__ import annotations

import numpy as np
import pytest

from replay import PluginParams, simulate
from replay.plugin_sim import acc_score, apply_filter, filter_sos, raw_feature, smooth
from replay.prototypes import coincidence, sharp_wave
from replay.scoring import score

FS = 2500.0


@pytest.mark.parametrize("method", ["Envelope", "TKEO", "Hilbert"])
@pytest.mark.parametrize("hilbert_ms", [0.0, 12.0])
def test_feature_impulse_is_causal(method, hilbert_ms):
    p = PluginParams(filter="Band+Notch", notch_hz=(180.0, 240.0), detect_method=method, hilbert_ms=hilbert_ms)
    x = np.zeros(4000, np.float32)
    x[2000] = 1000.0
    f = smooth(raw_feature(apply_filter(x, filter_sos(p, FS)), method, np.float32(FS), hilbert_ms), 10)
    assert np.all(f[:2000] == 0.0)
    assert np.any(f[2000:] != 0.0)


def test_acc_score_impulse_is_causal():
    a = np.tile([0.0, 0.0, 9.81], (1000, 1))
    a[500, 0] += 50.0
    s = acc_score(a, 100.0, 500.0)
    assert np.allclose(s[:500], 0.0, atol=1e-12)
    assert s[500] > 0


def test_future_never_changes_past_decisions(synth):
    inputs, _ = synth
    p = PluginParams(detect_method="Hilbert", filter="Band+Notch", ripple_std=4, smooth_ms=4, block_size=256,
                     noise_channel="N", mov_detect="ACC m/s2", mov_channels=("X", "Y", "Z"))
    cut = int(80 * FS)
    full = simulate(inputs.signal, FS, p, inputs.noise, inputs.acc, inputs.acc_fs, inputs.acc_t)
    sig2 = inputs.signal.copy()
    sig2[cut:] = np.random.default_rng(9).normal(0, 200, sig2.size - cut)
    acc2 = inputs.acc.copy()
    acc2[inputs.acc_t >= 81.0] += 30.0
    alt = simulate(sig2, FS, p, inputs.noise, acc2, inputs.acc_fs, inputs.acc_t)
    # a decision is final once its block has been handled
    before = lambda r: [(d["sample_number"], d["decision"], d["veto"]) for d in r.decisions if d["block_end_sample"] <= cut]
    assert before(full) == before(alt)
    assert len(before(full)) > 10


@pytest.mark.parametrize("make", [lambda: sharp_wave("DEEP"), lambda: coincidence(("DEEP", "N2"), 1)])
def test_prototypes_are_causal(synth, make):
    inputs, _ = synth
    from replay.backtest import run_sim
    inputs.extra.setdefault("N2", inputs.noise.copy())
    p = PluginParams(detect_method="Hilbert", filter="Band+Notch", ripple_std=4, smooth_ms=4)
    sim = run_sim(inputs, p)
    proto = make()
    v1 = proto.fn(sim, inputs)
    cut = int(80 * FS)
    changed = type(inputs)(**{**inputs.__dict__, "extra": {k: np.r_[v[:cut], -v[cut:] * 50] for k, v in inputs.extra.items()}})
    v2 = proto.fn(sim, changed)
    k = np.array([d["sample_number"] for d in sim.decisions])
    assert np.array_equal(v1[k < cut], v2[k < cut])


def test_baseline_is_the_calibration_stretch_only(synth):
    inputs, _ = synth
    p = PluginParams(detect_method="Envelope", filter="Band+Notch", ripple_std=3, block_size=500)
    a = simulate(inputs.signal, FS, p)
    louder = inputs.signal.copy()
    louder[a.calib_end:] *= 3
    b = simulate(louder, FS, p)
    assert a.calib_end == b.calib_end == int(np.ceil(20 * FS / 500) * 500)
    assert a.baseline_mean == b.baseline_mean and a.baseline_sd == b.baseline_sd
    assert all(d["sample_number"] >= a.calib_end for d in a.decisions)


def test_warmup_is_never_scored(synth):
    inputs, labels = synth
    p = PluginParams(detect_method="Hilbert", filter="Band+Notch", ripple_std=4, smooth_ms=4)
    sim = simulate(inputs.signal, FS, p)
    sc = score(sim.decisions, labels, scored_from=sim.scored_span_s[0])
    assert sc.metrics["scored_s"] == pytest.approx(labels.span[1] - sim.scored_span_s[0])
    assert all(e["start"] >= sim.scored_span_s[0] for e in sc.events)
    # a fake label inside the warm-up must not count as a miss
    from replay.groundtruth import LabelSet
    lab2 = LabelSet(np.r_[5.0, labels.t], np.r_[5.0, labels.start], np.r_[5.05, labels.end], np.concatenate([["yes"], labels.label]),
                    np.r_[5.02, labels.peak], labels.span, True)
    assert score(sim.decisions, lab2, sim.scored_span_s[0]).metrics["fn"] == sc.metrics["fn"]
