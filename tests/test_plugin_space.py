"""Every parameter the plugin registers is accounted for in replay.space, with the plugin's defaults
and ranges, and the movement gate's simulation follows its documented rules.

The registry test reads ``Source/RippleDetector.cpp`` in a ripple-detector checkout
(``$RIPPLE_DETECTOR_DIR``, else ``../ripple-detector``) and is skipped without one."""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest

from replay import PluginParams, simulate
from replay.space import BRANCH_ONLY, BY_NAME, SPACE, plugin_parameters, tuned

ROOT = Path(__file__).resolve().parents[1]
RD = Path(os.environ.get("RIPPLE_DETECTOR_DIR", ROOT.parent / "ripple-detector"))
SRC = RD / "Source" / "RippleDetector.cpp"
needs_plugin = pytest.mark.skipif(not SRC.is_file(), reason="needs a ripple-detector checkout")


@pytest.fixture(scope="module")
def plugin():
    return plugin_parameters(SRC.read_text())


@needs_plugin
def test_every_plugin_parameter_is_in_the_space(plugin):
    assert len(plugin) > 40, "the parser found too few parameters: registerParameters changed shape"
    missing = sorted(set(plugin) - set(BY_NAME))
    assert not missing, f"plugin parameters with no role in replay.space: {missing}"


@needs_plugin
def test_no_stale_names(plugin):
    stale = sorted(set(BY_NAME) - set(plugin))
    assert not stale, f"in replay.space but no longer in the plugin: {stale}"
    merged = sorted(set(BRANCH_ONLY) & set(plugin))
    assert not merged, f"merged into the plugin, move from BRANCH_ONLY to SPACE: {merged}"


@needs_plugin
def test_defaults_and_ranges_match(plugin):
    for s in SPACE:
        rec = plugin[s.name]
        if s.range is not None:
            assert (rec["min"], rec["max"]) == s.range, s.name
            for v in s.values:
                assert s.range[0] <= v <= s.range[1], (s.name, v)
        if "default" in rec and s.default is not None:
            assert float(s.default) == rec["default"], s.name
        if "choices" in rec and s.values:
            assert set(s.values) <= set(rec["choices"]), s.name


@needs_plugin
def test_params_defaults_match_plugin(plugin):
    """PluginParams' defaults are the plugin's defaults."""
    p = PluginParams()
    for f in dataclasses.fields(PluginParams):
        rec = plugin.get(f.name)
        if rec and "default" in rec:
            assert float(getattr(p, f.name)) == rec["default"], f.name


def test_every_tuned_parameter_is_a_simulated_field():
    fields = {f.name for f in dataclasses.fields(PluginParams)}
    for s in tuned():
        assert s.name in fields, s.name
        for v in s.values:
            PluginParams().with_(**{s.name: v})          # every value is accepted


def test_every_tuned_parameter_changes_the_simulation():
    """Each searched parameter, where it applies, moves at least one decision on a synthetic recording
    (a parameter the simulator ignored would be searched for nothing)."""
    from test_plugin_parity import recording
    fs = 2500.0
    sig, noise = recording(fs, seconds=80.0)
    rng = np.random.default_rng(5)
    n_acc = int(80 * 100)
    acc = np.tile([0.0, 0.0, 9.8], (n_acc, 1)) + rng.normal(0, 0.05, (n_acc, 3))
    acc[3000:5000] += rng.normal(0, 3.0, (2000, 3))          # 30-50 s moving
    base = PluginParams(block_size=64, filter="Band+Notch", ripple_std=2.5, noise_channel="N", time_thresh=2)
    ctx = {
        "ripple_std_off": dict(detect_method="Hilbert", smooth_ms=4), "smooth_ms": dict(detect_method="Hilbert"),
        "hilbert_ms": dict(detect_method="Hilbert", smooth_ms=4), "max_dur": dict(detect_method="Envelope", smooth_ms=4, refr_time=20),
        "rms_samples": dict(detect_method="RMS"), "time_thresh": dict(rms_samples=8), "adapt_tau": dict(baseline="Adaptive"),
        "acc_thresh": dict(mov_detect="ACC m/s2"), "acc_window": dict(mov_detect="ACC m/s2", acc_thresh=1.0),
        "mov_std": dict(mov_detect="ACC"), "min_time_st": dict(mov_detect="ACC", mov_std=3),
        "min_time_mov": dict(mov_detect="ACC", mov_std=3, min_time_st=100),
        "noise_std": dict(noise_mode="Veto"),
    }
    for s in tuned():
        p0 = base.with_(**ctx.get(s.name, {}))
        assert s.when(p0), s.name
        seen = set()
        for v in s.values:
            p = p0.with_(**{s.name: v})
            sim = simulate(sig, fs, p, noise=noise, acc=acc, acc_fs=100.0)
            seen.add(tuple((d["sample_number"], d["decision"]) for d in sim.decisions))
        assert len(seen) > 1, f"{s.name}: no value changed a decision"


def test_legacy_movement_gate_blocks_and_releases():
    """ACC: blocked once the magnitude's RMS stays above mean + Mov. Std Dev SD for Min Move Time,
    released after Min Time Steady below it; nothing is blocked during calibration."""
    from replay.plugin_sim import _blocks, legacy_movement
    fs, afs = 1000.0, 100.0
    n = int(60 * fs)
    rng = np.random.default_rng(0)
    acc = np.tile([0.0, 0.0, 9.8], (6000, 1)) + rng.normal(0, 0.02, (6000, 3))
    acc[3000:3500] += 5.0                                   # 30-35 s: moving
    edges = _blocks(n, 10)
    p = PluginParams(mov_detect="ACC", mov_std=5, min_time_mov=50, min_time_st=1000, rms_samples=128)
    calib_blocks = int(20 * fs / 10)
    blocked, _ = legacy_movement(acc, np.arange(6000) / afs, afs, p, edges, fs, 0.0, calib_blocks)
    t = (edges[1:] - 1) / fs
    assert not blocked[t < 30].any()
    on = t[np.flatnonzero(blocked)[0]]
    off = t[np.flatnonzero(blocked)[-1]]
    assert 30.0 < on <= 30.1                                # > 50 ms above, at 10 ms per movement sample
    assert 35.95 <= off <= 36.1                             # > 1000 ms below after 35 s
