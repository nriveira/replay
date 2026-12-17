from __future__ import annotations

import numpy as np

from replay import PluginParams
from replay.tune import Evaluator, best_params, search, tune
from replay.space import tuned


def test_evaluator_lands_on_the_target_rate(synth):
    inputs, labels = synth
    ev = Evaluator(inputs, labels, rate_per_min=4.0, scored_from=25.0, block_s=10)
    p = PluginParams(detect_method="Hilbert", smooth_ms=4, filter="Band+Notch", block_size=64)
    pt = ev.evaluate(p)
    assert pt.at["in_range"]
    rates = [r["fp_per_min_upper"] for r in pt.runs]
    assert min(rates) <= 4.0 <= max(rates)
    assert 0 <= pt.recall <= 1 and pt.at_counts.shape == (ev.nb, 4)
    n = ev.n_sims
    assert ev.evaluate(p) is pt and ev.n_sims == n               # memoised
    assert ev.evaluate(p.with_(ripple_std=9.0)) is pt            # the threshold is solved for, not a key


def test_search_never_ends_worse_and_profiles_the_optimum(synth):
    inputs, labels = synth
    start = PluginParams(detect_method="RMS", rms_samples=8, filter="Band+Notch", filt_lo=40, block_size=64, time_thresh=2)
    out = tune(inputs, labels, start, rate_per_min=4.0, scored_from=25.0, names=["filt_lo", "time_thresh"],
               space={"filt_lo": [40.0, 150.0], "time_thresh": [2.0, 5.0]}, rounds=2, block_s=10, n_boot=100)
    best = out["best"]
    assert best.recall >= out["compare"][0]["recall"]
    assert best.params.filt_lo == 150.0                          # a band reaching into the LFP loses, and is left
    prof = {(r["param"], r["value"]) for r in out["profile"]}
    assert {("filt_lo", "40"), ("filt_lo", "150"), ("time_thresh", "2"), ("time_thresh", "5")} <= prof
    assert sum(r["chosen"] for r in out["profile"]) == 2
    assert out["compare"][0]["name"] == "start" and out["compare"][0]["d_recall"] == 0
    bp = out["best_params"]
    assert abs(bp.ripple_std - best.at["onset_sd"]) <= 0.025


def test_search_respects_the_latency_ceiling(synth):
    inputs, labels = synth
    ev = Evaluator(inputs, labels, rate_per_min=4.0, scored_from=25.0, block_s=10)
    start = PluginParams(detect_method="Hilbert", smooth_ms=4, filter="Band+Notch", block_size=64)
    specs = tuned(["smooth_ms"], {"smooth_ms": [1.0, 4.0, 30.0]})
    best, _ = search(ev, start, specs, latency_max_ms=None)
    slow = ev.evaluate(start.with_(smooth_ms=30.0))
    ceiling = slow.latency - 1.0
    best2, _ = search(ev, start.with_(smooth_ms=30.0), specs, latency_max_ms=ceiling)
    assert best2.latency <= ceiling


def test_candidate_gates_are_reported_apart(synth):
    inputs, labels = synth
    inputs = inputs.__class__(**{**inputs.__dict__, "imu": {"acc": inputs.acc, "gyro": np.zeros_like(inputs.acc)},
                                 "imu_t": inputs.acc_t, "imu_fs": 100.0})
    start = PluginParams(detect_method="Hilbert", smooth_ms=4, filter="Band+Notch", block_size=64)
    out = tune(inputs, labels, start, rate_per_min=4.0, scored_from=25.0, names=["smooth_ms"],
               space={"smooth_ms": [4.0]}, gates=["accsd:300:1.0"], block_s=10, n_boot=50)
    names = [r["name"] for r in out["compare"]]
    assert "optimum + accsd:300:1.0" in names
    assert out["best"].gate == ""                                # the plugin optimum carries no candidate gate


def test_a_method_is_judged_with_its_own_settings_tuned(synth):
    inputs, labels = synth
    ev = Evaluator(inputs, labels, rate_per_min=4.0, scored_from=25.0, block_s=10)
    start = PluginParams(detect_method="RMS", rms_samples=8, filter="Band+Notch", block_size=64, time_thresh=2)
    specs = tuned(["detect_method", "smooth_ms"], {"detect_method": ["RMS", "Hilbert"], "smooth_ms": [1.0, 4.0]})
    _, trace = search(ev, start, specs, rounds=1)
    assert any(r["param"] == "detect_method=Hilbert: smooth_ms" for r in trace)


def test_best_toml_round_trips(tmp_path, synth):
    import tomllib
    from replay.tune import write
    inputs, labels = synth
    start = PluginParams(detect_method="RMS", rms_samples=8, filter="Band+Notch", notch_hz=(), block_size=64, time_thresh=2)
    out = tune(inputs, labels, start, rate_per_min=4.0, scored_from=25.0, names=["time_thresh"],
               space={"time_thresh": [2.0]}, block_s=10, n_boot=20)
    write(out, tmp_path)
    back = PluginParams.from_plugin(tomllib.loads((tmp_path / "best.toml").read_text())["base"])
    assert back == out["best_params"]
