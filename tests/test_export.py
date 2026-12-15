"""The replay export (one stream the File Reader plays) and the side-by-side comparison."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np

from replay.backtest import run_sim
from replay.export import export_for_file_reader, held_acc, playback_times
from replay.params import PluginParams
from replay.sweep import Sweep
from replay.versus import pair, versus


def test_export_roundtrip_and_simulation_agrees(synth, tmp_path):
    inputs, labels = synth
    q = lambda x: (np.round(x[: int(60 * inputs.fs)] / 0.195) * 0.195).astype(np.float32)   # as a recording stores it
    inputs = replace(inputs, signal=q(inputs.signal), noise=q(inputs.noise), extra={})
    p = PluginParams(detect_method="Hilbert", ripple_std=3.0, time_thresh=1, smooth_ms=4, filter="Band+Notch",
                     ripple_input="SIG", noise_channel="NOISE", mov_detect="ACC m/s2", mov_channels=("X", "Y", "Z"),
                     block_size=256)
    man = export_for_file_reader(inputs, p, tmp_path / "exp", "exp", labels=[])
    assert man["channels"] == ["SIG", "NOISE", "ACC_X", "ACC_Y", "ACC_Z"]
    assert man["plugin_values"]["ripple_input"] == 1 and man["plugin_values"]["noise_channel"] == 2
    assert man["plugin_values"]["mov_channels"] == "ACC_X,ACC_Y,ACC_Z"
    oebin = json.loads((tmp_path / "exp" / "Record Node 1" / "experiment1" / "recording1" / "structure.oebin").read_text())
    st = oebin["continuous"][0]
    raw = np.fromfile(tmp_path / "exp" / "Record Node 1" / "experiment1" / "recording1" / "continuous" /
                      st["folder_name"] / "continuous.dat", "<i2").reshape(-1, st["num_channels"])
    assert raw.shape[0] == inputs.signal.size
    assert np.max(np.abs(raw[:, 0] * 0.195 - inputs.signal)) <= 0.0976
    h = held_acc(inputs)
    assert np.allclose(raw[:, 2:] * 0.001, h, atol=6e-4)
    k = int(30.123 * inputs.fs)                                   # held, causal: the last IMU sample at or before
    j = np.searchsorted(inputs.acc_t, k / inputs.fs, "right") - 1
    assert np.allclose(h[k], inputs.acc[j])
    # the export's sweep file loads it back, and the simulation on the export fires where it fired before
    sw = Sweep.load(tmp_path / "exp" / "exp.toml")
    ex_inputs = sw.inputs(sw.base_params())
    assert ex_inputs.signal.size == inputs.signal.size and sw.base_params().mov_channels == ("ACC_X", "ACC_Y", "ACC_Z")
    a = [d for d in run_sim(inputs, p.with_(mov_detect="OFF")).decisions]
    b = [d for d in run_sim(ex_inputs, sw.base_params().with_(mov_detect="OFF")).decisions]
    assert [d["sample_number"] for d in a] == [d["sample_number"] for d in b]
    assert np.allclose(playback_times(man, np.array([0, 100])), inputs.t0 + np.array([0, 100]) / inputs.fs)


def test_playback_clock_follows_gaps():
    man = {"fs": 1000.0, "clock_segments": [[0, 10.0], [500, 10.8]]}
    assert np.allclose(playback_times(man, np.array([0, 499, 500, 600])), [10.0, 10.499, 10.8, 10.9])


def test_versus_scores_sources_alike(synth):
    _, labels = synth
    yes = labels.start[labels.label == "yes"] + 0.005
    sources = {"simulation": yes[:-3], "plugin": np.r_[yes, 50.0], "rerun": yes[:-3] + 0.0005}
    r = versus(sources, labels, 21.0, 120.0)
    assert r["metrics"]["plugin"]["recall"] == 1.0 and r["metrics"]["simulation"]["tp"] == len(yes) - 3
    assert r["agreement"]["simulation vs rerun"]["paired"] == len(yes) - 3
    assert pair(np.array([1.0, 2.0]), np.array([1.001, 3.0]), 0.002)["paired"] == 1
