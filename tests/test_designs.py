"""The design space: every filter and feature causal, decisions blind to the future, cost and platform."""
from __future__ import annotations

import numpy as np
import pytest

from replay.designs import Budget, Design, cost, detect, feature, grid, run_designs

FILTERS = ["none", "iir:butter:2", "iir:butter:4", "iir:cheby2:2", "iir:ellip:2", "fir:101", "fir:101:min"]
FEATURES = ["rms:2", "envelope", "tkeo", "hilbert:31", "wavelet:5", "bandratio:10"]


@pytest.mark.parametrize("filt", FILTERS)
@pytest.mark.parametrize("feat", FEATURES)
def test_impulse_is_causal(filt, feat):
    fs = 2500.0
    x = np.zeros(4000)
    x[2000] = 1000.0
    d = Design(filter=filt, feature=feat, smooth_ms=4)
    f = feature(x, d, fs).astype(float)
    # long kernels convolve by FFT (overlap-add): before the impulse the output is rounding noise
    # (~1e-14 of the peak), not information from the future. Anything above 1e-9 of the peak is a leak.
    assert np.max(np.abs(f[:2000])) <= 1e-9 * np.max(np.abs(f))
    assert np.any(f[2000:] != 0)


@pytest.mark.parametrize("d", [Design(), Design(filter="fir:151", feature="wavelet:5", hop=64),
                               Design(filter="iir:butter:4", feature="rms:3", hop=20)])
def test_future_never_changes_past_decisions(synth, d):
    inputs, _ = synth
    x = inputs.signal
    cut = x.size * 2 // 3
    full = detect(x, d, inputs.fs)["decisions"]
    y = x.copy()
    y[cut:] = np.random.default_rng(1).normal(0, 200, y.size - cut)
    alt = detect(y, d, inputs.fs)["decisions"]
    before = lambda ds: [(r["sample_number"], r["decided_sample"]) for r in ds if r["end_sample"] < cut]
    assert before(full) == before(alt)


def test_baseline_is_the_calibration_stretch_only(synth):
    inputs, _ = synth
    d = Design(calib_s=20.0)
    x = inputs.signal.copy()
    r1 = detect(x, d, inputs.fs)
    x[int(30 * inputs.fs):] *= 5
    r2 = detect(x, d, inputs.fs)
    assert r1["baseline"] == r2["baseline"]
    assert all(r["decided_sample"] >= r1["calib_end"] for r in r1["decisions"])


def test_designs_find_the_ripples_and_hop_waits(synth):
    inputs, labels = synth
    designs = grid(Design(onset_sd=3), {"feature": ["hilbert:31", "rms:2", "wavelet:5"], "hop": [1, 32]})
    rows = run_designs(inputs, designs, labels)
    for r in rows:
        assert r["recall"] > 0.5, r["d.label"]
    by = {(r["d.feature"], r["d.hop"]): r for r in rows}
    assert by[("hilbert:31", 32)]["latency_start_ms_median"] > by[("hilbert:31", 1)]["latency_start_ms_median"]
    dec = detect(inputs.signal, Design(hop=256), inputs.fs)["decisions"]
    assert all((r["decided_sample"] + 1) % 256 == 0 and r["decided_sample"] - r["sample_number"] < 256 for r in dec)


def test_cost_and_platform():
    fs = 30000.0
    b = Budget(pc_macs_per_s=2e8, pc_min_hop=20, fpga_dsp=80, fpga_clock_hz=100e6)
    fir = cost(Design(filter="fir:301", feature="envelope", smooth_ms=0, hop=1024), fs, b)
    assert fir["delay_filter_ms"] == pytest.approx(1000 * 150 / fs, rel=1e-3)
    assert fir["platform"] == "pc"
    assert cost(Design(hop=1), fs, b)["platform"] == "fpga"                     # per-sample decisions
    wav = cost(Design(filter="none", feature="wavelet:20", hop=1024), fs, b)
    assert wav["macs_per_s"] > b.pc_macs_per_s and wav["platform"] in ("fpga", "offline")
    iir = cost(Design(filter="iir:butter:2", feature="rms:2", hop=1024), fs, b)
    assert iir["macs_per_sample"] < 20 and iir["latency_model_ms"] > iir["delay_decision_wait_ms"] > 0


@pytest.mark.parametrize("decim", ["cic:4:2", "cic:12:4"])
@pytest.mark.parametrize("feat", ["rms:2", "plugin:Hilbert", "plugin:Envelope", "hilbert:31"])
@pytest.mark.parametrize("filt", ["iir:butter:2", "fir:51"])
def test_cic_front_end_is_causal(decim, feat, filt):
    fs = 30000.0
    x = np.zeros(60000)
    x[30000] = 1000.0
    d = Design(decim=decim, filter=filt, feature=feat, smooth_ms=2)
    f = feature(x, d, fs).astype(float)
    k = 30000 // d.R                                # first decimated output that has seen the impulse
    assert f.size == x.size // d.R
    assert np.max(np.abs(f[:k])) <= 1e-9 * np.max(np.abs(f)) and np.any(f[k:] != 0)


def test_cic_gain_delay_and_cost():
    from replay.designs import cic
    x = np.ones(1200)
    assert np.allclose(cic(x, 12, 4)[10:], 1.0)                      # unit DC gain
    fs = 30000.0
    c = cost(Design(decim="cic:12:4", filter="iir:butter:2", feature="rms:2", hop=20), fs)
    plain = cost(Design(filter="iir:butter:2", feature="rms:2", hop=20), fs)
    assert c["delay_decimation_ms"] == pytest.approx(1000 * 4 * 11 / 2 / fs)
    assert c["macs_per_sample"] < plain["macs_per_sample"] / 6 and c["adds_per_sample"] > 4


def test_decimated_detection_finds_ripples_on_the_input_clock(synth):
    inputs, labels = synth
    rows = run_designs(inputs, [Design(decim="cic:2:3", filter="iir:butter:2", feature="rms:2", onset_sd=3, hop=1)], labels)
    assert rows[0]["recall"] > 0.5
    dec = detect(inputs.signal, Design(decim="cic:2:3", onset_sd=3), inputs.fs)["decisions"]
    assert all((r["sample_number"] + 1) % 2 == 0 for r in dec)
