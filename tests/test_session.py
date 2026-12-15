"""replay-init's reading of a session folder, the forced (pre-recording) baseline, TTL fidelity input,
and label rows without a measured extent. Synthetic files only, shaped like the U1 sessions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from replay.backtest import run_sim
from replay.groundtruth import LabelSet
from replay.openephys import compare_decisions, find_decision_logs, fit_baseline_from_log, read_plugin_ttl
from replay.params import PluginParams
from replay.plugin_sim import simulate
from replay.scoring import score
from replay.session import scan_session

CH_B = [f"A_CH{i}" for i in range(1, 33)] + ["AUX1", "AUX2", "AUX3"]
IMU = ["IMU_A_QUAT_W", "IMU_A_QUAT_X", "IMU_A_QUAT_Y", "IMU_A_QUAT_Z", "IMU_A_ACC_X", "IMU_A_ACC_Y", "IMU_A_ACC_Z",
       "IMU_A_GYR_X", "IMU_A_GYR_Y", "IMU_A_GYR_Z"]

# the 2026-12-10 layout: trunk -> Splitter; branch 0: Channel Map, Record Node 110; branch 1: Bandpass Filter,
# Ripple Detector (an older build: no filter / noise_mode / acc parameters), Record Node 121
SETTINGS_OLD = """<?xml version="1.0"?>
<SETTINGS><INFO><VERSION>1.0.2</VERSION></INFO>
<SIGNALCHAIN>
 <PROCESSOR name="GLANCE Neuro" nodeId="100"><STREAM name="BroadbandStream" sample_rate="30000.0" channel_count="35"><PARAMETERS/></STREAM></PROCESSOR>
 <PROCESSOR name="Splitter" nodeId="120"><STREAM name="BroadbandStream" sample_rate="30000.0" channel_count="35"><PARAMETERS/></STREAM></PROCESSOR>
 <PROCESSOR name="Channel Map" nodeId="128"><STREAM name="BroadbandStream-A" sample_rate="30000.0" channel_count="35"><PARAMETERS/></STREAM></PROCESSOR>
 <PROCESSOR name="Record Node" nodeId="110"><STREAM name="BroadbandStream-A" sample_rate="30000.0" channel_count="35"><PARAMETERS channels=""/></STREAM></PROCESSOR>
 <SWITCH number="1"/>
 <PROCESSOR name="Bandpass Filter" nodeId="132">
  <STREAM name="BroadbandStream-B" sample_rate="30000.0" channel_count="35"><PARAMETERS enable_stream="1" low_cut="150.0" high_cut="250.0" channels="33,34,35"/></STREAM>
 </PROCESSOR>
 <PROCESSOR name="Ripple Detector" nodeId="134">
  <PROCESSOR_PARAMETERS stim_lockout="500.0" stim_width="50.0"/>
  <STREAM name="BroadbandStream-B" sample_rate="30000.0" channel_count="35"><PARAMETERS enable_stream="1" ripple_input="6" noise_channel="0" detect_method="0" ripple_std="4.0" time_thresh="1.0" refr_time="140.0" rms_samples="64.0" smooth_ms="5.0" ripple_std_off="2.0" max_dur="0" baseline="1" adapt_tau="20.0" mov_detect="0" mov_channels=""/></STREAM>
  <STREAM name="IMUStream-B" sample_rate="100.0" channel_count="10"><PARAMETERS enable_stream="1" ripple_input="1" noise_channel="0" detect_method="0" ripple_std="5.0" mov_detect="0"/></STREAM>
 </PROCESSOR>
 <PROCESSOR name="Record Node" nodeId="121"><STREAM name="BroadbandStream-B" sample_rate="30000.0" channel_count="35"><PARAMETERS channels=""/></STREAM></PROCESSOR>
</SIGNALCHAIN>
<AUDIO sampleRate="96000.0" bufferSize="64" deviceType="DirectSound"/>
</SETTINGS>
"""

# the 2026-12-15 layout: no Bandpass Filter, in-plugin filter, accelerometer veto on IMUStream-B
SETTINGS_NEW = SETTINGS_OLD.replace(
    """ <PROCESSOR name="Bandpass Filter" nodeId="132">
  <STREAM name="BroadbandStream-B" sample_rate="30000.0" channel_count="35"><PARAMETERS enable_stream="1" low_cut="150.0" high_cut="250.0" channels="33,34,35"/></STREAM>
 </PROCESSOR>
""", "").replace(
    'ripple_input="6" noise_channel="0" detect_method="0" ripple_std="4.0" time_thresh="1.0" refr_time="140.0" rms_samples="64.0" smooth_ms="5.0" ripple_std_off="2.0" max_dur="0" baseline="1" adapt_tau="20.0" mov_detect="0" mov_channels=""',
    'ripple_input="8" noise_channel="0" noise_std="2.0" noise_mode="0" filter="2" filt_lo="150.0" filt_hi="250.0" filt_order="2" '
    'notch_hz="180, 240" detect_method="3" ripple_std="3.0" time_thresh="1.0" refr_time="140.0" rms_samples="64.0" smooth_ms="4.0" '
    'hilbert_ms="0.0" ripple_std_off="2.0" max_dur="0" baseline="0" adapt_tau="20.0" mov_detect="3" acc_thresh="1.200000047683716" '
    'acc_window="500.0" acc_scale="1.0" mov_channels="IMU_A_ACC_X,IMU_A_ACC_Y,IMU_A_ACC_Z"')


def _session(tmp: Path, name: str, settings: str, ttl: bool = True, log: bool = False) -> Path:
    ses = tmp / "U1" / "20261210RecordWVideo" / name
    for node, suffix in (("110", "A"), ("121", "B")):
        rec = ses / f"Record Node {node}" / "experiment1" / "recording1"
        rec.mkdir(parents=True)
        (ses / f"Record Node {node}" / "settings.xml").write_text(settings)
        cont = [{"folder_name": f"GLANCE_Neuro-100.BroadbandStream-{suffix}/", "stream_name": f"BroadbandStream-{suffix}",
                 "sample_rate": 30000.0, "source_processor_name": "GLANCE Neuro",
                 "channels": [{"channel_name": c} for c in (CH_B if suffix == "B" else CH_B[::-1])]},
                {"folder_name": f"GLANCE_Neuro-100.IMUStream-{suffix}/", "stream_name": f"IMUStream-{suffix}",
                 "sample_rate": 100.0, "channels": [{"channel_name": c} for c in IMU]}]
        events = []
        if node == "121" and ttl:
            f = "Ripple_Detector-134.BroadbandStream-B/TTL/"
            events.append({"folder_name": f, "source_processor": "Ripple Detector", "stream_name": "BroadbandStream-B"})
            (rec / "events" / f).mkdir(parents=True)
            np.save(rec / "events" / f / "states.npy", np.array([1, -1, 1, -1, 2, -2], np.int16))
            np.save(rec / "events" / f / "sample_numbers.npy", np.array([1000, 1060, 5000, 5060, 7000, 7060], np.int64))
        (rec / "structure.oebin").write_text(json.dumps({"continuous": cont, "events": events}))
    if log:
        (ses / "RippleDetector134_BroadbandStream-B_decisions_2026-12-15_13-05-31.csv").write_text(
            "# Ripple Detector 134\nsample_number,time_s,decision,veto,ripple_z,noise_z,acc_mean_ms2,stim_sent\n")
    (ses.parent / f"ExperimentVideo_{name[:10]}_{name[11:13]}{name[14:16]}.mjpeg").write_bytes(b"")
    return ses


def test_scan_old_build_with_upstream_filter(tmp_path):
    ses = _session(tmp_path, "2026-12-10_17-27-41", SETTINGS_OLD)
    scan = scan_session(ses / "Record Node 110")                 # a Record Node finds its session
    assert scan.path == ses and len(scan.videos) == 1 and len(scan.ttl_folders) == 1 and not scan.decision_logs
    rec = scan.recommend()
    p = rec.params
    assert rec.record_node.name == "Record Node 121" and rec.sees_plugin_input      # downstream of the plugin
    assert rec.stream == "BroadbandStream-B" and rec.acc_stream is None
    assert (p.detect_method, p.ripple_std, p.rms_samples, p.baseline, p.adapt_tau) == ("RMS", 4.0, 64, "Adaptive", 20.0)
    assert p.ripple_input == "A_CH6" and p.noise_channel is None           # 1-based index on stream B's own order
    assert p.filter == "Off" and "filter" in rec.defaulted                 # older build: no in-plugin filter
    assert p.block_size == 20                                              # 64 audio samples at 96 kHz -> 30 kHz
    text = " ".join(rec.warnings)
    assert "Bandpass Filter" in text and "older build" in text and "decision log" in text and "RMS windows" in text
    toml = scan.config_toml("u1_20261210_1727_as_run", rec, ["../labels/x.csv"], data_root=tmp_path)
    assert 'path = "U1/20261210RecordWVideo/2026-12-10_17-27-41/Record Node 121"' in toml
    assert 'ripple_input = "A_CH6"' in toml and "block_size = 20" in toml and "from_settings = true" in toml
    import tomllib
    assert tomllib.loads(toml)["base"]["ripple_input"] == "A_CH6"


def test_scan_new_build_accelerometer_and_log(tmp_path):
    ses = _session(tmp_path, "2026-12-15_12-53-09", SETTINGS_NEW, log=True)
    scan = scan_session(ses)
    rec = scan.recommend()
    p = rec.params
    assert (p.detect_method, p.filter, p.mov_detect, p.ripple_input) == ("Hilbert", "Band+Notch", "ACC m/s2", "A_CH8")
    assert p.mov_channels == ("IMU_A_ACC_X", "IMU_A_ACC_Y", "IMU_A_ACC_Z") and rec.acc_stream == "IMUStream-B"
    assert len(scan.decision_logs) == 1 and not any("older build" in w for w in rec.warnings)
    assert 'acc_stream = "IMUStream-B"' in scan.config_toml("x", rec)
    # the plugin writes its log beside the Record Nodes; compare finds it from inside one
    assert find_decision_logs(ses / "Record Node 121" / "experiment1") == scan.decision_logs


def test_read_plugin_ttl(tmp_path):
    ses = _session(tmp_path, "2026-12-10_17-27-41", SETTINGS_OLD)
    node = ses / "Record Node 121"
    assert read_plugin_ttl(node).tolist() == [1000, 5000, 7000]
    assert read_plugin_ttl(node, "BroadbandStream-B", line=1).tolist() == [1000, 5000]
    with pytest.raises(FileNotFoundError):
        read_plugin_ttl(ses / "Record Node 110")


def test_forced_baseline_recovers_the_plugin_log(synth):
    """A plugin that calibrated before Record: its log's z values give back its baseline, and forcing it
    reproduces its onsets, which the recording's own calibration does not."""
    inputs, _ = synth
    p = PluginParams(detect_method="Hilbert", ripple_std=3.0, time_thresh=1, smooth_ms=4, filter="Band+Notch",
                     ripple_input="SIG", block_size=256)
    truth = (0.8 * run_sim(inputs, p).baseline_mean, 1.3 * run_sim(inputs, p).baseline_sd)
    plugin = simulate(inputs.signal, inputs.fs, p, baseline=truth)
    assert plugin.calib_end == 0 and plugin.decisions[0]["time_s"] < 20   # detects from the first sample
    fit = fit_baseline_from_log(plugin.decisions, run_sim(inputs, p).feature)
    assert fit["r"] > 0.9999 and abs(fit["mean"] - truth[0]) < 1e-3 * truth[1] and abs(fit["sd"] / truth[1] - 1) < 1e-4
    again = simulate(inputs.signal, inputs.fs, p, baseline=(fit["mean"], fit["sd"]))
    c = compare_decisions(plugin.decisions, again.decisions)
    assert c["exact"] == c["n_real"] == c["n_sim"]
    own = compare_decisions(plugin.decisions, run_sim(inputs, p).decisions)
    assert own["n_only_real"] > 0                                          # recording calibration differs
    with pytest.raises(ValueError):
        simulate(inputs.signal, inputs.fs, p.with_(noise_channel="N"), noise=inputs.noise, baseline=truth)


def test_imputed_extents_stay_out_of_latency(tmp_path):
    f = tmp_path / "labels.csv"
    f.write_text("t,start,end,duration_ms,id,label\n"
                 "10.000,9.990,10.040,50,1,yes\n"         # measured extent
                 "20.000,,,40,2,yes\n"                     # online candidate: no extent
                 "30.000,,,,3,no\n")
    lab = LabelSet.from_review_csv(f, span=(0, 40))
    assert lab.extra["extent_imputed"].tolist() == [False, True, True]
    assert np.allclose([lab.start[1], lab.end[1]], [19.98, 20.02]) and np.allclose([lab.start[2], lab.end[2]], [29.975, 30.025])
    dec = [{"time_s": t, "decision": "fired", "veto": ""} for t in (10.005, 20.01, 30.0)]
    m = score(dec, lab, 0, 40).metrics
    assert (m["tp"], m["fp_confirmed"], m["n_latency_events"]) == (2, 1, 1)
    assert m["latency_start_ms_median"] == pytest.approx(15.0)
    assert m["useful_recall"] == pytest.approx(1.0)                         # of the one measured positive
    lab2 = LabelSet.from_review_csv(f, span=(0, 40), impute_ms=(30, 5))
    assert np.allclose([lab2.start[1], lab2.end[1]], [19.97, 20.005])


def test_sample_number_gaps_keep_decisions_on_the_recording_clock(synth):
    """The plugin runs on the samples it gets; a skip in sample numbers moves every later decision's
    recording time (and the accelerometer must follow the samples, not the wall clock)."""
    from dataclasses import replace as dc_replace
    inputs, _ = synth
    n = inputs.signal.size
    gap_at, gap = n // 2, 0.25                           # 0.25 s of sample numbers skipped half way
    t = inputs.t0 + np.arange(n) / inputs.fs
    t[gap_at:] += gap
    acc_t = inputs.acc_t + np.where(inputs.acc_t >= t[gap_at - 1], gap, 0.0)
    gappy = dc_replace(inputs, t=t, acc_t=acc_t)
    p = PluginParams(detect_method="Hilbert", ripple_std=3.0, time_thresh=1, smooth_ms=4, filter="Band+Notch",
                     ripple_input="SIG", mov_detect="ACC m/s2", mov_channels=("X", "Y", "Z"), block_size=256)
    plain, shifted = run_sim(inputs, p), run_sim(gappy, p)
    assert [d["sample_number"] for d in plain.decisions] == [d["sample_number"] for d in shifted.decisions]
    assert [d["decision"] for d in plain.decisions] == [d["decision"] for d in shifted.decisions]
    for a, b in zip(plain.decisions, shifted.decisions):
        assert b["time_s"] - a["time_s"] == pytest.approx(gap if a["sample_number"] >= gap_at else 0.0)
    sn = [b["recording_sample"] for b in shifted.decisions]
    assert gappy.index_of(sn).tolist() == [b["sample_number"] for b in shifted.decisions]
