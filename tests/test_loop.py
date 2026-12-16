"""The loop end to end on a synthetic recording: simulate, score, explain, rank, sweep, queue, compare."""
from __future__ import annotations

import csv

import numpy as np
import pytest

from replay import PluginParams
from replay.backtest import run, run_sim
from replay.gaps import default_probes, explain_misses, rank, veto_curve
from replay.groundtruth import LabelSet
from replay.openephys import compare_decisions, read_decision_log, stim_latency
from replay.review_queue import queue
from replay.scoring import score
from replay.sweep import Sweep, run_sweep

BASE = dict(detect_method="Hilbert", filter="Band+Notch", ripple_std=4.0, smooth_ms=4.0, block_size=256)


def test_params_from_settings_values():
    p = PluginParams.from_plugin({"detect_method": "3", "ripple_std": "4.5", "filter": "2", "notch_hz": "180, 240",
                                  "noise_mode": "Veto", "baseline": 0, "laser_host": "192.168.17.10", "time_thresh": "5"})
    assert (p.detect_method, p.ripple_std, p.filter, p.notch_hz, p.time_thresh) == ("Hilbert", 4.5, "Band+Notch", (180.0, 240.0), 5.0)
    assert p.plugin_values()["detect_method"] == 3
    with pytest.raises(ValueError):
        PluginParams(detect_method="Pulse (test)")


def test_noise_veto_takes_artefacts_not_ripples(synth):
    inputs, labels = synth
    _, plain = run(inputs, PluginParams(**BASE), labels)
    _, vet = run(inputs, PluginParams(**BASE, noise_channel="N"), labels)
    assert vet.metrics["fp_confirmed"] < plain.metrics["fp_confirmed"]
    assert vet.metrics["tp"] >= plain.metrics["tp"] - 1
    removed = {(v["veto"], v["match"]): v["n"] for v in vet.vetoes}
    assert removed.get(("noise", "fp"), 0) > 0


def test_movement_veto_blocks_the_bout(synth):
    inputs, labels = synth
    p = PluginParams(**BASE, mov_detect="ACC m/s2", mov_channels=("X", "Y", "Z"))
    sim, sc = run(inputs, p, labels)
    blocked = [d["time_s"] for d in sim.decisions if "movement" in d["veto"]]
    assert blocked and all(59.0 < t < 77.0 for t in blocked)


def test_immobility_calibration_skips_the_bout(synth):
    inputs, labels = synth
    w = inputs.window(55.0, 120.0)        # acquisition starts during movement
    fixed = run_sim(w, PluginParams(**BASE, mov_detect="ACC m/s2", mov_channels=("X", "Y", "Z")))
    imm = run_sim(w, PluginParams(**BASE, mov_detect="ACC m/s2", mov_channels=("X", "Y", "Z"), calib_on="Immobility"))
    assert imm.calib_end > fixed.calib_end           # waited for 20 s of immobility


def test_scoring_counts_and_latency():
    lab = LabelSet(t=np.array([1.0, 2.0, 3.0]), start=np.array([1.0, 2.0, 3.0]), end=np.array([1.05, 2.05, 3.05]),
                   label=np.array(["yes", "yes", "no"]), peak=np.array([1.02, 2.02, 3.02]), span=(0.0, 10.0))
    dec = [{"time_s": t, "decision": dd, "veto": v} for t, dd, v in
           [(1.01, "fired", ""), (1.03, "fired", ""), (2.5, "fired", ""), (3.01, "fired", ""), (2.01, "vetoed", "noise"),
            (0.5, "fired", "")]]
    sc = score(dec, lab, scored_from=0.8)
    m = sc.metrics
    assert (m["tp"], m["fn"], m["fp_confirmed"], m["fp_unreviewed"], m["duplicate"]) == (1, 1, 1, 1, 1)
    assert m["precision_reviewed"] == 0.5 and m["precision_lower"] == pytest.approx(1 / 3)
    assert m["latency_start_ms_median"] == pytest.approx(10.0)
    assert m["fraction_remaining_median"] == pytest.approx(0.8)
    assert sc.vetoes == [{"veto": "noise", "match": "tp", "n": 1}]


def test_review_csv_majority(tmp_path):
    for rater, labs in (("a", ["yes", "no", "yes"]), ("b", ["yes", "no", "no"]), ("c", ["no", "no", ""])):
        with open(tmp_path / f"{rater}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "t", "start", "end", "peak_t", "peak_z", "rater", "label"])
            for i, l in enumerate(labs):
                w.writerow([i, 10 + i, 10 + i - 0.01, 10 + i + 0.04, 10 + i + 0.01, 5.0, rater, l])
    lab = LabelSet.from_review_csv(sorted(tmp_path.glob("*.csv")))
    assert lab.label.tolist() == ["yes", "no", "unsure"]
    assert lab.raters == ("a", "b", "c") and not lab.exhaustive
    assert "peak_z" in lab.extra


def test_misses_and_curves(synth):
    inputs, labels = synth
    sim, sc = run(inputs, PluginParams(**(BASE | dict(ripple_std=30.0, noise_channel="N"))), labels)
    misses = explain_misses(sim, sc)
    assert misses and {m["reason"] for m in misses} <= {"below_threshold", "too_short", "refractory", "merged",
                                                          "vetoed:noise", "vetoed:movement", "vetoed:noise+movement"}
    assert any(m["reason"] == "below_threshold" for m in misses)
    curve = veto_curve(sc, "ripple_z", [0, 1e9])
    assert curve[0]["removes_tp"] == sc.metrics["tp"] and curve[1]["removes_tp"] == 0


def test_rank_puts_the_useful_change_first(synth):
    inputs, labels = synth
    base = PluginParams(**(BASE | dict(ripple_std=3.5, time_thresh=5)))   # too permissive: the artefacts get through
    rows = rank(inputs, base, labels, default_probes(base, inputs, radiatum="DEEP"))
    assert rows[0]["change"] == "(baseline)"
    top = rows[1]
    assert top["d_objective"] > 0
    assert {r["kind"] for r in rows[1:]} >= {"parameter", "feature", "system"}


def test_sweep_writes_tidy_tables(synth, tmp_path):
    inputs, labels = synth
    cfg = tmp_path / "s.toml"
    cfg.write_text('name = "synth"\n[recording]\npath = "unused"\n[labels]\nfiles = []\n'
                   '[base]\ndetect_method = "Hilbert"\nfilter = "Band+Notch"\nsmooth_ms = 4\n'
                   '[sweep]\nripple_std = [3.5, 4.5]\nnoise_channel = ["none", "N"]\n')
    out = run_sweep(Sweep.load(cfg), tmp_path / "results", inputs=inputs, labels=labels)
    runs = list(csv.DictReader(open(out / "runs.csv")))
    assert len(runs) == 4 and {"p.ripple_std", "p.noise_channel", "recall", "precision_reviewed"} <= set(runs[0])
    long = list(csv.DictReader(open(out / "metrics.csv")))
    assert {r["metric"] for r in long} >= {"tp", "latency_start_ms_median"}
    assert (out / "decisions.csv").exists() and (out / "queue.csv").exists() and (out / "sweep.json").exists()


def test_review_queue_merges_runs(synth):
    inputs, labels = synth
    keep = labels.label != "no"                       # make the artefacts unreviewed
    lab = LabelSet(labels.t[keep], labels.start[keep], labels.end[keep], labels.label[keep], labels.peak[keep], labels.span)
    s1 = run(inputs, PluginParams(**BASE), lab)[1]
    s2 = run(inputs, PluginParams(**(BASE | dict(ripple_std=3.5))), lab)[1]
    q = queue([("a", s1), ("b", s2)])
    assert q and q[0]["n_runs"] == 2


def test_decision_log_roundtrip_and_compare(synth, tmp_path):
    inputs, _ = synth
    sim = run_sim(inputs, PluginParams(**BASE, noise_channel="N"))
    path = sim.write_decisions(tmp_path / "RippleDetector104_Broadband_decisions_2026-12-15_10-00-00.csv")
    log = read_decision_log(path)
    assert len(log.rows) == len(sim.decisions)
    first = 90 * 2500        # the rerun recording's first sample number
    shifted = [dict(r, sample_number=r["sample_number"] + first) for r in log.rows]
    res = compare_decisions(shifted, sim.decisions, first)
    assert res["matched"] == res["n_real"] == res["same_decision"] == len(sim.decisions)
    res = compare_decisions(shifted[1:], sim.decisions, first)
    assert res["only_sim"] == [sim.decisions[0]["sample_number"] + first]


def test_stim_latency_pairs_next_edge():
    lat = stim_latency(np.array([1.0, 2.0, 3.0]), np.array([1.004, 2.7, 3.001]), window_s=0.5)
    assert lat[0] == pytest.approx(0.004) and np.isnan(lat[1]) and lat[2] == pytest.approx(0.001)


def test_settings_channel_indices():
    # settings.xml: ripple_input="8" (1-based index), noise_channel="0" (none)
    p = PluginParams.from_plugin({"ripple_input": "8", "noise_channel": "0"})
    assert (p.ripple_input, p.noise_channel) == ("8", None)


def test_f1_is_zero_when_nothing_is_caught():
    from replay.scoring import score
    labels = LabelSet.from_intervals([1.0, 2.0], [1.05, 2.05], span=(0.0, 3.0))
    m = score([], labels, scored_from=0.0).metrics
    assert m["recall"] == 0.0 and m["f1_reviewed"] == 0.0


def test_write_rows_takes_every_column(tmp_path):
    from replay.cli import _write_rows
    _write_rows([{"change": "(baseline)", "objective": 0.1}, {"change": "x", "objective": 0.2, "d_tp": 1}], tmp_path / "r.csv")
    assert (tmp_path / "r.csv").read_text().splitlines()[0] == "change,objective,d_tp"


def test_sweep_reloads_inputs_per_channel(synth, tmp_path, monkeypatch):
    # sweeping ripple_input must load each channel, not reuse the first grid point's data
    inputs, labels = synth
    loaded = []

    def fake_inputs(self, p):
        loaded.append(p.ripple_input)
        return inputs
    monkeypatch.setattr(Sweep, "inputs", fake_inputs)
    cfg = tmp_path / "s.toml"
    cfg.write_text('name = "synth"\n[recording]\npath = "unused"\n[labels]\nfiles = []\n'
                   '[base]\ndetect_method = "Hilbert"\nfilter = "Band+Notch"\nsmooth_ms = 4\n'
                   '[sweep]\nripple_std = [3.5, 4.5]\nripple_input = ["A", "B"]\n')
    run_sweep(Sweep.load(cfg), tmp_path / "results", labels=labels)
    assert sorted(loaded) == ["A", "B"]
