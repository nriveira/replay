"""replay.catalog / replay.dashboard on a synthetic animal folder (no recordings, only the files the scan reads)."""
from __future__ import annotations

import json
import threading
import urllib.request

from replay.catalog import load_metadata, scan, update_metadata
from replay.dashboard import Dashboard


def _session(root, day, name, minutes, video=True, log=False):
    sess = root / f"{day}RecordWVideo" / name
    rec = sess / "Record Node 121" / "experiment1" / "recording1"
    cont = rec / "continuous" / "GLANCE_Neuro-100.BroadbandStream-B"
    cont.mkdir(parents=True)
    (rec / "structure.oebin").write_text(json.dumps({"continuous": [
        {"folder_name": "GLANCE_Neuro-100.BroadbandStream-B/", "sample_rate": 1000.0, "num_channels": 2}]}))
    (cont / "continuous.dat").write_bytes(b"\0" * int(minutes * 60 * 1000 * 2 * 2))
    (sess / "Record Node 121" / "settings.xml").write_text("<SETTINGS/>")
    if video:
        hm = name[11:13] + name[14:16]
        stem = f"ExperimentVideo_{name[:10]}_{hm}"
        (sess.parent / f"{stem}.mjpeg").write_bytes(b"x" * 10)
        (sess.parent / f"{stem}_timestamps.csv").write_text("t\n" + "0\n" * 500)
    if log:
        (sess / "RippleDetector134_BroadbandStream-B_decisions_x.csv").write_text("a\n1\n2\n")
        (sess / "._RippleDetector134_BroadbandStream-B_decisions_x.csv").write_text("junk")   # AppleDouble
    return sess


def _labels(path, labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("id,t,rater,label\n" + "".join(f"{i},{i},,{l}\n" for i, l in enumerate(labels)))


def animal(tmp_path):
    root = tmp_path / "U9"
    _session(root, "20261201", "2026-12-01_10-00-00", 1, video=False)
    _session(root, "20261210", "2026-12-10_17-27-41", 2)
    _session(root, "20261215", "2026-12-15_12-27-56", 1, log=True)
    _session(root, "20261215", "2026-12-15_12-53-09", 1, log=True)
    ana = root / "_analysis"
    # single-session day: key is the day
    (ana / "20261210" / "swr" / "review").mkdir(parents=True)
    (ana / "20261210" / "swr" / "candidates.csv").write_text("t\n1\n2\n3\n")
    (ana / "20261210" / "swr" / "review" / "index.html").write_text("<p>review</p>")
    (ana / "20261210" / "laminar").mkdir()
    _labels(ana / "20261210" / "swr" / "labels" / "U9_20261210_swr_v1_labels.csv", ["yes", "no", "unsure"])
    # multi-session day: key is day_HHMM
    (ana / "20261215_1227" / "swr").mkdir(parents=True)
    (ana / "20261215_1227" / "swr" / "candidates.csv").write_text("t\n1\n")
    _labels(ana / "20261215_1227" / "swr" / "labels" / "U9_20261215_1227_swr_v1_labels.csv", ["yes", ""])
    _labels(ana / "20261215_1253" / "swr" / "labels_proxy" / "proxy_labels.csv", ["yes"])
    (ana / "20261215_1253" / "swr" / "candidates.csv").write_text("t\n1\n")
    (ana / "20261215" / "replay" / "results" / "u1_20261215_1253_as_run").mkdir(parents=True)
    (ana / "20261215" / "replay" / "results" / "fidelity_1253.json").write_text("{}")
    return root


def test_stages(tmp_path):
    root = animal(tmp_path)
    s = {x.folder.split("/")[-1]: x for x in scan(root)}
    assert list(s) == ["2026-12-01_10-00-00", "2026-12-10_17-27-41", "2026-12-15_12-27-56", "2026-12-15_12-53-09"]

    a = s["2026-12-01_10-00-00"]
    assert a.stage == "recorded" and a.analysis_key == ""
    assert a.stages["recorded"].summary.startswith("1.0 min")
    assert a.stages["video"].state == "missing"

    b = s["2026-12-10_17-27-41"]
    assert b.analysis_key == "20261210" and b.stage == "labeled"
    assert b.stages["video"].state == "done" and "500 frames" in b.stages["video"].summary
    assert b.stages["decision log"].state == "missing"
    assert "3 offline SWR candidates" in b.stages["analyzed"].summary and "laminar" in b.stages["analyzed"].summary
    assert "1 yes / 1 no / 1 unsure" in b.stages["labeled"].summary

    c = s["2026-12-15_12-27-56"]
    assert c.analysis_key == "20261215_1227"
    assert c.stages["labeled"].state == "partial" and "1 of 2 labeled" in c.stages["labeled"].summary
    assert c.stages["decision log"].summary.startswith("1 log ")          # the ._ file is not counted
    assert c.stages["backtested"].state == "missing"                    # results for 1253 do not count here
    assert c.stage == "labeled (partial)"

    d = s["2026-12-15_12-53-09"]
    assert d.stages["labeled"].state == "missing" and "proxy" in d.stages["labeled"].summary
    assert d.stages["backtested"].state == "done" and "1 replay runs, 1 result files" in d.stages["backtested"].summary
    assert d.stage == "backtested"


def test_metadata_round_trip(tmp_path):
    meta = tmp_path / "m" / "sessions.toml"
    assert load_metadata(meta) == {}
    update_metadata(meta, "U9/2026-12-10_17-27-41", "open field", "1 m", 'he said "big"\nok')
    update_metadata(meta, "U9/2026-12-01_10-00-00", "sleep box")
    m = load_metadata(meta)
    assert m["U9/2026-12-10_17-27-41"] == {"context": "open field", "arena": "1 m", "notes": 'he said "big"\nok',
                                            "confirmed": True}
    assert m["U9/2026-12-01_10-00-00"]["context"] == "sleep box"
    root = animal(tmp_path)
    s = {x.key: x for x in scan(root, m)}
    assert s["U9/2026-12-10_17-27-41"].context == "open field" and s["U9/2026-12-10_17-27-41"].confirmed


def test_server(tmp_path):
    root = animal(tmp_path)
    meta = tmp_path / "sessions.toml"
    dash = Dashboard(root, meta)
    srv = dash.serve(port=0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{port}"
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "2026-12-15" in page and "labeled (partial)" in page
        assert "/files/_analysis/20261210/swr/review/index.html" in page
        assert urllib.request.urlopen(base + "/files/_analysis/20261210/swr/review/index.html").read() == b"<p>review</p>"
        try:
            urllib.request.urlopen(base + "/files/../sessions.toml")
            raise AssertionError("served a file outside the animal folder")
        except urllib.error.HTTPError as e:
            assert e.code == 404
        req = urllib.request.Request(base + "/api/context", method="POST", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"key": "U9/2026-12-10_17-27-41", "context": "linear track"}).encode())
        assert json.loads(urllib.request.urlopen(req).read())["context"] == "linear track"
        assert load_metadata(meta)["U9/2026-12-10_17-27-41"]["context"] == "linear track"
        bad = urllib.request.Request(base + "/api/context", method="POST", data=json.dumps({"key": "nope"}).encode())
        try:
            urllib.request.urlopen(bad)
            raise AssertionError("accepted an unknown session")
        except urllib.error.HTTPError as e:
            assert e.code == 400
        sessions = json.loads(urllib.request.urlopen(base + "/api/sessions").read())
        assert sessions[1]["context"] == "linear track" and sessions[1]["stage"] == "labeled"
    finally:
        srv.shutdown()
    static = dash.page(live=False)
    assert "file://" in static and "<button" not in static


def test_gaps(tmp_path):
    root = animal(tmp_path)
    ana = root / "_analysis"
    (ana / "20261215" / "replay" / "results" / "u1_20261215_1227_x").mkdir(parents=True)
    c = {x.folder.split("/")[-1]: x for x in scan(root)}["2026-12-15_12-27-56"]
    assert c.stage == "backtested" and c.gaps == ["review page", "labeled"]


def _perf_fixture(root):
    ana = root / "_analysis"
    swr = ana / "20261210" / "swr"
    (swr / "evaluation.json").write_text(json.dumps({"n_yes": 73, "n_no": 447, "note": "candidate review", "detectors": [
        {"extent": "detector", "detector": "offline swr_laminar (kept)", "n_events_total": 146, "precision": 0.189, "recall": 0.342, "F1": 0.244},
        {"extent": "detector", "detector": "online Ripple Detector", "n_events_total": 1527, "precision": 0.132, "recall": 0.712, "F1": 0.223},
        {"extent": "detector", "detector": "EKL Kay", "n_events_total": 1070, "precision": 0.109, "recall": 0.274, "F1": 0.156},
        {"extent": "hilbert", "detector": "online Ripple Detector", "precision": 0.12, "recall": 0.57, "F1": 0.2}]}))
    (swr / "causal").mkdir()
    (swr / "causal" / "results.json").write_text(json.dumps({"best": {"bandpass + Hilbert power": {
        "threshold_sd": 2, "events": 1214, "per_min": 105.1, "precision": 0.476, "recall": 0.405, "F1": 0.438,
        "unlabelled_events": 1149}}}))
    (swr / "review" / "browse.html").write_text("<p>browse</p>")
    # a drive sweep file scored on proxy labels, and a repo one on hand labels, both on the 1210 session
    cfg = ana / "20261210" / "replay" / "configs"
    cfg.mkdir(parents=True)
    (cfg / "a.toml").write_text('name = "u9_proxy"\n[recording]\npath = "/x/U9/20261210RecordWVideo/2026-12-10_17-27-41/Record Node 121"\n'
                                '[labels]\nfiles = ["../labels/U9_offline_proxy_labels.csv"]\n')
    bt = ana / "20261210" / "replay" / "results" / "u9_proxy" / "backtest"
    bt.mkdir(parents=True)
    (bt / "metrics.json").write_text(json.dumps({"recall": 0.5, "precision_reviewed": 0.5, "n_fired": 10,
                                                 "fp_unreviewed": 3, "fp_per_min_upper": 2.0}))
    repo = root.parent / "repo"
    (repo / "configs").mkdir(parents=True)
    rc = repo / "configs" / "hand.toml"
    rc.write_text('name = "u9_designs"\n[recording]\npath = "U9/20261210RecordWVideo/2026-12-10_17-27-41/Record Node 110"\n'
                  '[labels]\nfiles = ["../labels/20261210_swr_v1_labels.csv"]\n')
    runs = repo / "results" / "u9_designs" / "designs" / "2026-12-15_120000"
    runs.mkdir(parents=True)
    with open(runs / "runs.csv", "w") as fh:
        fh.write("run,d.label,platform,recall,precision_reviewed,f1_reviewed,n_fired,fp_per_min_upper,fp_unreviewed,latency_start_ms_median\n"
                 "d0,iir 2 | rms,fpga,0.30,0.20,0.24,100,8.0,50,12.0\n"
                 "d1,iir 4 | rms,pc,0.90,0.10,0.18,900,60.0,800,20.0\n"      # above the rate budget: not shown
                 "d2,fir 101 | env,pc,0.10,0.30,0.15,40,3.0,20,25.0\n")
    return repo, rc


def test_performance(tmp_path):
    root = animal(tmp_path)
    repo, rc = _perf_fixture(root)
    dash = Dashboard(root, tmp_path / "m.toml", repo_configs=[rc], results_dirs=[repo / "results"])
    ss = dash.sessions()
    pf = dash.performance(ss)
    p = pf["U9/2026-12-10_17-27-41"]
    assert p.plugin.name == "online Ripple Detector" and p.plugin.recall == 0.712
    assert p.best(online=True).name == "bandpass + Hilbert power"
    assert p.best(online=False).name == "offline swr_laminar (kept)"
    assert sum(d.kind == "plugin" for d in p.detectors) == 1      # the second extent's rows are dropped
    names = [(d.name, d.kind, d.labels) for d in p.detectors]
    assert ("u9_proxy", "simulation", "proxy") in names
    designs = [d for d in p.detectors if d.kind == "design"]
    assert [d.name for d in designs] == ["iir 2 | rms [fpga]", "fir 101 | env [pc]"]     # by recall, within budget
    assert p.links["browse ripples"].endswith("review/browse.html")
    assert pf["U9/2026-12-01_10-00-00"].detectors == []
    page = dash.page()
    assert "plugin as run: P <b>0.13</b> · R <b>0.71</b>" in page
    assert '/files/_analysis/20261210/swr/review/browse.html' in page and "view ripples" in page
    assert "not scored yet" in page


def test_day_folder_owner(tmp_path):
    """A day folder made when the day had one recording keeps belonging to it after more recordings that day."""
    root = tmp_path / "U9"
    for name in ("2026-12-16_10-08-33", "2026-12-16_11-51-00", "2026-12-16_12-10-00"):
        _session(root, "20261216", name, 1)
    day = root / "_analysis" / "20261216"
    (day / "swr").mkdir(parents=True)
    (day / "swr" / "candidates.csv").write_text("t\n1\n")
    (day / "README.md").write_text("Recording 2026-12-16_10-08-33, 9.5 min")
    (day / "replay" / "results" / "u9_20261216_tune").mkdir(parents=True)
    s = {x.folder.split("/")[-1]: x for x in scan(root)}
    assert s["2026-12-16_10-08-33"].analysis_key == "20261216"
    assert s["2026-12-16_10-08-33"].stages["backtested"].state == "done"
    for later in ("2026-12-16_11-51-00", "2026-12-16_12-10-00"):
        assert s[later].analysis_key == "" and s[later].stage == "recorded"
        assert s[later].stages["backtested"].state == "missing"
