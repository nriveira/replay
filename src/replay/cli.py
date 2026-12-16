"""Command-line entry points (``uv run replay-<name> --help``)."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def _print_metrics(m: dict) -> None:
    keys = ["scored_s", "n_labelled_yes", "n_fired", "tp", "fn", "fp_confirmed", "fp_unreviewed", "duplicate", "recall",
            "precision_reviewed", "precision_lower", "fp_per_min_upper", "latency_start_ms_median",
            "fraction_remaining_median", "useful_recall"]
    for k in keys:
        v = m.get(k)
        print(f"  {k:28s} {v:.3f}" if isinstance(v, float) else f"  {k:28s} {v}")


def _write_rows(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        cols = list(dict.fromkeys(k for r in rows for k in r))   # rows may differ (gaps: the base row has no d_* deltas)
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows({k: ("" if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()} for r in rows)


def backtest_main(argv: list[str] | None = None) -> None:
    """One configuration: the sweep file's base parameters (its [sweep] table is ignored)."""
    from .backtest import run
    from .gaps import explain_misses, miss_summary, veto_curve
    from .review_queue import queue, write_queue
    from .sweep import Sweep

    ap = argparse.ArgumentParser(description=backtest_main.__doc__)
    ap.add_argument("config")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    sw = Sweep.load(a.config)
    p = sw.base_params()
    inputs, labels = sw.inputs(p), sw.label_set()
    sim, sc = run(inputs, p, labels, pre_ms=sw.scoring.get("pre_ms", 20.0), post_ms=sw.scoring.get("post_ms", 0.0))
    out = Path(a.out) / sw.name / "backtest"
    out.mkdir(parents=True, exist_ok=True)
    sim.write_decisions(out / "decisions_sim.csv")
    misses = explain_misses(sim, sc)
    _write_rows(misses, out / "misses.csv")
    _write_rows(veto_curve(sc, "noise_z", np.arange(0.5, 6.01, 0.5)) + veto_curve(sc, "acc_mean_ms2", [0.3, 0.6, 1.2, 2.4]),
                out / "veto_curves.csv")
    (out / "metrics.json").write_text(json.dumps(sc.metrics, indent=1, default=str))
    write_queue(queue([("base", sc)]), out / "queue.csv")
    print(f"{sw.name}: {p.detect_method}, labels {labels.counts()} ({'exhaustive' if labels.exhaustive else 'candidate review'})")
    _print_metrics(sc.metrics)
    print("  misses:", miss_summary(misses))
    print("  latency parts (ms):", {k: round(v, 2) for k, v in sim.delays_ms.items()})
    print(f"written to {out}")


def sweep_main(argv: list[str] | None = None) -> None:
    from .sweep import Sweep, run_sweep

    ap = argparse.ArgumentParser(description="Backtest every point of a sweep file's grid.")
    ap.add_argument("config")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    print(run_sweep(Sweep.load(a.config), a.out))


def gaps_main(argv: list[str] | None = None) -> None:
    """Rank one-at-a-time changes (plugin parameters and prototype features) by the gain they bring."""
    from .gaps import default_probes, rank
    from .sweep import Sweep

    ap = argparse.ArgumentParser(description=gaps_main.__doc__)
    ap.add_argument("config")
    ap.add_argument("--radiatum", help="channel for the sharp-wave prototype (must be in recording.extra_channels)")
    ap.add_argument("--neighbours", nargs="*", default=[], help="channels for the coincidence prototype")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    sw = Sweep.load(a.config)
    p = sw.base_params()
    inputs, labels = sw.inputs(p), sw.label_set()
    rows = rank(inputs, p, labels, default_probes(p, inputs, a.radiatum, tuple(a.neighbours)))
    out = Path(a.out) / sw.name / "gaps"
    out.mkdir(parents=True, exist_ok=True)
    _write_rows(rows, out / "ranking.csv")
    for r in rows:
        print(f"  {r['change']:34s} {r['kind']:9s} F1 {r['objective']:.3f} ({r['d_objective']:+.3f})  "
              f"recall {r['recall']:.2f} precision {r['precision_reviewed']:.2f} latency {r['latency_start_ms_median']:.1f} ms")
    print(f"written to {out / 'ranking.csv'}")


def rerun_main(argv: list[str] | None = None) -> None:
    """Play a recording through Open Ephys with the sweep file's base parameters (GUI must be running)."""
    from .openephys import OpenEphysAPI, rerun
    from .sweep import Sweep

    ap = argparse.ArgumentParser(description=rerun_main.__doc__)
    ap.add_argument("config")
    ap.add_argument("--chain", help="signal chain XML saved from the GUI (File Reader -> Ripple Detector -> Record Node)")
    ap.add_argument("--record-to", required=True, help="parent folder for the rerun recordings")
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--stream-index", type=int, default=0)
    ap.add_argument("--port", type=int, default=37497)
    a = ap.parse_args(argv)
    sw = Sweep.load(a.config)
    from .versus import load_manifest
    man = load_manifest(sw.root, sw.recording)
    chans = {k: man["plugin_values"][k] for k in ("ripple_input", "noise_channel", "mov_channels")} if man else None
    res = rerun(OpenEphysAPI(port=a.port), sw.base_params(), a.record_to, a.seconds, a.chain, a.stream_index, sw.name, chans)
    print(json.dumps(res, indent=1, default=str))


def compare_main(argv: list[str] | None = None) -> None:
    """Fidelity check: what the plugin did (its decision log, or its TTL output for builds without a log)
    against the simulation on the same samples. Works on a rerun and on the original recording."""
    from .backtest import run_sim
    from .data import Inputs
    from .openephys import compare_decisions, find_decision_logs, fit_baseline_from_log, read_decision_log, read_plugin_ttl
    from .sweep import Sweep

    ap = argparse.ArgumentParser(description=compare_main.__doc__)
    ap.add_argument("config", help="the sweep file whose base parameters the plugin ran with")
    ap.add_argument("recording", nargs="?", help="Record Node folder (default: the config's recording)")
    ap.add_argument("--log", help="decision log CSV (default: the newest in the session folder)")
    ap.add_argument("--ttl", action="store_true", help="compare fired onsets with the plugin's TTL rising edges "
                    "(plugin builds without a decision log); the TTL comes a block or so after the onset")
    ap.add_argument("--ttl-line", type=int, help="keep one TTL line (1-based)")
    ap.add_argument("--baseline-from-log", action="store_true",
                    help="back the plugin's baseline out of the log's ripple_z and force it (the plugin calibrated "
                         "before Record was pressed); fidelity only")
    ap.add_argument("--tol-samples", type=int, default=0)
    ap.add_argument("--out", help="write the result as JSON here")
    a = ap.parse_args(argv)
    sw = Sweep.load(a.config)
    p = sw.base_params()
    r = sw.recording
    rec = Path(a.recording).resolve() if a.recording else r["path"]
    inputs = Inputs.from_recording(rec, p, stream=r.get("stream"), acc_stream=r.get("acc_stream"),
                                   t_range=tuple(r["t_range"]) if "t_range" in r else None)
    sim = run_sim(inputs, p)
    lo = int(round(inputs.t0 * inputs.fs))
    hi = int(round(float(inputs.times(inputs.signal.size - 1)) * inputs.fs))
    on_rec = lambda ds, key="recording_sample": [dict(d, sample_number=d[key]) for d in ds]   # GLANCE: sample_number / fs
    res: dict = {"config": a.config, "recording": inputs.source, "first_sample": lo, "gaps": inputs.t is not None,
                 "sim_baseline": {"mean": sim.baseline_mean, "sd": sim.baseline_sd}, "calib_end_s": sim.calib_elapsed_s}
    if a.ttl:
        ttl = read_plugin_ttl(Path(inputs.source), r.get("stream"), a.ttl_line)
        ttl = ttl[(ttl >= lo) & (ttl <= hi)]
        from .versus import pair
        fired = np.array([d["recording_sample"] for d in sim.decisions if d["decision"] == "fired"], np.int64)
        cal = int(round(float(inputs.times(min(sim.calib_end, inputs.signal.size - 1))) * inputs.fs))
        ttl = ttl[ttl >= cal]
        # the TTL's sample is not the onset's in every build: pair them both ways, at several tolerances
        res["ttl"] = {f"within_{ms:g}ms": pair(ttl / inputs.fs, fired / inputs.fs, ms / 1000) for ms in (0.1, 1, 2, 10)}
    else:
        log = Path(a.log) if a.log else (find_decision_logs(inputs.source) or [None])[-1]
        if log is None:
            raise SystemExit("no decision log found in the session folder; give --log, or --ttl for older plugin builds")
        real = [d for d in read_decision_log(log).rows if lo <= d["sample_number"] <= hi]
        res["log"] = str(log)
        res["recorded_calibration"] = compare_decisions(real, on_rec(sim.decisions), 0, a.tol_samples)
        if a.baseline_from_log:
            idx = inputs.index_of([d["sample_number"] for d in real])
            fit = fit_baseline_from_log([dict(d, sample_number=int(i)) for d, i in zip(real, idx) if i >= 0], sim.feature)
            res["plugin_baseline_from_log"] = fit
            sim2 = run_sim(inputs, p, baseline=(fit["mean"], fit["sd"]), noise_baseline=sim.noise_baseline)
            res["forced_baseline"] = compare_decisions(real, on_rec(sim2.decisions), 0, a.tol_samples)
    txt = json.dumps(res, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


def init_main(argv: list[str] | None = None) -> None:
    """Read a session folder (settings.xml, structure.oebin, decision logs, TTL) and write the sweep
    file that reproduces the closed loop as it ran: Record Node, streams, channel names, block size."""
    from .session import scan_session

    ap = argparse.ArgumentParser(description=init_main.__doc__)
    ap.add_argument("session", help="session folder (or a Record Node in it); relative to the ephys-core data root "
                    "unless absolute")
    ap.add_argument("--name", help="sweep name (default: from the session folder)")
    ap.add_argument("--labels", nargs="*", default=[], help="label CSVs, as the config should name them (relative "
                    "to the config file)")
    ap.add_argument("--stream", help="the plugin's detection stream, when it detected on more than one")
    ap.add_argument("--extra-channels", nargs="*", default=[])
    ap.add_argument("--out", help="write the config here (default: print it)")
    a = ap.parse_args(argv)
    path, root = Path(a.session), None
    try:
        from ephys_core import paths
        root = paths.data_root(check=False) if hasattr(paths, "data_root") else None
        if not path.is_absolute():
            path = paths.data(str(path))
    except Exception:          # no data root configured: take the path as given
        root = None
    scan = scan_session(path)
    rec = scan.recommend(a.stream)
    stamp = scan.path.name.replace("-", "")[:13]                       # 2026-12-10_17-27-41 -> 20261210_1727
    animal = scan.path.parents[1].name if len(scan.path.parents) > 1 else ""
    name = a.name or "_".join(x for x in (animal.lower(), stamp, "as_run") if x)
    toml = scan.config_toml(name, rec, a.labels, root, a.extra_channels)
    print(scan.summary(rec))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(toml)
        print(f"written to {a.out}")
    else:
        print()
        print(toml)


def export_main(argv: list[str] | None = None) -> None:
    """Write a replay export: one stream with the plugin's channels (and the accelerometer, held at the
    detection rate) that the Open Ephys File Reader plays back through the real plugin, plus a manifest
    of the original clock and a sweep file on the export."""
    from .export import export_for_file_reader
    from .sweep import Sweep

    ap = argparse.ArgumentParser(description=export_main.__doc__)
    ap.add_argument("config", help="sweep file of the session (e.g. from replay-init)")
    ap.add_argument("out", help="folder to write the export into")
    ap.add_argument("--name", help="name of the export's sweep (default: <config name>_export)")
    a = ap.parse_args(argv)
    sw = Sweep.load(a.config)
    p = sw.base_params()
    inputs = sw.inputs(p)
    if p.ripple_input is not None and p.ripple_input.isdigit():
        raise SystemExit("give ripple_input as a channel name in [base] (replay-init writes it)")
    out = Path(a.out)
    labels = [str(Path(f) if Path(f).is_absolute() else (sw.root / f).resolve()) for f in sw.labels.get("files", [])]
    man = export_for_file_reader(inputs, p, out, a.name or f"{sw.name}_export", labels)
    print(f"{man['n_samples']} samples x {len(man['channels'])} channels ({', '.join(man['channels'])}) -> {man['recording']}")
    print(f"plugin channels: ripple_input {man['plugin_values']['ripple_input']}, noise_channel "
          f"{man['plugin_values']['noise_channel']}, mov_channels '{man['plugin_values']['mov_channels']}'")
    print("next: File Reader on that structure.oebin -> Ripple Detector -> Record Node; save the chain; then\n"
          f"  replay-rerun {out / ((a.name or sw.name + '_export') + '.toml')} --chain chain.xml --record-to <folder> "
          f"--seconds {man['n_samples'] / man['fs'] + 5:.0f}")


def versus_main(argv: list[str] | None = None) -> None:
    """Score the plugin as it ran, a rerun through Open Ephys, and the simulation side by side, on the
    same labels, span and matching rules, and say how far they agree onset by onset."""
    from .backtest import run_sim
    from .export import playback_times
    from .sweep import Sweep
    from .versus import load_manifest, onsets_from, versus

    ap = argparse.ArgumentParser(description=versus_main.__doc__)
    ap.add_argument("config", help="sweep file (the session's, or a replay export's)")
    ap.add_argument("--plugin", help="the original session: decision log CSV, or session / Record Node folder "
                    "(log, else the plugin's TTL)")
    ap.add_argument("--rerun", help="the rerun: decision log CSV, or its recording folder")
    ap.add_argument("--rerun-offset", default="auto", help="sample number of the rerun's first playback sample "
                    "('auto': the export's first sample when the rerun's numbers start there, else 0)")
    ap.add_argument("--ttl-line", type=int)
    ap.add_argument("--tol-ms", type=float, default=2.0)
    ap.add_argument("--out", help="write the result as JSON here")
    a = ap.parse_args(argv)
    sw = Sweep.load(a.config)
    p = sw.base_params()
    inputs, labels = sw.inputs(p), sw.label_set()
    man = load_manifest(sw.root, sw.recording)
    sim = run_sim(inputs, p)
    fired = [d for d in sim.decisions if d["decision"] == "fired"]
    if man:
        sim_t = playback_times(man, np.array([d["sample_number"] for d in fired]))
        t_from = float(playback_times(man, np.array([sim.calib_end]))[0])
        t_to = float(playback_times(man, np.array([inputs.signal.size - 1]))[0])
    else:
        sim_t = np.array([d["time_s"] for d in fired])
        t_from, t_to = sim.scored_span_s[0], float(inputs.times(inputs.signal.size - 1))
    sources, read = {"simulation": sim_t}, {"simulation": f"{len(sim_t)} fired"}
    stream = sw.recording.get("stream")
    if a.plugin:
        s_, what = onsets_from(a.plugin, inputs.fs, stream, a.ttl_line)
        sources["plugin"], read["plugin"] = s_ / inputs.fs, what
    if a.rerun:
        s_, what = onsets_from(a.rerun, inputs.fs, None, a.ttl_line)
        if man is None:
            raise SystemExit("--rerun needs the replay export's sweep file (its manifest maps playback samples back)")
        off = a.rerun_offset
        off = (man["first_sample"] if s_.size and s_.min() >= man["first_sample"] else 0) if off == "auto" else int(off)
        sources["rerun"], read["rerun"] = playback_times(man, s_ - off), f"{what}, offset {off}"
    res = versus(sources, labels, t_from, t_to, sw.scoring.get("pre_ms", 20.0), sw.scoring.get("post_ms", 0.0), a.tol_ms)
    res["read"] = read
    keys = ["n_fired", "tp", "fn", "fp_confirmed", "fp_unreviewed", "recall", "precision_reviewed", "precision_lower",
            "f1_reviewed", "fp_per_min_upper", "latency_start_ms_median", "n_latency_events"]
    print(f"scored {t_from:.1f}-{t_to:.1f} s; labels {labels.counts()}")
    print(f"  {'':28s}" + "".join(f"{n:>14s}" for n in sources))
    for k in keys:
        vals = [res["metrics"][n].get(k) for n in sources]
        print(f"  {k:28s}" + "".join(f"{v:14.3f}" if isinstance(v, float) else f"{v!s:>14s}" for v in vals))
    for k, v in res["agreement"].items():
        print(f"  {k}: paired {v['paired']} within {a.tol_ms:g} ms, only first {v['only_a']}, only second {v['only_b']}, "
              f"median shift {v['shift_ms_median']:.2f} ms")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))


def designs_main(argv: list[str] | None = None) -> None:
    """Score a grid of detector designs (filter family, feature, window, decision hop) on the config's
    recording and labels, with each design's cost and where it can run (pc / fpga / offline). The grid
    is the config's [designs] table: base values, [designs.grid] axes, [designs.budget]."""
    import datetime as dt

    from .backtest import run_sim
    from .designs import Budget, Design, grid, run_designs
    from .sweep import Sweep

    ap = argparse.ArgumentParser(description=designs_main.__doc__)
    ap.add_argument("config")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-plugin", action="store_true", help="leave out the plugin simulation's reference row")
    a = ap.parse_args(argv)
    sw = Sweep.load(a.config)
    import tomllib
    cfg = tomllib.loads(Path(a.config).read_text()).get("designs", {})
    base_kw = {k: v for k, v in cfg.items() if k not in ("grid", "budget")}
    base = Design().with_(**base_kw)
    designs = grid(base, cfg.get("grid", {}))
    budget = Budget(**cfg.get("budget", {}))
    p = sw.base_params()
    inputs, labels = sw.inputs(p), sw.label_set()
    ref = []
    if not a.no_plugin:
        sim = run_sim(inputs, p)
        ref.append({"label": f"plugin as configured ({p.detect_method}, block {p.block_size})", "decisions": sim.decisions,
                    "calib_end_s": sim.scored_span_s[0], "platform": "pc"})
    rows = run_designs(inputs, designs, labels, budget, sw.scoring.get("pre_ms", 20.0), sw.scoring.get("post_ms", 0.0), ref)
    out = Path(a.out) / sw.name / "designs" / dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    _write_rows(rows, out / "runs.csv")
    with open(out / "metrics.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "metric", "value"])
        for r in rows:
            for k, v in r.items():
                if k != "run" and not k.startswith("d."):
                    w.writerow([r["run"], k, "" if isinstance(v, float) and math.isnan(v) else v])
    for r in sorted(rows, key=lambda r: -(r.get("f1_reviewed") if r.get("f1_reviewed") == r.get("f1_reviewed") else -1)):
        lat = r.get("latency_start_ms_median", math.nan)
        print(f"  {r.get('platform', ''):8s} F1 {r.get('f1_reviewed', math.nan):.3f} recall {r['recall']:.2f} "
              f"prec {r['precision_reviewed']:.2f} unrev {r['fp_unreviewed']:5d} lat {lat:6.1f} ms  {r['d.label']}")
    print(f"written to {out}")


def filters_main(argv: list[str] | None = None) -> None:
    """Quantify filter parameters: one change at a time from the [filters] reference design (family and
    order, band edges), each across thresholds, against the reference with block-bootstrap intervals."""
    import datetime as dt
    import tomllib

    from .designs import Design
    from .filterstudy import study
    from .sweep import Sweep

    ap = argparse.ArgumentParser(description=filters_main.__doc__)
    ap.add_argument("config")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)
    sw = Sweep.load(a.config)
    cfg = tomllib.loads(Path(a.config).read_text())["filters"]
    base = Design().with_(**cfg.get("reference", {}))
    inputs, labels = sw.inputs(sw.base_params()), sw.label_set()
    summary, curves = study(inputs, labels, base, cfg["oat"], cfg["thresholds"], cfg.get("interactions", []),
                            sw.scoring.get("pre_ms", 20.0), sw.scoring.get("post_ms", 0.0), cfg.get("block_s", 60.0),
                            a.n_boot, progress=lambda m: print("  ", m, flush=True), rate_per_min=cfg.get("rate_per_min"))
    out = Path(a.out) / sw.name / "filters" / dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    _write_rows(summary, out / "summary.csv")
    _write_rows(curves, out / "curves.csv")
    for r in summary:
        print(f"  {r['change']:28s} recall@rate {r['at_ref_rate_recall']:.2f} ({r['d_recall_at_ref_rate']:+.3f} "
              f"[{r['d_recall_ci_lo']:+.3f}, {r['d_recall_ci_hi']:+.3f}]) prec {r['at_ref_rate_precision']:.2f} "
              f"latency {r['at_ref_rate_latency_ms']:.1f} ms @{r['at_ref_rate_onset_sd']:.2f} SD | best F1 {r['f1']:.3f} "
              f"({r['d_f1']:+.3f}) | filter delay {r['delay_filter_ms']:.1f} ms")
    print(f"written to {out}")


def sessions_main(argv: list[str] | None = None) -> None:
    """Every recording session of an animal, its pipeline stage (recorded, video, decision log, analyzed,
    review page, labeled, backtested) read from the drive, and what the animal was doing (editable)."""
    import webbrowser

    from .dashboard import Dashboard

    repo = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=sessions_main.__doc__)
    ap.add_argument("animal", help="the animal's folder (e.g. U1); relative to the ephys-core data root unless absolute")
    ap.add_argument("--meta", default=str(repo / "metadata" / "sessions.toml"), help="behavioural context file")
    ap.add_argument("--analysis", help="analysis folder (default: <animal>/_analysis)")
    ap.add_argument("--results", default=str(repo / "results"), help="replay results folder (sweeps, designs)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--html", help="write a static page here instead of serving")
    ap.add_argument("--json", action="store_true", help="print the scan as JSON and exit")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.animal)
    if not root.is_absolute() and not root.exists():
        from ephys_core import paths
        root = paths.data(a.animal)
    dash = Dashboard(root, Path(a.meta), Path(a.analysis) if a.analysis else None,
                     sorted((repo / "configs").glob("*.toml")), sorted((repo / "labels").glob("*_labels*.csv")),
                     [Path(a.results)])
    if a.json:
        from dataclasses import asdict
        ss = dash.sessions()
        pf = dash.performance(ss)
        print(json.dumps([{**s.to_dict(), "performance": asdict(pf[s.key])} for s in ss], indent=1))
        return
    if a.html:
        Path(a.html).write_text(dash.page(live=False))
        print(f"written to {a.html}")
        return
    srv = dash.serve(a.port)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"{root.name} sessions at {url} (Ctrl-C to stop); context saved to {a.meta}")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def tune_main(argv: list[str] | None = None) -> None:
    """Search the plugin's own parameters ([tune] of the sweep file) for the best configuration at a
    target trigger rate, profile every parameter around it, and compare it with the start, named
    configurations and candidate movement gates."""
    import datetime as dt
    import tomllib

    from .sweep import Sweep
    from .tune import describe, tune, write

    ap = argparse.ArgumentParser(description=tune_main.__doc__)
    ap.add_argument("config")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--rounds", type=int)
    a = ap.parse_args(argv)
    sw = Sweep.load(a.config)
    cfg = tomllib.loads(Path(a.config).read_text())["tune"]
    base = sw.base_params()
    start = base.with_(**cfg.get("start", {}))
    inputs, labels = sw.inputs(start), sw.label_set()
    compare_with = {name: start.with_(**over) for name, over in cfg.get("compare", {}).items()}
    out = tune(inputs, labels, start, rate_per_min=cfg["rate_per_min"],
               scored_from=float(inputs.t0) + float(cfg.get("scored_from_s", 120.0)),
               latency_max_ms=cfg.get("latency_max_ms"), names=cfg.get("params"), space=cfg.get("space"),
               rounds=a.rounds or cfg.get("rounds", 3), min_gain=cfg.get("min_gain", 0.005), gates=cfg.get("gates", []),
               compare_with=compare_with, block_s=cfg.get("block_s", 60.0), n_boot=a.n_boot,
               pre_ms=sw.scoring.get("pre_ms", 20.0), post_ms=sw.scoring.get("post_ms", 0.0),
               progress=lambda m: print("  ", m, flush=True))
    folder = Path(a.out) / sw.name / "tune" / dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    write(out, folder)
    print(f"\noptimum at {cfg['rate_per_min']} false-or-unreviewed triggers / min: {describe(out['best_params'], start)}")
    print(f"  Onset Std Dev {out['best_params'].ripple_std:g}")
    for r in out["compare"]:
        print(f"  {r['name']:40s} recall {r['recall']:.3f} ({r['d_recall']:+.3f} [{r['d_recall_ci_lo']:+.3f}, "
              f"{r['d_recall_ci_hi']:+.3f}]) precision {r['precision_reviewed']:.3f} latency {r['latency_ms']:.1f} ms")
    print(f"written to {folder}")
