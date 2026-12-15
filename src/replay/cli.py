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
    res = rerun(OpenEphysAPI(port=a.port), sw.base_params(), a.record_to, a.seconds, a.chain, a.stream_index, sw.name)
    print(json.dumps(res, indent=1, default=str))


def compare_main(argv: list[str] | None = None) -> None:
    """Fidelity check: what the plugin did (its decision log, or its TTL output for builds without a log)
    against the simulation on the same samples. Works on a rerun and on the original recording."""
    from .backtest import run_sim
    from .data import Inputs
    from .openephys import compare_decisions, find_decision_logs, fit_baseline_from_log, read_decision_log, read_plugin_ttl
    from .plugin_sim import simulate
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
    first = int(round(inputs.t0 * inputs.fs))     # GLANCE / File Reader: t = sample_number / fs
    sim = run_sim(inputs, p)
    res: dict = {"config": a.config, "recording": inputs.source, "first_sample": first,
                 "sim_baseline": {"mean": sim.baseline_mean, "sd": sim.baseline_sd}, "calib_end_s": sim.calib_elapsed_s}
    if a.ttl:
        ttl = read_plugin_ttl(Path(inputs.source), r.get("stream"), a.ttl_line)
        ttl = ttl[(ttl >= first) & (ttl < first + inputs.signal.size)]
        fired = [d for d in sim.decisions if d["decision"] == "fired"]
        tol = a.tol_samples or int(0.05 * inputs.fs)
        rows = [{"sample_number": int(s), "decision": "fired", "veto": ""} for s in ttl]
        # an edge comes after its onset: compare each TTL with the latest simulated onset before it
        res["ttl"] = compare_decisions(rows, [dict(d, sample_number=d["decided_sample"]) for d in fired], first, tol)
        sn = np.array([d["decided_sample"] + first for d in fired], np.int64)
        lag = [int(s - sn[k - 1]) for s in ttl if (k := int(np.searchsorted(sn, s, "right"))) > 0 and s - sn[k - 1] <= tol]
        res["ttl_lag_samples_median"] = float(np.median(lag)) if lag else math.nan
        res["ttl_after_calibration"] = int(np.sum(ttl >= first + sim.calib_end))
    else:
        log = Path(a.log) if a.log else (find_decision_logs(inputs.source) or [None])[-1]
        if log is None:
            raise SystemExit("no decision log found in the session folder; give --log, or --ttl for older plugin builds")
        real = [d for d in read_decision_log(log).rows if first <= d["sample_number"] < first + inputs.signal.size]
        res["log"] = str(log)
        res["recorded_calibration"] = compare_decisions(real, sim.decisions, first, a.tol_samples)
        if a.baseline_from_log:
            fit = fit_baseline_from_log(real, sim.feature, first)
            res["plugin_baseline_from_log"] = fit
            sim2 = simulate(inputs.signal, inputs.fs, p, noise=inputs.noise, acc=inputs.acc, acc_fs=inputs.acc_fs,
                            acc_t=inputs.acc_t, t0=inputs.t0, baseline=(fit["mean"], fit["sd"]),
                            noise_baseline=sim.noise_baseline)
            res["forced_baseline"] = compare_decisions(real, sim2.decisions, first, a.tol_samples)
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
