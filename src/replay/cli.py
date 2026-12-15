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
    """Fidelity check: the plugin's decision log from a rerun against the simulation on the rerun's own data."""
    from .backtest import run_sim
    from .data import Inputs
    from .openephys import compare_decisions, find_decision_logs, read_decision_log
    from .sweep import Sweep

    ap = argparse.ArgumentParser(description=compare_main.__doc__)
    ap.add_argument("config", help="the sweep file whose base parameters the rerun used")
    ap.add_argument("rerun", help="the rerun's recording folder (absolute)")
    ap.add_argument("--log", help="decision log CSV (default: the one found under the rerun folder)")
    ap.add_argument("--tol-samples", type=int, default=0)
    a = ap.parse_args(argv)
    sw = Sweep.load(a.config)
    p = sw.base_params()
    log = Path(a.log) if a.log else find_decision_logs(a.rerun)[-1]
    real = read_decision_log(log)
    r = sw.recording
    inputs = Inputs.from_recording(Path(a.rerun).resolve(), p, stream=r.get("stream"), acc_stream=r.get("acc_stream"))
    sim = run_sim(inputs, p)
    first = int(round(inputs.t0 * inputs.fs))     # GLANCE / File Reader: t = sample_number / fs
    res = compare_decisions(real.rows, sim.decisions, first, a.tol_samples)
    print(json.dumps(res, indent=1))
