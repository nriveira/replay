"""The sweep is a declared configuration object, not logic spread over scripts.

A sweep file (TOML, see ``configs/example_1210.toml``) names one recording, its labels, a base
parameter set (from the recording's settings.xml, then overridden), the axes to sweep, and the
scoring tolerances. ``run_sweep`` expands the grid, backtests every point, and writes under
``results/<sweep name>/<YYYY-MM-DD_HHMMSS>/``:

``runs.csv``       one wide row per configuration (its parameters, then its metrics)
``metrics.csv``    the same, tidy long format: run, metric, value
``decisions.csv``  every decision of every run, with its match
``queue.csv``      unreviewed triggers, for the next round of hand review in ephys-core
``sweep.json``     the expanded configuration, for provenance
"""
from __future__ import annotations

import csv
import datetime as dt
import itertools
import json
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .backtest import score_sim, simulate_with
from .data import Inputs
from .groundtruth import LabelSet
from .params import PluginParams
from .review_queue import queue, write_queue


@dataclass
class Sweep:
    name: str
    recording: dict[str, Any]
    labels: dict[str, Any]
    base: dict[str, Any]
    axes: dict[str, list[Any]]
    scoring: dict[str, Any] = field(default_factory=dict)
    root: Path = Path(".")

    @classmethod
    def load(cls, path: str | Path) -> "Sweep":
        path = Path(path)
        cfg = tomllib.loads(path.read_text())
        return cls(name=cfg.get("name", path.stem), recording=cfg["recording"], labels=cfg["labels"],
                   base=cfg.get("base", {}), axes=cfg.get("sweep", {}), scoring=cfg.get("scoring", {}), root=path.parent)

    def base_params(self) -> PluginParams:
        kw = dict(self.base)
        from_settings = kw.pop("from_settings", False)
        if from_settings:
            from ephys_core import paths
            rec = Path(self.recording["path"])
            rec = rec if rec.is_absolute() else paths.data(str(rec))
            return PluginParams.from_settings_xml(rec, self.recording.get("stream"), **kw)
        return PluginParams.from_plugin(kw)

    def grid(self) -> list[PluginParams]:
        base = self.base_params()
        if not self.axes:
            return [base]
        names = list(self.axes)
        return [base.with_(**dict(zip(names, vals))) for vals in itertools.product(*(self.axes[n] for n in names))]

    def label_set(self) -> LabelSet:
        files = [f if Path(f).is_absolute() else self.root / f for f in self.labels["files"]]
        span = tuple(self.labels["span"]) if "span" in self.labels else None
        imp = tuple(self.labels["impute_ms"]) if "impute_ms" in self.labels else None
        return LabelSet.from_review_csv(files, span=span, exhaustive=self.labels.get("exhaustive", False),
                                        combine=self.labels.get("combine", "majority"), impute_ms=imp,
                                        extent_file=(self.root / self.labels["extent_file"]) if "extent_file" in self.labels else None,
                                        extent_cols=tuple(self.labels.get("extent_cols", ("hb_start", "hb_end", "hb_peak"))))

    def inputs(self, base: PluginParams) -> Inputs:
        r = self.recording
        return Inputs.from_recording(r["path"], base, stream=r.get("stream"), acc_stream=r.get("acc_stream"),
                                     extra_channels=tuple(r.get("extra_channels", ())),
                                     t_range=tuple(r["t_range"]) if "t_range" in r else None)


_INPUT_KEYS = ("ripple_input", "noise_channel", "mov_channels", "mov_detect")


def _clean(v: Any) -> Any:
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else v


def run_sweep(sweep: Sweep, out_root: str | Path = "results", inputs: Inputs | None = None,
              labels: LabelSet | None = None) -> Path:
    grid = sweep.grid()
    labels = labels or sweep.label_set()
    # channel parameters choose which data are loaded: reload inputs whenever they differ (cached per channel set)
    given, cache = inputs, {}

    def inputs_for(p: PluginParams) -> Inputs:
        if given is not None:
            return given
        key = tuple(str(getattr(p, k, None)) for k in _INPUT_KEYS)
        if key not in cache:
            cache[key] = sweep.inputs(p)
        return cache[key]
    inputs = inputs_for(grid[0])
    pre = float(sweep.scoring.get("pre_ms", 20.0))
    post = float(sweep.scoring.get("post_ms", 0.0))
    out = Path(out_root) / sweep.name / dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    # simulate every point first, then score all of them from the latest calibration end
    sims = []
    for p in grid:
        sim = simulate_with(inputs_for(p), p)
        sim.feature = sim.feature[:0]          # keep the decisions, drop the per-sample trace
        sims.append(sim)
    start = max(s.scored_span_s[0] for s in sims)
    rows, scores = [], []
    dec_cols = ["run", "sample_number", "time_s", "decision", "veto", "ripple_z", "noise_z", "acc_mean_ms2", "match",
                "latency_start_ms", "fraction_remaining"]
    with open(out / "decisions.csv", "w", newline="") as fh:
        dw = csv.DictWriter(fh, dec_cols, extrasaction="ignore")
        dw.writeheader()
        for i, (p, sim) in enumerate(zip(grid, sims)):
            run_id = f"r{i:04d}"
            sc = score_sim(sim, labels, pre, post, start)
            scores.append((run_id, sc))
            swept = {k: getattr(p, k) for k in sweep.axes}
            rows.append({"run": run_id, **{f"p.{k}": _clean(v if not isinstance(v, tuple) else ",".join(map(str, v)))
                                           for k, v in swept.items()}, **sc.metrics})
            for d in sc.decisions:
                dw.writerow({"run": run_id, **{k: _clean(v) for k, v in d.items()}})
    cols = list(rows[0])
    with open(out / "runs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows({k: _clean(v) for k, v in r.items()} for r in rows)
    with open(out / "metrics.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "metric", "value"])
        for r in rows:
            for k, v in r.items():
                if k != "run" and not k.startswith("p."):
                    w.writerow([r["run"], k, _clean(v)])
    write_queue(queue(scores), out / "queue.csv")
    (out / "sweep.json").write_text(json.dumps({
        "name": sweep.name, "recording": sweep.recording, "labels": sweep.labels, "scoring": sweep.scoring,
        "inputs": {"source": inputs.source, "fs": inputs.fs, "t0": inputs.t0, "duration_s": inputs.duration_s},
        "scored_from_s": start, "label_counts": labels.counts(), "exhaustive": labels.exhaustive,
        "runs": {f"r{i:04d}": p.to_dict() for i, p in enumerate(grid)}}, indent=1, default=str))
    return out
