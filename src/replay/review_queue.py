"""Send what the labels cannot judge back to ephys-core for hand review.

A candidate review only covers the candidates one detector proposed. Every plugin configuration that
fires where no reviewed candidate lies produces *unreviewed* triggers, and those are exactly the events
whose labels would change the backtest. ``queue`` collects them (deduplicated across runs) as an event
table that ``ephys_core.review.write_review`` takes as its ``events``; the exported labels then join the
label set (``LabelSet.from_review_csv`` with several files), and the next backtest has fewer unknowns.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .scoring import Score


def queue(scores: Iterable[tuple[str, Score]], merge_ms: float = 50.0) -> list[dict[str, Any]]:
    """Unreviewed fired decisions from several runs, merged when closer than ``merge_ms``; each event
    lists the runs that fired on it, so the most-disputed events can be reviewed first."""
    hits: list[tuple[float, str, dict]] = []
    for run_id, sc in scores:
        for d in sc.decisions:
            if d["decision"] == "fired" and d["match"] == "unreviewed":
                hits.append((d["time_s"], run_id, d))
    hits.sort(key=lambda h: h[0])
    events: list[dict[str, Any]] = []
    for t, run_id, d in hits:
        if events and t - events[-1]["t"] <= merge_ms / 1000:
            e = events[-1]
            e["runs"].add(run_id)
            e["ripple_z"] = max(e["ripple_z"], d["ripple_z"])
            continue
        events.append({"t": t, "start": t - 0.05, "end": t + 0.05, "ripple_z": d["ripple_z"],
                       "noise_z": d.get("noise_z", np.nan), "acc_mean_ms2": d.get("acc_mean_ms2", np.nan), "runs": {run_id}})
    for i, e in enumerate(events):
        e["id"] = i
        e["n_runs"] = len(e["runs"])
        e["runs"] = ";".join(sorted(e["runs"]))
    events.sort(key=lambda e: (-e["n_runs"], e["t"]))
    return events


def write_queue(events: list[dict[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["id", "t", "start", "end", "n_runs", "ripple_z", "noise_z", "acc_mean_ms2", "runs"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(events)
    return path
