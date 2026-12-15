"""Which detection is the one to trust: the plugin as it ran, the plugin rerun through Open Ephys on a
replay export, or the Python simulation, scored side by side on the same labels, span and rules.

Each source becomes a list of fired onsets on the *original* recording clock (the labels' clock):

* ``simulation``   ``replay.backtest.run_sim`` on the config's recording (an export maps its gap-free
                   playback samples back through ``replay_export.json``);
* ``plugin``       the original session's decision log (fired rows) or, for older builds, its TTL edges;
* ``rerun``        the decision log (or TTL) of a rerun through the GUI, whose sample numbers count
                   playback samples.

``versus`` scores every source with ``replay.scoring.score`` from the same start (the simulation's
calibration end, or later), and pairs the sources onset by onset, so a disagreement shows up as
"plugin fired, simulation did not" rather than only as two different recalls.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .groundtruth import LabelSet
from .openephys import find_decision_logs, read_decision_log, read_plugin_ttl
from .scoring import score


def onsets_from(source: str | Path, fs: float, stream: str | None = None, ttl_line: int | None = None) -> tuple[np.ndarray, str]:
    """Fired onset sample numbers from a decision log CSV, or a Record Node / session folder (its
    newest decision log, else the plugin's TTL rising edges). Returns (samples, what was read)."""
    src = Path(source)
    if src.is_file():
        return np.array([d["sample_number"] for d in read_decision_log(src).rows if d["decision"] == "fired"], np.int64), f"log {src.name}"
    logs = find_decision_logs(src)
    if logs:
        return np.array([d["sample_number"] for d in read_decision_log(logs[-1]).rows if d["decision"] == "fired"], np.int64), f"log {logs[-1].name}"
    node = src if src.name.startswith("Record Node") else next(iter(sorted(src.glob("Record Node *"))), src)
    return read_plugin_ttl(node, stream, ttl_line), f"TTL of {node.name}"


def pair(a: np.ndarray, b: np.ndarray, tol_s: float) -> dict[str, Any]:
    """Greedy one-to-one pairing of two sorted onset-time lists within ``tol_s``."""
    a, b = np.sort(a), np.sort(b)
    used = np.zeros(b.size, bool)
    d = []
    for x in a:
        j = int(np.searchsorted(b, x - tol_s))
        while j < b.size and used[j] and b[j] <= x + tol_s:
            j += 1
        if j < b.size and not used[j] and abs(b[j] - x) <= tol_s:
            used[j] = True
            d.append(b[j] - x)
    d = np.array(d)
    return {"n_a": int(a.size), "n_b": int(b.size), "paired": int(d.size), "only_a": int(a.size - d.size),
            "only_b": int(b.size - d.size), "shift_ms_median": float(1000 * np.median(d)) if d.size else math.nan,
            "exact_1ms": int(np.sum(np.abs(d) <= 0.001))}


def versus(sources: dict[str, np.ndarray], labels: LabelSet, scored_from: float, scored_to: float,
           pre_ms: float = 20.0, post_ms: float = 0.0, tol_ms: float = 2.0) -> dict[str, Any]:
    """``sources``: name -> fired onset times (s, original clock). Scores and pairwise agreement."""
    out: dict[str, Any] = {"scored_from": scored_from, "scored_to": scored_to, "metrics": {}, "agreement": {}}
    for nm, t in sources.items():
        dec = [{"time_s": float(x), "decision": "fired", "veto": ""} for x in np.sort(t)]
        out["metrics"][nm] = score(dec, labels, scored_from, scored_to, pre_ms, post_ms).metrics
    names = list(sources)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            inside = lambda v: v[(v >= scored_from) & (v <= scored_to)]
            out["agreement"][f"{x} vs {y}"] = pair(inside(sources[x]), inside(sources[y]), tol_ms / 1000)
    return out


def load_manifest(sweep_root: Path, recording: dict[str, Any]) -> dict[str, Any] | None:
    if "export" not in recording:
        return None
    p = Path(recording["export"])
    return json.loads((p if p.is_absolute() else sweep_root / p).read_text())
