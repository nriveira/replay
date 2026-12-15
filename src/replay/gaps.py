"""From a backtest to "what to build next in the plugin".

Three readings of one backtest:

``explain_misses``
    Why each hand-verified ripple the plugin did not fire on was missed: ``vetoed:<veto>``, ``below_threshold``
    (the feature never reached the onset threshold; ``z_max`` says by how much), ``refractory`` (it crossed
    inside the refractory period of an earlier onset), ``merged`` (the previous event had not ended), or
    ``too_short`` (above threshold for less than Time Thresh.).
``veto_curve``
    For a column the decision log already has (``noise_z``, ``acc_mean_ms2``), what a veto at each
    threshold would remove: true ripples against false and unreviewed decisions.
``rank``
    Re-simulates the plugin with one change at a time - a parameter the plugin already has (``kind`` =
    ``parameter``: tune it) or a prototype it does not (``kind`` = ``feature``: build it) - and ranks the
    changes by how much they move the objective. The table is the backlog for ripple-detector.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Callable, Iterable

import numpy as np

from .backtest import score_sim, simulate_with
from .data import Inputs
from .groundtruth import LabelSet
from .params import PluginParams
from .plugin_sim import SimResult, _ms_to_samples
from .prototypes import Prototype, coincidence, sharp_wave
from .scoring import Score


def explain_misses(sim: SimResult, sc: Score, pre_ms: float = 20.0, post_ms: float = 0.0) -> list[dict[str, Any]]:
    p = sim.params
    fs = sim.fs
    z = (sim.feature.astype(np.float64) - sim.baseline_mean) / sim.baseline_sd if sim.baseline_sd > 0 else None
    refr = _ms_to_samples(np.float32(fs), int(p.refr_time))
    vetoed_on = {d["event"]: d["veto"] for d in sc.decisions if d["decision"] == "vetoed" and d.get("event", -1) >= 0}
    onsets = sorted(sim.decisions, key=lambda d: d["sample_number"])
    out = []
    for e in sc.events:
        if e["label"] != "yes" or e["caught"]:
            continue
        a = int(round((e["start"] - pre_ms / 1000 - sim.t0) * fs))
        b = int(round((e["end"] + post_ms / 1000 - sim.t0) * fs))
        a, b = max(a, 0), min(b, sim.n_samples - 1)
        zmax = float(np.max(z[a:b + 1])) if z is not None and b >= a else math.nan
        reason = "below_threshold" if not (zmax > p.ripple_std) else "too_short"
        if e["event"] in vetoed_on:
            reason = "vetoed:" + vetoed_on[e["event"]]
        elif reason == "too_short":
            prev = [d for d in onsets if d["sample_number"] < a]
            if prev:
                d = prev[-1]
                busy_until = d["end_sample"] if p.detect_method != "RMS" else d["sample_number"]
                if busy_until >= a:
                    reason = "merged"
                elif busy_until + refr > a:
                    reason = "refractory"
        out.append({"event": e["event"], "start": e["start"], "end": e["end"], "reason": reason, "z_max": zmax})
    return out


def miss_summary(misses: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(m["reason"] for m in misses))


def veto_curve(sc: Score, column: str, thresholds: Iterable[float]) -> list[dict[str, Any]]:
    """Fired decisions only: removing those with ``column >= threshold``."""
    fired = [d for d in sc.decisions if d["decision"] == "fired"]
    vals = np.array([d.get(column, math.nan) for d in fired], float)
    match = np.array([d["match"] for d in fired])
    rows = []
    for th in thresholds:
        cut = vals >= th
        rows.append({"column": column, "threshold": th,
                     "removes_tp": int(np.sum(cut & (match == "tp"))),
                     "removes_fp": int(np.sum(cut & (match == "fp"))),
                     "removes_unreviewed": int(np.sum(cut & (match == "unreviewed"))),
                     "removes_duplicate": int(np.sum(cut & (match == "duplicate")))})
    return rows


# ------------------------------------------------------------------------------------------ ranking
Probe = tuple[str, str, PluginParams | Prototype]   # (name, kind, change)


def default_probes(base: PluginParams, inputs: Inputs, radiatum: str | None = None,
                   neighbours: tuple[str, ...] = ()) -> list[Probe]:
    """The standard set of one-at-a-time changes around ``base``."""
    pr: list[Probe] = []
    P = lambda name, **kw: pr.append((name, "parameter", base.with_(**kw)))
    P(f"ripple_std {base.ripple_std - 0.5:g}", ripple_std=base.ripple_std - 0.5)
    P(f"ripple_std {base.ripple_std + 0.5:g}", ripple_std=base.ripple_std + 0.5)
    P("time_thresh 0", time_thresh=0)
    P(f"time_thresh {base.time_thresh / 2:g}", time_thresh=base.time_thresh / 2)
    P("refr_time 50", refr_time=50)
    if base.detect_method != "Hilbert":
        P("detect Hilbert", detect_method="Hilbert", smooth_ms=4.0)
    if base.detect_method != "RMS":
        P(f"smooth_ms {max(1.0, base.smooth_ms / 2):g}", smooth_ms=max(1.0, base.smooth_ms / 2))
    if base.detect_method == "Hilbert":
        P("hilbert FIR 12 ms" if base.hilbert_ms == 0 else "hilbert all-pass", hilbert_ms=12.0 if base.hilbert_ms == 0 else 0.0)
    if base.filter != "Band+Notch":
        P("filter Band+Notch o2", filter="Band+Notch", filt_order=2)
    else:
        P(f"filt_order {base.filt_order + 1}", filt_order=base.filt_order + 1)
        if base.filt_order > 1:
            P(f"filt_order {base.filt_order - 1}", filt_order=base.filt_order - 1)
    P("baseline Adaptive", baseline="Adaptive" if base.baseline == "Fixed" else "Fixed")
    if inputs.noise is not None and base.noise_channel is not None:
        if base.noise_mode != "Both":
            P("noise_mode Both", noise_mode="Both")
        P(f"noise_std {base.noise_std + 1:g}", noise_std=base.noise_std + 1)
    if inputs.acc is not None and base.mov_channels:
        if not base.acc_veto:
            P("mov_detect ACC m/s2", mov_detect="ACC m/s2")
        else:
            P(f"acc_thresh {base.acc_thresh * 2:g}", acc_thresh=base.acc_thresh * 2)
            if base.calib_on != "Immobility":
                P("calib_on Immobility", calib_on="Immobility")
    if radiatum and radiatum in inputs.extra:
        proto = sharp_wave(radiatum)
        pr.append((proto.name, "feature", proto))
    if len(neighbours) >= 2 and all(c in inputs.extra for c in neighbours):
        proto = coincidence(neighbours, k_of_n=max(1, len(neighbours) // 2))
        pr.append((proto.name, "feature", proto))
    for blk in (64, 4096):
        if blk != base.block_size:
            pr.append((f"block_size {blk}", "system", base.with_(block_size=blk)))
    return pr


def f1_reviewed(m: dict[str, Any]) -> float:
    return m["f1_reviewed"]


def rank(inputs: Inputs, base: PluginParams, labels: LabelSet, probes: list[Probe],
         objective: Callable[[dict[str, Any]], float] = f1_reviewed, pre_ms: float = 20.0,
         post_ms: float = 0.0) -> list[dict[str, Any]]:
    """Score ``base`` and every probe; rows sorted by the change in ``objective`` (largest gain first)."""
    # simulate everything first: configurations calibrate for different lengths (block size, Calibrate On),
    # and all of them are scored from the latest calibration end, on the same stretch of labels
    sims = [simulate_with(inputs, base)]
    for _, _, change in probes:
        sims.append(simulate_with(inputs, base, [change]) if isinstance(change, Prototype) else simulate_with(inputs, change))
    start = max(s.scored_span_s[0] for s in sims)
    scores = [score_sim(s, labels, pre_ms, post_ms, start) for s in sims]
    m0 = scores[0].metrics
    keys = ("tp", "fp_confirmed", "fp_unreviewed", "recall", "precision_reviewed", "latency_start_ms_median",
            "fraction_remaining_median")
    rows = [{"change": "(baseline)", "kind": "", "objective": objective(m0), "d_objective": 0.0, **{k: m0[k] for k in keys}}]
    for (name, kind, _), sc in zip(probes, scores[1:]):
        m = sc.metrics
        row = {"change": name, "kind": kind, "objective": objective(m), "d_objective": objective(m) - objective(m0)}
        for k in keys:
            row[k] = m[k]
            row["d_" + k] = m[k] - m0[k]
        rows.append(row)
    rows[1:] = sorted(rows[1:], key=lambda r: -(r["d_objective"] if r["d_objective"] == r["d_objective"] else -1e9))
    return rows
