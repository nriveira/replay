"""How much each filter parameter is worth: one change at a time from a reference filter, each scored
across thresholds, with confidence intervals.

A filter change moves the whole recall / false-trigger curve, so comparing two filters at one shared
threshold mixes the filter's effect with where that threshold happens to land on each. ``study``
therefore runs every filter setting over a list of onset thresholds and reports, per setting:

* ``best``           the threshold with the highest F1 on reviewed events, and its metrics;
* ``at_rate``        (the headline) recall, precision on reviewed and latency where the setting triggers at
                     ``rate_per_min`` false-or-unreviewed triggers per minute (linear interpolation between
                     the two thresholds that bracket it): the same budget of doubtful stimuli for every
                     filter. With candidate-review labels, F1 on reviewed events alone rewards firing more
                     (unreviewed triggers cost it nothing), so its best threshold tends to the grid's lowest;
                     ``best_at_edge`` flags that;
* ``d_*``            the change against the reference, with a 95 % interval from a paired block
                     bootstrap: the recording is cut into ``block_s`` blocks, blocks are resampled
                     with replacement, and every setting is re-scored on the same resample. With one
                     session and ~70 positive events the intervals are wide; a change whose interval
                     straddles 0 is not established.

The axes are ``filter`` (family and order: ``iir:butter:2``, ``fir:151`` ...), ``lo`` and ``hi`` (band
edges, Hz). Settings are one-at-a-time from ``base``; ``interactions`` adds full grids over named
pairs (e.g. order x band).
"""
from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from .designs import Design, cost, detect, feature
from .groundtruth import NO, YES, LabelSet
from .movement import apply_gate, gate_cost
from .scoring import score


def settings(base: Design, oat: dict[str, list[Any]], interactions: list[list[str]] = ()) -> list[tuple[str, Design]]:
    """(change, design) for the reference, every one-at-a-time change, and the interaction grids."""
    def apply(d: Design, k: str, v: Any) -> Design:
        if k == "variant":                         # several fields at once, e.g. {feature = "plugin:Hilbert", smooth_ms = 4}
            return d.with_(**{a: b for a, b in v.items() if a != "name"})
        if k == "lo":
            return d.with_(band=(float(v), d.band[1]))
        if k == "hi":
            return d.with_(band=(d.band[0], float(v)))
        return d.with_(**{k: v})

    out = [("reference", base)]
    seen = {base}
    for k, vals in oat.items():
        for v in vals:
            d = apply(base, k, v)
            if d not in seen:
                seen.add(d)
                out.append((_name(k, v), d))
    for pair in interactions:
        for vals in itertools.product(*(oat[k] for k in pair)):
            d = base
            for k, v in zip(pair, vals):
                d = apply(d, k, v)
            if d not in seen:
                seen.add(d)
                out.append((" & ".join(_name(k, v) for k, v in zip(pair, vals)), d))
    return out


def _name(k: str, v: Any) -> str:
    if isinstance(v, dict):
        return v.get("name") or ", ".join(f"{a}={b}" for a, b in v.items())
    return f"{k}={v}"


def _block_counts(dec: list[dict[str, Any]], lab: LabelSet, t0: float, block_s: float, nb: int) -> np.ndarray:
    """Per block: tp, confirmed fp, unreviewed, positives (by event start)."""
    c = np.zeros((nb, 4))
    for d in dec:
        if d["decision"] != "fired":
            continue
        b = min(nb - 1, max(0, int((d["time_s"] - t0) // block_s)))
        m = d["match"]
        if m == "tp":
            c[b, 0] += 1
        elif m == "fp":
            c[b, 1] += 1
        elif m == "unreviewed":
            c[b, 2] += 1
    for s in lab.start[lab.label == YES]:
        c[min(nb - 1, max(0, int((s - t0) // block_s))), 3] += 1
    return c


def _f1(c: np.ndarray) -> np.ndarray:
    """F1 on reviewed events from summed counts (..., 4)."""
    tp, fp, pos = c[..., 0], c[..., 1], c[..., 3]
    p = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    r = np.divide(tp, pos, out=np.zeros_like(tp), where=pos > 0)
    return np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)


def study(inputs, labels: LabelSet, base: Design, oat: dict[str, list[Any]], thresholds: list[float],
          interactions: list[list[str]] = (), pre_ms: float = 20.0, post_ms: float = 0.0, block_s: float = 60.0,
          n_boot: int = 1000, seed: int = 0, progress=None, rate_per_min: float | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Returns (summary rows, one per setting; curve rows, one per setting x threshold)."""
    fs = float(inputs.fs)
    sets = settings(base, oat, interactions)
    runs = []        # (change, design, thr, decisions, calib_end_time)
    cache: dict[tuple, np.ndarray] = {}
    for i, (change, d) in enumerate(sets):
        if progress:
            progress(f"{i + 1}/{len(sets)} {change}")
        key = (d.decim, d.filter, d.band, d.feature, d.smooth_ms)     # gates and thresholds share the trace
        if key not in cache:
            cache.clear()
            cache[key] = feature(inputs.signal, d, fs)
        f = cache[key]
        for thr in thresholds:
            dd = d.with_(onset_sd=float(thr), offset_sd=min(d.offset_sd, float(thr)))
            r = detect(inputs.signal, dd, fs, feat=f)
            for row in r["decisions"]:
                row["time_s"] = float(inputs.times(row["decided_sample"]))
            if d.gate:
                if inputs.imu is None:
                    raise ValueError(f"{change}: a movement gate needs inputs.imu")
                apply_gate(r["decisions"], inputs.imu, inputs.imu_t, inputs.imu_fs, d.gate)
            runs.append((change, d, float(thr), r["decisions"], float(inputs.times(min(r["calib_end"], inputs.signal.size - 1)))))
    t0 = max(r[4] for r in runs)
    t1 = float(inputs.times(inputs.signal.size - 1))
    lab = labels.restrict(t0, t1)
    nb = max(1, int(math.ceil((t1 - t0) / block_s)))
    curves, counts = [], {}
    for change, d, thr, dec, _ in runs:
        sc = score(dec, labels, t0, t1, pre_ms, post_ms)
        counts[(change, thr)] = _block_counts(sc.decisions, lab, t0, block_s, nb)
        curves.append({"change": change, "onset_sd": thr, **{f"d.{k}": v for k, v in d.to_dict().items()
                                                                if k in ("filter", "band", "feature", "hop", "decim", "gate")},
                       **cost(d, fs), **gate_cost(d.gate), "n_gated": sum(x["veto"] == "movement" for x in dec), **sc.metrics})
    rng = np.random.default_rng(seed)
    boots = rng.integers(0, nb, size=(n_boot, nb))
    by = {}
    for c in curves:
        by.setdefault(c["change"], []).append(c)

    def best(rows: list[dict]) -> dict:
        return max(rows, key=lambda r: (r["f1_reviewed"] if r["f1_reviewed"] == r["f1_reviewed"] else -1, -r["onset_sd"]))

    def at_rate(change: str, rows: list[dict], rate: float) -> tuple[dict, np.ndarray]:
        """Metrics and block counts interpolated to a false-or-unreviewed trigger rate, between the two
        thresholds whose rates bracket it (clamped to the nearest end when none does)."""
        rs = sorted(rows, key=lambda r: r["fp_per_min_upper"])
        x = np.array([r["fp_per_min_upper"] for r in rs])
        j = int(np.clip(np.searchsorted(x, rate), 1, len(rs) - 1)) if len(rs) > 1 else 0
        i = max(0, j - 1)
        w = 0.0 if x[j] == x[i] else float(np.clip((rate - x[i]) / (x[j] - x[i]), 0, 1))
        out = {"rate": rate, "in_range": bool(x[0] <= rate <= x[-1])}
        for k in ("recall", "precision_reviewed", "latency_start_ms_median", "useful_recall", "onset_sd"):
            a_, b_ = float(rs[i][k]), float(rs[j][k])
            out[k] = a_ if not np.isfinite(b_) else b_ if not np.isfinite(a_) else (1 - w) * a_ + w * b_
        c = (1 - w) * counts[(change, rs[i]["onset_sd"])] + w * counts[(change, rs[j]["onset_sd"])]
        return out, c

    def recall_of(c: np.ndarray) -> np.ndarray:
        return np.divide(c[..., 0], c[..., 3], out=np.zeros(c.shape[:-1]), where=c[..., 3] > 0)

    ref_best = best(by["reference"])
    ref_rate = float(rate_per_min) if rate_per_min is not None else ref_best["fp_per_min_upper"]
    ref_counts = counts[("reference", ref_best["onset_sd"])]
    ref_boot_f1 = _f1(ref_counts[boots].sum(axis=1))
    ref_at, ref_at_c = at_rate("reference", by["reference"], ref_rate)
    def precision_of(c: np.ndarray) -> np.ndarray:
        return np.divide(c[..., 0], c[..., 0] + c[..., 1], out=np.zeros(c.shape[:-1]), where=(c[..., 0] + c[..., 1]) > 0)

    ref_boot_rec = recall_of(ref_at_c[boots].sum(axis=1))
    ref_boot_prec = precision_of(ref_at_c[boots].sum(axis=1))
    thr_lo, thr_hi = min(thresholds), max(thresholds)
    summary = []
    for change, rows in by.items():
        b = best(rows)
        a, ac = at_rate(change, rows, ref_rate)
        bc = counts[(change, b["onset_sd"])]
        # the bootstrap re-picks no threshold: each setting at its full-data threshold (slightly optimistic for all alike)
        d_boot = _f1(bc[boots].sum(axis=1)) - ref_boot_f1
        lo, hi = np.percentile(d_boot, [2.5, 97.5])
        r_lo, r_hi = np.percentile(recall_of(ac[boots].sum(axis=1)) - ref_boot_rec, [2.5, 97.5])
        p_lo, p_hi = np.percentile(precision_of(ac[boots].sum(axis=1)) - ref_boot_prec, [2.5, 97.5])
        summary.append({
            "change": change, "filter": rows[0]["d.filter"], "band": rows[0]["d.band"], "feature": rows[0]["d.feature"],
            "macs_per_sample": rows[0]["macs_per_sample"], "gate": rows[0].get("d.gate", ""), "delay_filter_ms": rows[0]["delay_filter_ms"],
            "best_onset_sd": b["onset_sd"], "f1": b["f1_reviewed"], "recall": b["recall"],
            "precision_reviewed": b["precision_reviewed"], "fp_unreviewed": b["fp_unreviewed"],
            "fp_per_min_upper": b["fp_per_min_upper"], "latency_ms": b["latency_start_ms_median"],
            "useful_recall": b["useful_recall"],
            "d_f1": b["f1_reviewed"] - ref_best["f1_reviewed"], "d_f1_ci_lo": float(lo), "d_f1_ci_hi": float(hi),
            "d_f1_established": bool(lo > 0 or hi < 0), "best_at_edge": b["onset_sd"] in (thr_lo, thr_hi),
            "at_ref_rate_recall": a["recall"], "at_ref_rate_precision": a["precision_reviewed"],
            "at_ref_rate_latency_ms": a["latency_start_ms_median"], "at_ref_rate_in_range": a["in_range"],
            "at_ref_rate_onset_sd": a["onset_sd"],
            "d_recall_at_ref_rate": a["recall"] - ref_at["recall"],
            "d_recall_ci_lo": float(r_lo), "d_recall_ci_hi": float(r_hi), "d_recall_established": bool(r_lo > 0 or r_hi < 0),
            "d_precision_at_ref_rate": a["precision_reviewed"] - ref_at["precision_reviewed"],
            "d_precision_ci_lo": float(p_lo), "d_precision_ci_hi": float(p_hi),
            "d_latency_ms_at_ref_rate": a["latency_start_ms_median"] - ref_at["latency_start_ms_median"],
        })
    summary.sort(key=lambda r: (r["change"] != "reference", -r["d_recall_at_ref_rate"]))
    meta = {"scored_from": t0, "scored_to": t1, "blocks": nb, "block_s": block_s, "n_boot": n_boot,
            "n_labelled_yes": int((lab.label == YES).sum()), "n_labelled_no": int((lab.label == NO).sum()),
            "reference_rate_per_min": ref_rate}
    for r in summary:
        r.update({f"meta.{k}": v for k, v in meta.items()})
    return summary, curves
