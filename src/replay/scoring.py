"""Score the plugin's decisions (simulated or real) against hand-verified ripples.

Matching rule: a decision at time ``x`` belongs to an event when ``start - pre_ms <= x <= end + post_ms``
(defaults 20 ms and 0 ms: a trigger after the ripple has ended is useless for disruption, and the labelled
start is itself a detector's estimate, so a little early is allowed). Each event is claimed by its first
*fired* decision; later fired decisions inside the same event are ``duplicate`` (extra stimuli, counted
apart from false positives). Vetoed decisions are matched the same way but claim nothing, which is what
the veto attribution reads: what each veto took away, real ripples or not.

Only the part of the recording after the detector's calibration is scored (``scored_from``), for
events and decisions alike: the warm-up is never graded (CLAUDE.md, baseline-leakage rule).

Labels from a candidate review are not exhaustive (``LabelSet.exhaustive`` False), so two precisions
are reported: ``precision_reviewed`` counts only decisions that fall on a reviewed candidate, and
``precision_lower`` also counts every unreviewed decision as wrong. With exhaustive labels they agree.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from .groundtruth import NO, UNSURE, YES, LabelSet


@dataclass
class Score:
    metrics: dict[str, Any]
    decisions: list[dict[str, Any]]      # every decision, with its match
    events: list[dict[str, Any]]         # every scored labelled event, with the trigger that caught it
    vetoes: list[dict[str, Any]] = field(default_factory=list)   # veto x label counts

    def row(self, **keys: Any) -> dict[str, Any]:
        """One tidy row: the given identifying keys, then the metrics."""
        return {**keys, **self.metrics}


def _pct(v: np.ndarray, q: float) -> float:
    return float(np.percentile(v, q)) if v.size else math.nan


def match(times: np.ndarray, labels: LabelSet, pre_ms: float, post_ms: float) -> np.ndarray:
    """Index of the labelled event each time falls in (-1: none); the earliest-starting one when several do."""
    lo = labels.start - pre_ms / 1000.0
    hi = labels.end + post_ms / 1000.0
    order = np.argsort(lo, kind="stable")
    lo_s, hi_s = lo[order], hi[order]
    # running max of window ends, to stop scanning back early
    out = np.full(len(times), -1, int)
    for k, x in enumerate(times):
        j = int(np.searchsorted(lo_s, x, "right")) - 1
        best = -1
        while j >= 0:
            if hi_s[j] >= x:
                best = j
            if x - lo_s[j] > 10.0:          # no ripple is 10 s long; stop scanning
                break
            j -= 1
        out[k] = order[best] if best >= 0 else -1
    return out


def score(decisions: Iterable[dict[str, Any]], labels: LabelSet, scored_from: float, scored_to: float | None = None,
          pre_ms: float = 20.0, post_ms: float = 0.0) -> Score:
    """Score decision rows (``time_s``, ``decision`` fired / vetoed, ``veto``) against ``labels``."""
    t1 = labels.span[1] if scored_to is None else min(scored_to, labels.span[1])
    t0 = max(scored_from, labels.span[0])
    lab = labels.restrict(t0, t1)
    dec = [dict(d) for d in decisions if t0 <= d["time_s"] <= t1]
    times = np.array([d["time_s"] for d in dec], float)
    idx = match(times, lab, pre_ms, post_ms)

    claimed = np.full(len(lab), -1, int)
    for k, d in enumerate(dec):
        i = int(idx[k])
        d["event"] = i
        if i < 0:
            d["match"] = "fp" if lab.exhaustive else "unreviewed"
        else:
            L = lab.label[i]
            d["match"] = {YES: "tp", NO: "fp", UNSURE: "unsure"}[L]
        if d["decision"] == "fired" and i >= 0 and lab.label[i] == YES:
            if claimed[i] >= 0:
                d["match"] = "duplicate"
            else:
                claimed[i] = k
        if i >= 0:
            d["latency_start_ms"] = 1000.0 * (d["time_s"] - lab.start[i])
            d["latency_peak_ms"] = 1000.0 * (d["time_s"] - lab.peak[i]) if np.isfinite(lab.peak[i]) else math.nan
            d["latency_ref_ms"] = 1000.0 * (d["time_s"] - lab.t[i])
            dur = lab.end[i] - lab.start[i]
            d["fraction_remaining"] = (lab.end[i] - d["time_s"]) / dur if dur > 0 else math.nan

    fired = [d for d in dec if d["decision"] == "fired"]
    m = Counter(d["match"] for d in fired)
    n_pos = int(lab.positives.sum())
    tp = int(m["tp"])
    fp_c, fp_u = int(m["fp"]), int(m["unreviewed"])
    minutes = (t1 - t0) / 60.0
    imputed = lab.extra.get("extent_imputed")
    tp_all = [d for d in fired if d["match"] == "tp"]
    # latency needs a measured start: events whose extent was imputed are left out of these statistics
    tp_rows = [d for d in tp_all if imputed is None or not bool(imputed[d["event"]])]
    lat = np.array([d["latency_start_ms"] for d in tp_rows])
    latp = np.array([d["latency_peak_ms"] for d in tp_rows])
    latp = latp[np.isfinite(latp)]
    frac = np.array([d["fraction_remaining"] for d in tp_rows])
    n_meas = int((lab.positives & ~np.asarray(imputed, bool)).sum()) if imputed is not None else n_pos
    metrics = {
        "scored_s": t1 - t0,
        "n_labelled_yes": n_pos, "n_labelled_no": int((lab.label == NO).sum()), "n_labelled_unsure": int((lab.label == UNSURE).sum()),
        "exhaustive": lab.exhaustive,
        "n_fired": len(fired), "n_vetoed": len(dec) - len(fired),
        "tp": tp, "fn": n_pos - tp, "fp_confirmed": fp_c, "fp_unreviewed": fp_u,
        "duplicate": int(m["duplicate"]), "on_unsure": int(m["unsure"]),
        "recall": tp / n_pos if n_pos else math.nan,
        "precision_reviewed": tp / (tp + fp_c) if tp + fp_c else math.nan,
        "precision_lower": tp / (tp + fp_c + fp_u) if tp + fp_c + fp_u else math.nan,
        "fp_per_min_confirmed": fp_c / minutes if minutes > 0 else math.nan,
        "fp_per_min_upper": (fp_c + fp_u) / minutes if minutes > 0 else math.nan,
        "n_latency_events": len(tp_rows),
        "latency_start_ms_median": _pct(lat, 50), "latency_start_ms_p10": _pct(lat, 10), "latency_start_ms_p90": _pct(lat, 90),
        "latency_peak_ms_median": _pct(latp, 50),
        "fired_before_peak": float(np.mean(latp < 0)) if latp.size else math.nan,
        "fraction_remaining_median": _pct(frac, 50),
        # caught with over half the ripple left, of the positives whose extent was measured
        "useful_recall": (float(np.sum(frac > 0.5)) / n_meas) if n_meas else math.nan,
    }
    p, r = metrics["precision_reviewed"], metrics["recall"]
    # no true positive means F1 = 0 (also when nothing fired and precision is undefined); NaN only without positives
    metrics["f1_reviewed"] = (2 * p * r / (p + r) if tp > 0 else 0.0) if n_pos else math.nan

    events = []
    for i in range(len(lab)):
        k = int(claimed[i])
        events.append({"event": i, "t": float(lab.t[i]), "start": float(lab.start[i]), "end": float(lab.end[i]),
                       "label": str(lab.label[i]), "caught": k >= 0,
                       "trigger_s": dec[k]["time_s"] if k >= 0 else math.nan,
                       "latency_start_ms": dec[k]["latency_start_ms"] if k >= 0 else math.nan})

    vt = Counter((d["veto"] or "none", d["match"]) for d in dec if d["decision"] == "vetoed")
    vetoes = [{"veto": v, "match": mm, "n": c} for (v, mm), c in sorted(vt.items())]
    return Score(metrics, dec, events, vetoes)
