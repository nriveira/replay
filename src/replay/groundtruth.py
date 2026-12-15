"""Hand-verified ripples as ground truth.

The labels come from ephys-core: ``ephys_core.review.write_review`` writes a page that steps through
candidate events, and its *Export CSV* gives one row per candidate with the event's fields (``t``,
``start``, ``end``, ``peak_t`` ...), the ``rater`` and the ``label`` (``yes`` / ``no`` / ``unsure`` or
empty). That file, as it comes out of the page, is what ``LabelSet.from_review_csv`` reads; nothing
in ephys-core has to be imported.

Two kinds of label set behave differently and the scoring keeps them apart:

* **exhaustive** - every ripple in ``span`` was marked by hand (e.g. cnn-ripple's expert labels).
  A trigger that matches nothing is a false positive, and recall is recall.
* **candidate review** (the 1210 labels) - a detector proposed candidates and a person said yes or no.
  Ripples that detector never proposed are not in the set, so recall is *recall of the reviewed
  ripples*, and a trigger that matches no candidate is *unreviewed*, not wrong. Unreviewed triggers
  are what ``replay.review_queue`` sends back to ephys-core for labelling, which is how the set grows.
"""
from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

YES, NO, UNSURE = "yes", "no", "unsure"


@dataclass
class LabelSet:
    t: np.ndarray                    # reference time per event (s): the candidate detector's time, or the midpoint
    start: np.ndarray                # s
    end: np.ndarray                  # s
    label: np.ndarray                # yes / no / unsure
    peak: np.ndarray                 # s; NaN when unknown
    span: tuple[float, float]        # what the labels cover, s on the recording clock
    exhaustive: bool = False
    source: str = ""
    raters: tuple[str, ...] = ()
    extra: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        o = np.argsort(self.start, kind="stable")
        for k in ("t", "start", "end", "label", "peak"):
            setattr(self, k, np.asarray(getattr(self, k))[o])
        self.extra = {k: np.asarray(v)[o] for k, v in self.extra.items()}
        if np.any(self.end < self.start):
            raise ValueError("an event ends before it starts")

    def __len__(self) -> int:
        return self.t.size

    @property
    def positives(self) -> np.ndarray:
        return self.label == YES

    def counts(self) -> dict[str, int]:
        c = Counter(self.label.tolist())
        return {k: int(c.get(k, 0)) for k in (YES, NO, UNSURE)}

    def restrict(self, t0: float, t1: float) -> "LabelSet":
        """Events lying entirely inside [t0, t1], with the span cut to it."""
        m = (self.start >= t0) & (self.end <= t1)
        return LabelSet(self.t[m], self.start[m], self.end[m], self.label[m], self.peak[m],
                        (max(self.span[0], t0), min(self.span[1], t1)), self.exhaustive, self.source, self.raters,
                        {k: v[m] for k, v in self.extra.items()})

    # ------------------------------------------------------------------ readers
    @classmethod
    def from_review_csv(cls, paths: str | Path | Iterable[str | Path], span: tuple[float, float] | None = None,
                        time_col: str = "t", start_col: str = "start", end_col: str = "end", peak_col: str = "peak_t",
                        exhaustive: bool = False, combine: str = "majority") -> "LabelSet":
        """One or more CSVs exported from an ephys-core review page (several raters: one file each, or a
        ``rater`` column). ``combine``: ``majority`` (ties and unsure -> unsure), ``any_yes`` or ``all_yes``.
        Unlabelled rows become ``unsure``. ``span`` defaults to the first start to the last end."""
        paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
        rows: dict[str, dict] = {}
        votes: dict[str, list[str]] = {}
        raters: set[str] = set()
        for path in paths:
            with open(path, newline="") as fh:
                for r in csv.DictReader(_skip_comments(fh)):
                    key = r.get("id") or f"{float(r[time_col]):.6f}"
                    rows.setdefault(key, r)
                    lab = (r.get("label") or "").strip().lower()
                    raters.add((r.get("rater") or Path(path).stem).strip())
                    if lab:
                        votes.setdefault(key, []).append(lab)
        if not rows:
            raise ValueError(f"no events in {paths}")
        keys = list(rows)
        lab = np.array([_combine(votes.get(k, []), combine) for k in keys])
        t = np.array([float(rows[k][time_col]) for k in keys])
        start = np.array([float(rows[k].get(start_col) or rows[k][time_col]) for k in keys])
        end = np.array([float(rows[k].get(end_col) or rows[k][time_col]) for k in keys])
        peak = np.array([float(rows[k][peak_col]) if rows[k].get(peak_col) not in (None, "") else np.nan for k in keys])
        if span is None:
            span = (float(start.min()), float(end.max()))
        extra = {}
        for col in rows[keys[0]]:
            if col in (time_col, start_col, end_col, peak_col, "label", "rater", "id"):
                continue
            try:
                extra[col] = np.array([float(rows[k][col]) if rows[k].get(col) not in (None, "") else np.nan for k in keys])
            except ValueError:
                pass
        return cls(t, start, end, lab, peak, span, exhaustive, ", ".join(map(str, paths)), tuple(sorted(raters)), extra)

    @classmethod
    def from_intervals(cls, start, end, span: tuple[float, float], peak=None, source: str = "",
                       exhaustive: bool = True) -> "LabelSet":
        """Every interval a ripple (e.g. cnn-ripple's ``ripples.csv`` converted to seconds)."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        peak = np.full(start.size, np.nan) if peak is None else np.asarray(peak, float)
        return cls((start + end) / 2, start, end, np.full(start.size, YES), peak, span, exhaustive, source)


def _skip_comments(fh):
    for line in fh:
        if not line.startswith("#"):
            yield line


def _combine(votes: list[str], how: str) -> str:
    v = [x for x in votes if x in (YES, NO, UNSURE)]
    if not v:
        return UNSURE
    if how == "any_yes":
        return YES if YES in v else (NO if all(x == NO for x in v) else UNSURE)
    if how == "all_yes":
        return YES if all(x == YES for x in v) else (NO if NO in v else UNSURE)
    c = Counter(v)
    if c[YES] > c[NO] and c[YES] > c[UNSURE]:
        return YES
    if c[NO] > c[YES] and c[NO] > c[UNSURE]:
        return NO
    return UNSURE
