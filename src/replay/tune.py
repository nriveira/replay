"""Search the plugin's own parameters for the configuration that does best at a target trigger rate.

Every configuration is read the same way as ``replay.filterstudy``: at a fixed false-or-unreviewed
trigger rate (``rate_per_min``), the Onset Std Dev that gives that rate is solved for (bracketed, then
interpolated), and the configuration is worth its recall there, subject to a median-latency ceiling
when one is set. That makes configurations with very different trigger rates comparable, and stops
the search from preferring whatever fires most.

The search is coordinate descent over ``replay.space.tuned()``: each parameter in turn, at every
value of its grid, the others held; the best value is kept when it gains more than ``min_gain``
recall; rounds repeat until nothing moves. Parameters that have no effect in the current
configuration (``Spec.when``) are skipped. After the search, every parameter is profiled around the
optimum (one at a time), which is what shows how flat or sharp the optimum is.

Movement gating is searched as plugin parameters (Mov. Detect and its settings). Candidate gates
that the plugin does not have (``replay.movement``: gyro, accelerometer SD, jerk) are evaluated on top
of the plugin optimum separately and reported as candidate features, never mixed into the plugin's
settings.

Intervals: a paired block bootstrap (``block_s`` blocks) of each named configuration against the
starting one, at the target rate. The search itself picks the optimum on the same data it is scored
on, so its gain is optimistic; the profile shows how much of it any single parameter carries.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .backtest import run_sim
from .filterstudy import _block_counts
from .groundtruth import NO, YES, LabelSet
from .movement import apply_gate, gate_cost
from .params import PluginParams
from .scoring import score
from .space import Spec, tuned

KEEP = ("recall", "precision_reviewed", "precision_lower", "fp_per_min_upper", "fp_unreviewed", "fp_confirmed", "tp",
        "n_fired", "latency_start_ms_median", "latency_start_ms_p90", "useful_recall", "fraction_remaining_median")


@dataclass
class Point:
    """One configuration read at the target rate."""
    params: PluginParams
    gate: str
    runs: list[dict[str, Any]]           # one per threshold tried: onset_sd + KEEP metrics
    counts: dict[float, np.ndarray]      # onset_sd -> per-block counts
    at: dict[str, Any] = field(default_factory=dict)
    at_counts: np.ndarray | None = None  # per-block counts at the target rate

    @property
    def recall(self) -> float:
        return self.at["recall"]

    @property
    def latency(self) -> float:
        return self.at["latency_start_ms_median"]


@dataclass
class Evaluator:
    inputs: Any
    labels: LabelSet
    rate_per_min: float
    scored_from: float
    scored_to: float | None = None
    pre_ms: float = 20.0
    post_ms: float = 0.0
    block_s: float = 60.0
    thr_range: tuple[float, float] = (0.5, 40.0)
    bisect: int = 2
    progress: Callable[[str], None] | None = None
    memo: dict = field(default_factory=dict)
    cache: dict = field(default_factory=dict)
    n_sims: int = 0

    def __post_init__(self) -> None:
        t1 = float(self.inputs.times(self.inputs.signal.size - 1))
        self.scored_to = t1 if self.scored_to is None else min(self.scored_to, t1)
        self.lab = self.labels.restrict(self.scored_from, self.scored_to)
        self.nb = max(1, int(math.ceil((self.scored_to - self.scored_from) / self.block_s)))

    # ------------------------------------------------------------------ one threshold
    def _run(self, p: PluginParams, gate: str, thr: float) -> tuple[dict, np.ndarray]:
        q = p.with_(ripple_std=float(thr), ripple_std_off=min(p.ripple_std_off, float(thr)))
        sim = run_sim(self.inputs, q, cache=self.cache)
        self.n_sims += 1
        if sim.scored_span_s[0] > self.scored_from + 1e-9:
            raise ValueError(f"calibration of {describe(q)} ends at {sim.scored_span_s[0]:.1f} s, after scored_from "
                             f"{self.scored_from:.1f} s: raise [tune] scored_from_s")
        dec = sim.decisions
        if gate:
            if self.inputs.imu is None:
                raise ValueError("a candidate gate needs inputs.imu")
            apply_gate(dec, self.inputs.imu, self.inputs.imu_t, self.inputs.imu_fs, gate)
        sc = score(dec, self.labels, self.scored_from, self.scored_to, self.pre_ms, self.post_ms)
        row = {"onset_sd": float(thr), **{k: sc.metrics[k] for k in KEEP}}
        return row, _block_counts(sc.decisions, self.lab, self.scored_from, self.block_s, self.nb)

    # ------------------------------------------------------------------ at the target rate
    def evaluate(self, p: PluginParams, gate: str = "") -> Point:
        key = (key_of(p), gate)
        if key in self.memo:
            return self.memo[key]
        runs: dict[float, dict] = {}
        counts: dict[float, np.ndarray] = {}

        def rate(thr: float) -> float:
            thr = round(float(np.clip(thr, *self.thr_range)), 4)
            if thr not in runs:
                runs[thr], counts[thr] = self._run(p, gate, thr)
            return runs[thr]["fp_per_min_upper"]

        target = self.rate_per_min
        lo_t, hi_t = self.thr_range
        thr = 3.0
        r = rate(thr)
        # bracket: rate falls as the threshold rises
        a = b = thr
        if r > target:
            while r > target and b < hi_t:
                a, b = b, min(hi_t, b * 1.5)
                r = rate(b)
        else:
            while r <= target and a > lo_t:
                a, b = max(lo_t, a / 1.5), a
                r = rate(a)
        for _ in range(self.bisect):
            if b - a < 0.05:
                break
            m = 0.5 * (a + b)
            if rate(m) > target:
                a = m
            else:
                b = m
        rows = sorted(runs.values(), key=lambda x: x["fp_per_min_upper"])
        pt = Point(p, gate, sorted(runs.values(), key=lambda x: x["onset_sd"]), counts)
        pt.at, pt.at_counts = interpolate(rows, counts, target)
        self.memo[key] = pt
        if self.progress:
            self.progress(f"{describe(p)}{' + ' + gate if gate else ''}: recall {pt.recall:.3f} at "
                          f"{pt.at['onset_sd']:.2f} SD, {pt.latency:.1f} ms{'' if pt.at['in_range'] else ' (rate out of reach)'}")
        return pt


def interpolate(rows: list[dict], counts: dict[float, np.ndarray], rate: float) -> tuple[dict, np.ndarray]:
    """Metrics and block counts at ``rate`` between the two runs that bracket it (the nearest run when
    none does: ``in_range`` False)."""
    x = np.array([r["fp_per_min_upper"] for r in rows])
    if len(rows) == 1:
        i = j = 0
    else:
        j = int(np.clip(np.searchsorted(x, rate), 1, len(rows) - 1))
        i = j - 1
    w = 0.0 if x[j] == x[i] else float(np.clip((rate - x[i]) / (x[j] - x[i]), 0, 1))
    out: dict[str, Any] = {"rate": rate, "in_range": bool(x[0] <= rate <= x[-1])}
    for k in ("onset_sd",) + KEEP:
        a_, b_ = float(rows[i][k]), float(rows[j][k])
        out[k] = a_ if not np.isfinite(b_) else b_ if not np.isfinite(a_) else (1 - w) * a_ + w * b_
    c = (1 - w) * counts[rows[i]["onset_sd"]] + w * counts[rows[j]["onset_sd"]]
    return out, c


def key_of(p: PluginParams) -> tuple:
    d = p.to_dict()
    d.pop("ripple_std")
    return tuple(sorted(d.items()))


def describe(p: PluginParams, base: PluginParams | None = None) -> str:
    """The parameters that matter for ``p`` (or that differ from ``base``), short."""
    keys = [s.name for s in tuned() if s.when(p)]
    if base is not None:
        keys = [k for k in keys if getattr(p, k) != getattr(base, k)]
    return ", ".join(f"{k}={_fmt(getattr(p, k))}" for k in keys) or "(as started)"


def _fmt(v: Any) -> str:
    if isinstance(v, tuple):
        return "/".join(f"{x:g}" for x in v) or "none"
    return f"{v:g}" if isinstance(v, float) else str(v)


def objective(pt: Point, latency_max_ms: float | None) -> tuple:
    ok = latency_max_ms is None or (np.isfinite(pt.latency) and pt.latency <= latency_max_ms)
    lat = pt.latency if np.isfinite(pt.latency) else 1e9
    return (1 if ok else 0, pt.recall if ok else -lat, -lat)


# ---------------------------------------------------------------------------------------- the search
def search(ev: Evaluator, start: PluginParams, specs: list[Spec], latency_max_ms: float | None = None,
           rounds: int = 3, min_gain: float = 0.005) -> tuple[Point, list[dict[str, Any]]]:
    """Coordinate descent from ``start``. Returns (the optimum, the trace: every step's candidates)."""
    cur = ev.evaluate(start)
    trace: list[dict[str, Any]] = [_row(cur, "start", 0, "", None, True)]
    for rnd in range(1, rounds + 1):
        moved = False
        for s in specs:
            if not s.when(cur.params):
                continue
            pts = [(v, _with_dependents(ev, cur.params, s, v, specs, latency_max_ms, min_gain, trace, rnd))
                   for v in s.values]
            best_v, best = max(pts, key=lambda t: objective(t[1], latency_max_ms))
            take = (objective(best, latency_max_ms)[:1] > objective(cur, latency_max_ms)[:1]
                    or (objective(best, latency_max_ms)[0] == objective(cur, latency_max_ms)[0]
                        and best.recall > cur.recall + min_gain))
            for v, pt in pts:
                trace.append(_row(pt, s.name, rnd, _fmt(v), getattr(cur.params, s.name), take and v == best_v))
            if take and best_v != getattr(cur.params, s.name):
                cur = best
                moved = True
        if not moved:
            break
    return cur, trace


def _with_dependents(ev: Evaluator, p: PluginParams, s: Spec, v: Any, specs: list[Spec], latency_max_ms, min_gain,
                     trace: list, rnd: int) -> Point:
    """``p`` with ``s`` = ``v``; when that switches on parameters that had no effect before (a detection
    method's Smoothing, the accelerometer veto's threshold ...), those are searched first, one round,
    so a method or a veto is judged with its own settings tuned and not at their defaults."""
    q = p.with_(**{s.name: v})
    new = [t for t in specs if t.name != s.name and t.when(q) and not t.when(p)]
    if not new or v == getattr(p, s.name):
        return ev.evaluate(q)
    best, sub = search(ev, q, new, latency_max_ms, rounds=1, min_gain=min_gain)
    for r in sub[1:]:
        r["param"] = f"{s.name}={_fmt(v)}: {r['param']}"
        r["round"] = rnd
        trace.append(r)
    return best


def profile(ev: Evaluator, best: Point, specs: list[Spec], latency_max_ms: float | None = None,
            min_gain: float = 0.005) -> list[dict[str, Any]]:
    """Every parameter that applies at the optimum, one at a time over its grid, the rest at the optimum
    (a categorical value that switches on other settings, such as Mov. Detect ACC m/s2, with those tuned)."""
    rows = []
    for s in specs:
        if not s.when(best.params):
            continue
        cur = getattr(best.params, s.name)
        vals = list(s.values)
        if cur not in vals:                    # the optimum's own value, when it is off the grid (the start's)
            vals.append(cur)
            try:
                vals.sort()
            except TypeError:
                pass
        for v in vals:
            pt = _with_dependents(ev, best.params, s, v, specs, latency_max_ms, min_gain, [], 0)
            rows.append(_row(pt, s.name, 0, _fmt(v), getattr(best.params, s.name), v == getattr(best.params, s.name)))
            rows[-1]["group"] = s.group
            rows[-1]["tuned_with"] = describe(pt.params, best.params.with_(**{s.name: v})).replace("(as started)", "")
    return rows


def _row(pt: Point, param: str, rnd: int, value: str, current: Any, chosen: bool) -> dict[str, Any]:
    return {"round": rnd, "param": param, "value": value, "current": _fmt(current) if current is not None else "",
            "chosen": bool(chosen), "config": describe(pt.params), "gate": pt.gate, "tuned_with": "",
            **{f"at_{k}": v for k, v in pt.at.items()}}


# ---------------------------------------------------------------------------------------- comparisons
def compare(ev: Evaluator, named: dict[str, Point], ref: str, n_boot: int = 1000, seed: int = 0) -> list[dict[str, Any]]:
    """Each named configuration at the target rate, with a paired block-bootstrap interval of its
    recall and precision difference from ``ref``."""
    rng = np.random.default_rng(seed)
    boots = rng.integers(0, ev.nb, size=(n_boot, ev.nb))

    def rec(c):
        return np.divide(c[..., 0], c[..., 3], out=np.zeros(c.shape[:-1]), where=c[..., 3] > 0)

    def prec(c):
        return np.divide(c[..., 0], c[..., 0] + c[..., 1], out=np.zeros(c.shape[:-1]), where=(c[..., 0] + c[..., 1]) > 0)

    r0 = named[ref]
    rb0, pb0 = rec(r0.at_counts[boots].sum(1)), prec(r0.at_counts[boots].sum(1))
    out = []
    for name, pt in named.items():
        c = pt.at_counts[boots].sum(1)
        dr = rec(c) - rb0
        dp = prec(c) - pb0
        rr, pp = np.percentile(dr, [2.5, 97.5]), np.percentile(dp, [2.5, 97.5])
        out.append({"name": name, "config": describe(pt.params), "gate": pt.gate, **gate_cost(pt.gate),
                    "onset_sd": pt.at["onset_sd"], "rate_in_range": pt.at["in_range"],
                    "recall": pt.recall, "precision_reviewed": pt.at["precision_reviewed"],
                    "fp_unreviewed": pt.at["fp_unreviewed"], "latency_ms": pt.latency,
                    "useful_recall": pt.at["useful_recall"],
                    "d_recall": pt.recall - r0.recall, "d_recall_ci_lo": float(rr[0]), "d_recall_ci_hi": float(rr[1]),
                    "d_precision": pt.at["precision_reviewed"] - r0.at["precision_reviewed"],
                    "d_precision_ci_lo": float(pp[0]), "d_precision_ci_hi": float(pp[1]),
                    "d_latency_ms": pt.latency - r0.latency})
    return out


def best_params(pt: Point) -> PluginParams:
    """The optimum with Onset Std Dev at the threshold that gives the target rate (to 0.05 SD)."""
    return pt.params.with_(ripple_std=round(pt.at["onset_sd"] * 20) / 20)


def tune(inputs, labels: LabelSet, start: PluginParams, *, rate_per_min: float, scored_from: float,
         latency_max_ms: float | None = None, names: list[str] | None = None, space: dict[str, list] | None = None,
         rounds: int = 3, min_gain: float = 0.005, gates: list[str] = (), compare_with: dict[str, PluginParams] | None = None,
         block_s: float = 60.0, n_boot: int = 1000, pre_ms: float = 20.0, post_ms: float = 0.0,
         progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """The whole study: search, profile, candidate gates, comparisons. Returns tables and the optimum."""
    specs = tuned(names, space)
    ev = Evaluator(inputs, labels, rate_per_min, scored_from, pre_ms=pre_ms, post_ms=post_ms, block_s=block_s,
                   progress=progress)
    best, trace = search(ev, start, specs, latency_max_ms, rounds, min_gain)
    prof = profile(ev, best, specs, latency_max_ms, min_gain)
    named = {"start": ev.evaluate(start)}
    for name, p in (compare_with or {}).items():
        named[name] = ev.evaluate(p)
    named["optimum"] = best
    for g in gates:
        pt = ev.evaluate(best.params, g)
        named[f"optimum + {g}"] = pt
        off = best.params.with_(mov_detect="OFF")
        if best.params.mov_detect != "OFF":
            named[f"optimum, plugin veto off + {g}"] = ev.evaluate(off, g)
    comp = compare(ev, named, "start", n_boot)
    meta = {"scored_from": ev.scored_from, "scored_to": ev.scored_to, "blocks": ev.nb, "block_s": block_s,
            "rate_per_min": rate_per_min, "latency_max_ms": latency_max_ms, "n_sims": ev.n_sims,
            "n_configs": len(ev.memo), "n_labelled_yes": int((ev.lab.label == YES).sum()),
            "n_labelled_no": int((ev.lab.label == NO).sum())}
    return {"best": best, "best_params": best_params(best), "trace": trace, "profile": prof, "compare": comp,
            "meta": meta, "specs": specs}


def write(out: dict[str, Any], folder) -> None:
    """trace.csv, profile.csv, compare.csv, best.toml (a [base] block for a sweep file),
    best_plugin_values.json (what to set in the GUI, categoricals as indices), meta.json."""
    import csv
    import json
    from pathlib import Path

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("trace", "profile", "compare"):
        rows = out[name]
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with open(folder / f"{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, cols)
            w.writeheader()
            w.writerows(rows)
    bp: PluginParams = out["best_params"]
    lines = ["# the optimum from replay-tune, Onset Std Dev at the target rate", "[base]"]
    for k, v in bp.to_dict().items():
        if v is None or (v == "" and k != "notch_hz"):       # an empty notch list means "no notches", not "default"
            continue
        lines.append(f"{k} = {json.dumps(v)}")
    (folder / "best.toml").write_text("\n".join(lines) + "\n")
    (folder / "best_plugin_values.json").write_text(json.dumps(bp.plugin_values(), indent=1))
    meta = dict(out["meta"])
    meta["searched"] = {s.name: [_fmt(v) for v in s.values] for s in out["specs"]}
    (folder / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
