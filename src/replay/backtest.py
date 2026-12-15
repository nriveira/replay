"""One backtest: simulate the plugin on a recording's inputs, apply prototype vetoes, score against labels."""
from __future__ import annotations

from dataclasses import replace
from typing import Iterable

import numpy as np

from .data import Inputs
from .groundtruth import LabelSet
from .params import PluginParams
from .plugin_sim import SimResult, simulate
from .prototypes import Prototype
from .scoring import Score, score


def run_sim(inputs: Inputs, params: PluginParams, **kw) -> SimResult:
    """Simulate on ``inputs``; ``kw`` goes to ``plugin_sim.simulate`` (e.g. ``baseline``). When the
    recording skips sample numbers, the accelerometer is put on the plugin's gap-free clock and each
    decision's ``time_s`` and ``recording_sample`` come from the recording's own clock."""
    acc_t = inputs.acc_t
    if inputs.t is not None and acc_t is not None:
        acc_t = inputs.contiguous_time(acc_t)
    sim = simulate(inputs.signal, inputs.fs, params, noise=inputs.noise, acc=inputs.acc, acc_fs=inputs.acc_fs,
                   acc_t=acc_t, t0=inputs.t0, **kw)
    for d in sim.decisions:
        d["time_s"] = float(inputs.times(d["sample_number"]))
        d["recording_sample"] = int(round(d["time_s"] * inputs.fs))
        d["recording_decided_sample"] = int(round(float(inputs.times(min(d["decided_sample"], inputs.signal.size - 1)))
                                                  * inputs.fs))
    return sim


def apply_prototypes(sim: SimResult, inputs: Inputs, prototypes: Iterable[Prototype]) -> SimResult:
    """A copy of ``sim`` whose decisions also carry the prototypes' vetoes (named after the prototype)."""
    rows = [dict(d) for d in sim.decisions]
    for proto in prototypes:
        veto = np.asarray(proto.fn(sim, inputs), bool)
        for d, v in zip(rows, veto):
            if v:
                d["veto"] = "+".join(x for x in (d["veto"], proto.name) if x)
                d["decision"] = "vetoed"
                d["stim_sent"] = 0
    return replace(sim, decisions=rows)


def run(inputs: Inputs, params: PluginParams, labels: LabelSet, prototypes: Iterable[Prototype] = (),
        pre_ms: float = 20.0, post_ms: float = 0.0, scored_from: float | None = None) -> tuple[SimResult, Score]:
    """Simulate and score. ``scored_from`` (recording time) must not be before this configuration's
    calibration end; give it when several configurations are compared, so they are scored on one span."""
    sim = simulate_with(inputs, params, prototypes)
    return sim, score_sim(sim, labels, pre_ms, post_ms, scored_from)


def simulate_with(inputs: Inputs, params: PluginParams, prototypes: Iterable[Prototype] = ()) -> SimResult:
    sim = run_sim(inputs, params)
    protos = list(prototypes)
    return apply_prototypes(sim, inputs, protos) if protos else sim


def score_sim(sim: SimResult, labels: LabelSet, pre_ms: float = 20.0, post_ms: float = 0.0,
              scored_from: float | None = None) -> Score:
    start = sim.scored_span_s[0]
    if scored_from is not None:
        if scored_from < start - 1e-9:
            raise ValueError(f"scored_from {scored_from:.3f} s is inside this configuration's calibration (ends {start:.3f} s)")
        start = scored_from
    sc = score(sim.decisions, labels, scored_from=start, scored_to=sim.scored_span_s[1], pre_ms=pre_ms, post_ms=post_ms)
    sc.metrics.update({f"delay_{k}_ms": v for k, v in sim.delays_ms.items()})
    sc.metrics["calib_s"] = sim.calib_elapsed_s
    return sc
