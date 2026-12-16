"""Every parameter the Ripple Detector registers, and what the backtester does with it.

``SPACE`` lists each parameter of ``RippleDetector::registerParameters`` once, with its role:

``tuned``      changes which onsets fire; simulated, and searched by ``replay.tune`` over ``values``
``threshold``  Onset Std Dev: not searched, solved for: every configuration is read at the threshold
               that gives the target trigger rate
``channel``    which channel or stream to read; fixed by the recording (``noise_channel`` is searched
               when the sweep file names candidate channels)
``unit``       a unit conversion (Acc. Scale), fixed by the hardware
``stimulus``   acts after detection (Stim. Lockout): simulated, reported, not searched
``output``     TTL lines and widths
``laser``      the laser driver's transport
``pulse``      Pulse (test) mode, a loop test, not a detector
``display``    adds viewer channels

``tests/test_plugin_space.py`` parses ``registerParameters`` in a ripple-detector checkout and fails
when the plugin has a parameter that is missing here, or when a default or range here no longer
matches the plugin: a new plugin parameter cannot be left out of the search silently.

``values`` are the default search grid, inside the plugin's own ranges; a sweep file can override
them (``[tune.space]``). ``when`` is the condition under which the parameter has any effect, so the
search never spends time on a parameter the current configuration ignores.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .params import PluginParams

ROLES = ("tuned", "threshold", "channel", "unit", "stimulus", "output", "laser", "pulse", "display")


@dataclass(frozen=True)
class Spec:
    name: str
    role: str
    default: Any = None
    range: tuple[float, float] | None = None     # the plugin's min / max, for numbers
    values: tuple = ()
    when: Callable[[PluginParams], bool] = field(default=lambda p: True, compare=False, repr=False)
    when_text: str = ""
    group: str = ""
    note: str = ""


def _method(*m: str) -> Callable[[PluginParams], bool]:
    return lambda p: p.detect_method in m


_SAMPLE = ("Envelope", "TKEO", "Hilbert")
_BAND = lambda p: p.filter == "Band+Notch"  # noqa: E731
_NOISE = lambda p: p.noise_channel is not None  # noqa: E731

SPACE: tuple[Spec, ...] = (
    # ---- detection
    Spec("detect_method", "tuned", "RMS", None, ("RMS", "Envelope", "TKEO", "Hilbert"), group="detection",
         note="Pulse (test) is a loop test and is not searched"),
    Spec("ripple_std", "threshold", 5.0, (0, 9999), group="detection",
         note="solved for the target trigger rate, not searched"),
    Spec("ripple_std_off", "tuned", 2.0, (0, 9999), (0.5, 1.0, 1.5, 2.0, 3.0), _method(*_SAMPLE),
         "Envelope, TKEO, Hilbert", "detection"),
    Spec("time_thresh", "tuned", 10.0, (0, 9999), (0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0), group="detection"),
    Spec("refr_time", "tuned", 140.0, (0, 999999), (20.0, 50.0, 100.0, 140.0, 200.0, 300.0), group="detection"),
    Spec("rms_samples", "tuned", 128, (1, 2048), (8, 16, 32, 64, 128, 256), _method("RMS"), "RMS", "detection",
         "windows restart at every block, so values above the block size act as the block size"),
    Spec("smooth_ms", "tuned", 5.0, (0, 1000), (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0), _method(*_SAMPLE),
         "Envelope, TKEO, Hilbert", "detection"),
    Spec("hilbert_ms", "tuned", 0.0, (0, 100), (0.0, 4.0, 8.0, 12.0), _method("Hilbert"), "Hilbert", "detection",
         "0 = the all-pass IIR transformer"),
    Spec("max_dur", "tuned", 0, (0, 999999), (0, 50, 100, 200), _method(*_SAMPLE), "Envelope, TKEO, Hilbert",
         "detection", "ends an event early, so the refractory period starts sooner"),
    Spec("baseline", "tuned", "Fixed", None, ("Fixed", "Adaptive"), group="baseline"),
    Spec("adapt_tau", "tuned", 60.0, (1, 99999), (5.0, 15.0, 30.0, 60.0, 120.0, 300.0),
         lambda p: p.baseline == "Adaptive", "Baseline Adaptive", "baseline"),
    # ---- in-plugin filter
    Spec("filter", "tuned", "Off", None, ("Off", "Notch", "Band+Notch"), group="filter",
         note="Off and Notch expect an input band-passed upstream"),
    Spec("filt_lo", "tuned", 150.0, (1, 10000), (100.0, 120.0, 140.0, 150.0, 160.0, 180.0), _BAND, "Filter Band+Notch", "filter"),
    Spec("filt_hi", "tuned", 250.0, (2, 10000), (200.0, 225.0, 250.0, 275.0, 300.0), _BAND, "Filter Band+Notch", "filter"),
    Spec("filt_order", "tuned", 2, (1, 6), (1, 2, 3, 4, 6), _BAND, "Filter Band+Notch", "filter"),
    Spec("notch_hz", "tuned", (180.0, 240.0), None, ((), (180.0,), (180.0, 240.0), (120.0, 180.0, 240.0)),
         lambda p: p.filter != "Off", "Filter Notch or Band+Notch", "filter"),
    # ---- noise channel
    Spec("noise_channel", "channel", None, group="noise",
         note="searched over the sweep file's [tune] noise_candidates when the recording holds them"),
    Spec("noise_std", "tuned", 2.0, (0.1, 100), (1.0, 1.5, 2.0, 3.0, 4.0),
         lambda p: p.noise_channel is not None and p.noise_mode in ("Veto", "Both"), "a noise channel, Veto or Both", "noise"),
    Spec("noise_mode", "tuned", "Veto", None, ("Veto", "Subtract", "Both"), _NOISE, "a noise channel", "noise"),
    # ---- movement
    Spec("mov_detect", "tuned", "OFF", None, ("OFF", "ACC m/s2", "ACC"), group="movement",
         note="EMG needs an EMG channel; add it to values when the recording has one"),
    Spec("acc_thresh", "tuned", 1.2, (0.01, 100), (0.6, 1.2, 1.8, 2.4, 3.6, 5.0),
         lambda p: p.mov_detect == "ACC m/s2", "Mov. Detect ACC m/s2", "movement"),
    Spec("acc_window", "tuned", 500.0, (10, 10000), (100.0, 200.0, 500.0, 1000.0, 2000.0),
         lambda p: p.mov_detect == "ACC m/s2", "Mov. Detect ACC m/s2", "movement"),
    Spec("acc_scale", "unit", 1.0, (0.000001, 1000000), group="movement", note="m/s2 per input unit, from the hardware"),
    Spec("mov_std", "tuned", 5.0, (0, 9999), (1.0, 2.0, 3.0, 5.0, 8.0), lambda p: p.legacy_movement,
         "Mov. Detect ACC or EMG", "movement"),
    Spec("min_time_st", "tuned", 5000.0, (0, 999999), (0.0, 100.0, 500.0, 1000.0, 2000.0, 5000.0),
         lambda p: p.legacy_movement, "Mov. Detect ACC or EMG", "movement"),
    Spec("min_time_mov", "tuned", 10.0, (0, 999999), (0.0, 10.0, 50.0, 100.0, 300.0),
         lambda p: p.legacy_movement, "Mov. Detect ACC or EMG", "movement"),
    Spec("mov_input", "channel", group="movement"),
    Spec("mov_source", "channel", group="movement"),
    Spec("mov_channels", "channel", group="movement"),
    # ---- channels, outputs, stimulus
    Spec("ripple_input", "channel"),
    Spec("Ripple_Out", "output"),
    Spec("stim_in", "output", note="records the stimulus controller's trigger, for measured latency"),
    Spec("stim_out", "output"),
    Spec("stim_width", "output"),
    Spec("mov_out", "output"),
    Spec("stim_lockout", "stimulus", 500.0, (0, 60000), note="drops stimuli, not detections: reported as stim_sent"),
    Spec("feature_out", "display"),
    *(Spec(n, "laser") for n in ("laser_trigger", "laser_transport", "laser_host", "laser_udp_port", "laser_port")),
    *(Spec(n, "pulse") for n in ("pulse_sds", "pulse_thresh", "pulse_width", "pulse_lockout")),
)

# Parameters of a ripple-detector branch that is not merged yet: allowed here without the plugin having them
BRANCH_ONLY: dict[str, Spec] = {
    "calib_on": Spec("calib_on", "tuned", "Fixed interval", None, ("Fixed interval", "Immobility"),
                     lambda p: p.mov_detect == "ACC m/s2", "Mov. Detect ACC m/s2", "baseline",
                     "ripple-detector PR 2 (calibrate on immobility); searched only when listed in [tune.space]"),
}

BY_NAME: dict[str, Spec] = {s.name: s for s in SPACE}


def tuned(names: list[str] | None = None, overrides: dict[str, list] | None = None) -> list[Spec]:
    """The searched parameters, in search order, with ``overrides`` (name -> values) applied.
    ``names`` limits the search to those (branch-only parameters included when named)."""
    overrides = overrides or {}
    pool = [s for s in SPACE if s.role == "tuned"]
    if names is not None:
        pool = [BY_NAME.get(n) or BRANCH_ONLY[n] for n in names]
        bad = [s.name for s in pool if s.role != "tuned"]
        if bad:
            raise ValueError(f"not searchable: {bad} (see replay.space.SPACE for their roles)")
    out = []
    for s in pool:
        v = overrides.get(s.name)
        out.append(s if v is None else Spec(s.name, s.role, s.default, s.range, tuple(_norm(s.name, x) for x in v),
                                             s.when, s.when_text, s.group, s.note))
    for n in overrides:
        if n not in {s.name for s in out}:
            raise KeyError(f"[tune.space] names {n!r}, which is not searched (not in the list, or not a tuned parameter)")
    return out


def _norm(name: str, v: Any) -> Any:
    if name == "notch_hz":
        return tuple(float(x) for x in v) if not isinstance(v, str) else tuple(
            float(t) for t in v.replace(";", ",").split(",") if t.strip())
    return v


def coverage() -> dict[str, list[str]]:
    """Parameter names by role (for the report)."""
    out: dict[str, list[str]] = {r: [] for r in ROLES}
    for s in SPACE:
        out[s.role].append(s.name)
    return out


# ------------------------------------------------------------------------------------- the plugin's source
def plugin_parameters(source: str) -> dict[str, dict[str, Any]]:
    """Parse ``RippleDetector::registerParameters`` (the text of RippleDetector.cpp): name -> kind,
    default, min, max (numbers) or choices (categoricals, when written inline)."""
    import re

    i = source.index("::registerParameters()")
    j = source.index("\n}", i)
    body = source[i:j]
    out: dict[str, dict[str, Any]] = {}
    for m in re.finditer(r"add(\w+?)Parameter\s*\(", body):
        kind = m.group(1)
        depth, k = 1, m.end()
        while depth:
            c = body[k]
            if c == '"':
                k = body.index('"', k + 1)       # strings may hold parentheses; no escaped quotes in this file
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            k += 1
        args = [a if a.startswith('"') else re.sub(r"//[^\n]*", "", a).strip() for a in _split_args(body[m.end():k - 1])]
        name = args[1].strip().strip('"')
        rec: dict[str, Any] = {"kind": kind}
        if kind in ("Float", "Int"):
            # scope, name, label, description, [unit,] default, min, max[, step]
            nums = [a for a in args[4:] if not a.strip().startswith('"')]
            vals = [_num(a) for a in nums]
            rec.update({k: v for k, v in zip(("default", "min", "max"), vals) if v is not None})
        elif kind == "Categorical":
            choices = next((a for a in args[4:] if a.strip().startswith("{")), None)
            if choices:
                rec["choices"] = tuple(c.strip().strip('"') for c in choices.strip()[1:-1].split(","))
        out[name] = rec
    return out


def _num(a: str) -> float | None:
    try:
        return float(a.rstrip("f"))
    except ValueError:
        return None          # a named constant (a port number ...)


def _split_args(s: str) -> list[str]:
    args, depth, cur, k = [], 0, [], 0
    while k < len(s):
        c = s[k]
        if c == '"':
            e = s.index('"', k + 1)
            cur.append(s[k:e + 1])
            k = e + 1
            continue
        if c in "({":
            depth += 1
        elif c in ")}":
            depth -= 1
        if c == "," and depth == 0:
            args.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        k += 1
    args.append("".join(cur))
    # adjacent string literals across lines ("a \<newline>b") are one argument already; join "a" "b" pieces
    return [a.strip() for a in args]
