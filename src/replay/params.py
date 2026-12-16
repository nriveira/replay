"""The Ripple Detector plugin's parameters, under the names the plugin saves them with.

``PluginParams`` is the one object that travels around the loop: it is read from a recording's
``settings.xml`` (what the plugin actually ran with), swept by ``replay.sweep``, simulated by
``replay.plugin_sim`` and pushed back into Open Ephys by ``replay.openephys``. Field names are the
plugin's parameter names (``ripple_std``, ``time_thresh`` ...) so a value can be copied between the
GUI, settings.xml, the decision log header and a results table without translation.

Defaults are the plugin's defaults (``registerParameters`` in ``Source/RippleDetector.cpp``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

# Categorical parameters: the plugin saves either the index or the text, depending on the GUI version.
CHOICES: dict[str, tuple[str, ...]] = {
    "detect_method": ("RMS", "Envelope", "TKEO", "Hilbert", "Pulse (test)"),
    "filter": ("Off", "Notch", "Band+Notch"),
    "noise_mode": ("Veto", "Subtract", "Both"),
    "baseline": ("Fixed", "Adaptive"),
    "mov_detect": ("OFF", "ACC", "EMG", "ACC m/s2"),
    "calib_on": ("Fixed interval", "Immobility"),
}

CALIBRATION_SECONDS = 20.0      # CALIBRATION_DURATION_SECONDS in the plugin
CALIBRATION_GUARD_SECONDS = 0.1  # Calibrate On Immobility: left out after each moving block


@dataclass(frozen=True)
class PluginParams:
    # detection
    detect_method: str = "RMS"
    ripple_std: float = 5.0          # Onset Std Dev
    ripple_std_off: float = 2.0      # Offset Std Dev (Envelope, TKEO, Hilbert)
    time_thresh: float = 10.0        # ms above the onset threshold before an event
    refr_time: float = 140.0         # ms; RMS: from the onset, others: from the offset
    rms_samples: int = 128           # in samples of the detection stream
    smooth_ms: float = 5.0
    hilbert_ms: float = 0.0          # 0 = all-pass IIR transformer, > 0 = FIR of this length
    max_dur: int = 0                 # ms, 0 = no limit
    baseline: str = "Fixed"
    adapt_tau: float = 60.0          # s
    calib_on: str = "Fixed interval"  # PR 2 of ripple-detector; "Immobility" needs mov_detect "ACC m/s2"
    # in-plugin causal filter
    filter: str = "Off"
    filt_lo: float = 150.0
    filt_hi: float = 250.0
    filt_order: int = 2
    notch_hz: tuple[float, ...] = (180.0, 240.0)
    stim_lockout: float = 500.0      # ms after a sent stimulus in which further ones are dropped
    # noise channel
    noise_std: float = 2.0
    noise_mode: str = "Veto"
    # movement. ACC m/s2: the absolute accelerometer veto. ACC / EMG: the original detector's gate,
    # RMS of the movement signal against mean + mov_std SD from calibration, with hold times
    mov_detect: str = "OFF"
    acc_thresh: float = 1.2          # m/s^2
    acc_window: float = 500.0        # ms
    acc_scale: float = 1.0
    mov_std: float = 5.0             # ACC / EMG: threshold in calibration SDs
    min_time_st: float = 5000.0      # ACC / EMG: ms below threshold before detection resumes
    min_time_mov: float = 10.0       # ACC / EMG: ms above threshold before detection is blocked
    # channels, by name; resolved against the recording by replay.data
    ripple_input: str | None = None
    noise_channel: str | None = None
    mov_channels: tuple[str, ...] = ()
    # not a plugin parameter: what the GUI's buffer gives the plugin per call, in detection samples
    block_size: int = 1024

    def __post_init__(self) -> None:
        for name, choices in CHOICES.items():
            if name in {f.name for f in fields(self)}:
                v = getattr(self, name)
                if v not in choices:
                    raise ValueError(f"{name} must be one of {choices}, not {v!r}")
        if self.detect_method == "Pulse (test)":
            raise ValueError("Pulse (test) is a loop test, not a detector; replay does not simulate it")
        if self.block_size < 1:
            raise ValueError("block_size must be at least 1")

    # ------------------------------------------------------------------ conversions
    def with_(self, **kw: Any) -> "PluginParams":
        return replace(self, **coerce(kw))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["notch_hz"] = ", ".join(f"{v:g}" for v in self.notch_hz)
        d["mov_channels"] = ",".join(self.mov_channels)
        return d

    def plugin_values(self) -> dict[str, Any]:
        """The values to set in the GUI (``replay.openephys``): categoricals as their index,
        everything that is not a plugin parameter left out."""
        out = {}
        for k, v in self.to_dict().items():
            if k in ("block_size", "ripple_input", "noise_channel", "mov_channels"):
                continue
            out[k] = CHOICES[k].index(v) if k in CHOICES else v
        return out

    @property
    def noise_vetoes(self) -> bool:
        return self.noise_channel is not None and self.noise_mode in ("Veto", "Both")

    @property
    def noise_subtracts(self) -> bool:
        return self.noise_channel is not None and self.noise_mode in ("Subtract", "Both")

    @property
    def acc_veto(self) -> bool:
        return self.mov_detect == "ACC m/s2"

    @property
    def legacy_movement(self) -> bool:
        """The original ACC / EMG gate (calibrated SD threshold, hold times)."""
        return self.mov_detect in ("ACC", "EMG")

    @classmethod
    def from_plugin(cls, values: dict[str, Any], **override: Any) -> "PluginParams":
        """From a ``{parameter: value}`` dict as settings.xml stores it (strings, indices); unknown
        keys (laser, TTL lines, pulse test ...) are ignored."""
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in values.items() if k in known}
        kw.update(override)
        return cls(**coerce(kw))

    @classmethod
    def from_settings_xml(cls, rec_dir: str | Path, stream: str | None = None, **override: Any) -> "PluginParams":
        """What the plugin ran with, from the settings.xml next to (or above) a recording.
        Needs ephys-core (``ephys_core.io.oe_processor_params``)."""
        from ephys_core.io import oe_processor_params

        procs = oe_processor_params(Path(rec_dir))
        rd = {k: v for k, v in procs.items() if "ripple" in k.lower()}
        if not rd:
            raise LookupError(f"no Ripple Detector in the settings.xml of {rec_dir}")
        streams = next(iter(rd.values()))
        if stream is None:
            # the stream that detects: the first with a ripple input other than None
            stream = next((s for s, p in streams.items() if str(p.get("ripple_input", "")).lower() not in ("", "none")),
                          next(iter(streams)))
        if stream not in streams:
            raise LookupError(f"the Ripple Detector has no stream {stream!r}; it has {sorted(streams)}")
        return cls.from_plugin(streams[stream], **override)


def _choice(name: str, v: Any) -> str:
    choices = CHOICES[name]
    if isinstance(v, str):
        s = v.strip()
        for c in choices:
            if c.lower() == s.lower():
                return c
        try:
            return choices[int(float(s))]
        except (ValueError, IndexError):
            raise ValueError(f"{name}: {v!r} is not one of {choices}") from None
    return choices[int(v)]


def coerce(kw: dict[str, Any]) -> dict[str, Any]:
    """Turn settings.xml strings and indices into the dataclass's types."""
    types = {f.name: f.type for f in fields(PluginParams)}
    out: dict[str, Any] = {}
    for k, v in kw.items():
        if k not in types:
            raise KeyError(f"unknown plugin parameter {k!r}")
        if k in CHOICES:
            out[k] = _choice(k, v)
        elif k == "notch_hz":
            if isinstance(v, str):
                toks = v.replace(";", ",").replace(" ", ",").split(",")
                out[k] = tuple(float(t) for t in toks if t.strip() and float(t) > 0)
            else:
                out[k] = tuple(float(t) for t in v)
        elif k == "mov_channels":
            out[k] = tuple(t.strip() for t in v.split(",") if t.strip()) if isinstance(v, str) else tuple(v)
        elif k in ("ripple_input", "noise_channel"):
            # settings.xml stores these as 1-based channel indices, "0" meaning none (the decision log
            # header says "noise channel none" for noise_channel="0"); names pass through unchanged and
            # replay.data resolves a remaining index against the stream's channels
            s_ = "" if v is None else str(v).strip()
            out[k] = None if s_.lower() in ("", "none", "0", "-1") else s_
        elif types[k] in ("int", int):
            out[k] = int(round(float(v)))
        elif types[k] in ("float", float):
            out[k] = float(v)
        else:
            out[k] = v
    return out
