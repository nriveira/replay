"""What the plugin would have seen: channels of a recording on the detection stream's clock.

``Inputs`` is plain arrays, so tests and synthetic studies build it directly. ``Inputs.from_recording``
reads an Open Ephys recording through ephys-core (memory-mapped, the drive found through
``ephys_core.paths``), picks the plugin's channels by name, and puts an accelerometer stream from
another stream (the GLANCE IMU) on the same clock.

Recordings are named relative to the data root (``ephys_core.paths.data("U1/...")``); no absolute data
paths appear in code or configs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .params import PluginParams


@dataclass
class Inputs:
    signal: np.ndarray                       # Ripple Input, µV, at fs
    fs: float
    t0: float = 0.0                          # recording time of sample 0, s
    noise: np.ndarray | None = None          # Noise Input, same samples
    acc: np.ndarray | None = None            # (m, k) accelerometer axes, the plugin's input units
    acc_fs: float | None = None
    acc_t: np.ndarray | None = None          # s, same clock as t0
    extra: dict[str, np.ndarray] = field(default_factory=dict)   # more channels at fs, for prototype features
    source: str = ""
    t: np.ndarray | None = None              # recording time of every sample, when sample numbers skip (else t0 + i / fs)
    imu: dict[str, np.ndarray] | None = None  # 'acc' (n, 3) m/s^2, 'gyro' (n, 3) deg/s, for movement gates (replay.movement)
    imu_t: np.ndarray | None = None          # s, recording clock
    imu_fs: float | None = None

    def __post_init__(self) -> None:
        if self.t is not None and self.t.size != self.signal.size:
            raise ValueError("t must give one time per sample")

    def times(self, idx: np.ndarray | int) -> np.ndarray:
        """Recording time of sample indices: through ``t`` when the recording has gaps."""
        idx = np.asarray(idx)
        return self.t[idx] if self.t is not None else self.t0 + idx / self.fs

    def index_of(self, sample_numbers: np.ndarray) -> np.ndarray:
        """Recording sample numbers (``t * fs``, as the decision log and TTL events give them) -> indices
        into ``signal``; -1 outside it."""
        sn = np.asarray(sample_numbers, np.int64)
        if self.t is None:
            idx = sn - int(round(self.t0 * self.fs))
        else:
            rec = np.round(self.t * self.fs).astype(np.int64)
            idx = np.searchsorted(rec, sn)
            idx = np.where((idx < rec.size) & (rec[np.minimum(idx, rec.size - 1)] == sn), idx, -1)
        return np.where((idx >= 0) & (idx < self.signal.size), idx, -1)

    def contiguous_time(self, rec_t: np.ndarray) -> np.ndarray:
        """Recording times -> the gap-free clock ``t0 + i / fs`` the plugin (and the simulation) runs on.
        The plugin never sees a gap in sample numbers: it processes the samples it gets."""
        if self.t is None:
            return np.asarray(rec_t, float)
        return np.interp(rec_t, self.t, self.t0 + np.arange(self.t.size) / self.fs)

    @property
    def duration_s(self) -> float:
        return self.signal.size / self.fs

    def window(self, t0: float, t1: float) -> "Inputs":
        """The inputs between two recording times; acquisition (and calibration) restarts at t0."""
        i0 = max(0, int(round((t0 - self.t0) * self.fs)))
        i1 = min(self.signal.size, int(round((t1 - self.t0) * self.fs)))
        cut = lambda a: None if a is None else a[i0:i1]
        acc, acc_t = self.acc, self.acc_t
        if acc is not None and acc_t is not None:
            m = (acc_t >= t0) & (acc_t < t1)
            acc, acc_t = acc[m], acc_t[m]
        t0_new = float(self.t[i0]) if self.t is not None and i0 < self.t.size else self.t0 + i0 / self.fs
        return Inputs(self.signal[i0:i1], self.fs, t0_new, cut(self.noise), acc, self.acc_fs, acc_t,
                      {k: v[i0:i1] for k, v in self.extra.items()}, self.source, cut(self.t))

    @classmethod
    def from_recording(cls, rec: str | Path, params: PluginParams, stream: str | None = None,
                       acc_stream: str | None = None, extra_channels: tuple[str, ...] = (),
                       t_range: tuple[float, float] | None = None) -> "Inputs":
        """Load the channels ``params`` names (``ripple_input``, ``noise_channel``, ``mov_channels``) from an
        Open Ephys recording. ``rec`` is relative to the ephys-core data root unless absolute.
        ``acc_stream``: the stream holding ``mov_channels`` when it is not ``stream`` (e.g. ``IMUStream-A``)."""
        from ephys_core import paths
        from ephys_core.io import load

        path = Path(rec)
        if not path.is_absolute():
            path = paths.data(str(rec))
        if params.ripple_input is None:
            raise ValueError("params.ripple_input names no channel; set it (PluginParams.with_(ripple_input=...))")
        ts = load(path, stream=stream)
        lo, hi = 0, ts.t.size
        if t_range is not None:
            lo, hi = (int(v) for v in np.searchsorted(ts.t, t_range))

        def resolve(name: str) -> str:
            # a 1-based index as settings.xml stores it -> that channel of the stream the plugin read
            if name not in ts.names and name.isdigit() and 1 <= int(name) <= len(ts.names):
                return ts.names[int(name) - 1]
            return name

        params = params.with_(ripple_input=resolve(params.ripple_input),
                              noise_channel=resolve(params.noise_channel) if params.noise_channel else None)

        def chan(name: str) -> np.ndarray:
            if name not in ts.names:
                raise KeyError(f"{name!r} is not a channel of {path} ({stream or 'first stream'}); it has {ts.names[:8]}...")
            return np.asarray(ts.channel(name)[lo:hi], np.float32)

        sig = chan(params.ripple_input)
        noise = chan(params.noise_channel) if params.noise_channel else None
        extra = {c: chan(c) for c in extra_channels}
        acc = acc_t = acc_fs = None
        if params.mov_channels:
            src = load(path, stream=acc_stream) if acc_stream else ts
            missing = [c for c in params.mov_channels if c not in src.names]
            if missing:
                raise KeyError(f"movement channels {missing} are not in {acc_stream or 'the stream'}")
            m = (src.t >= ts.t[lo]) & (src.t <= ts.t[hi - 1])
            acc = np.column_stack([np.asarray(src.channel(c))[m] for c in params.mov_channels]).astype(np.float32)
            acc_t, acc_fs = src.t[m], float(src.fs)
        t = np.asarray(ts.t[lo:hi], float)
        # GLANCE recordings skip sample numbers now and then (19 times, 0.37 s in all, on 2026-12-10); keep
        # the true times so decisions land on the labels' clock, else drop the array
        regular = t.size < 2 or abs((t[-1] - t[0]) * float(ts.fs) - (t.size - 1)) < 0.5
        imu = imu_t = imu_fs = None
        if acc_stream:
            # the headstage IMU's accelerometer and gyroscope, for candidate movement gates (replay.movement)
            src = load(path, stream=acc_stream)
            pick = {k: [next((c for c in src.names if c.upper().endswith(f"{k}_{ax}")), None) for ax in "XYZ"]
                    for k in ("ACC", "GYR")}
            if all(all(v) for v in pick.values()):
                m = (src.t >= ts.t[lo]) & (src.t <= ts.t[hi - 1])
                imu = {name: np.column_stack([np.asarray(src.channel(c))[m] for c in pick[k]]).astype(np.float64)
                       for name, k in (("acc", "ACC"), ("gyro", "GYR"))}
                imu_t, imu_fs = np.asarray(src.t[m], float), float(src.fs)
        return cls(sig, float(ts.fs), float(t[0]), noise, acc, acc_fs, acc_t, extra, str(path), None if regular else t,
                   imu=imu, imu_t=imu_t, imu_fs=imu_fs)
