"""Turn a recorded session into a recording Open Ephys can play back through the real plugin.

The File Reader plays **one stream** of a Binary-format recording (structure.oebin), and the plugin's
accelerometer veto reads its movement channels from a stream. A session as recorded has the ripple
band on a 30 kHz stream and the accelerometer on a 100 Hz IMU stream, which the File Reader cannot
play together. ``export_for_file_reader`` writes one 30 kHz stream holding exactly what the plugin
needs (Ripple Input, Noise Input, extra channels, and the accelerometer axes held from one IMU sample
to the next, as the plugin would have had them by each sample's time), plus:

``replay_export.json``  the channel map, the plugin parameters re-pointed at the new channels (names and
                        the 1-based indices settings.xml uses), and the original clock: playback sample
                        ``i`` is recording time ``times[i]``, so triggers from a rerun score against the
                        session's labels.
``<name>.toml``         a sweep file on the export, for ``replay-backtest`` / ``replay-compare`` /
                        ``replay-versus``: the simulation runs on exactly the samples the GUI plays.

Then: point a File Reader at the export's structure.oebin, chain File Reader -> Ripple Detector ->
Record Node, save the chain from the GUI once, and ``replay-rerun <name>.toml --chain chain.xml``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .data import Inputs
from .params import PluginParams

STREAM = "ReplayStream"
ACC_NAMES = ("ACC_X", "ACC_Y", "ACC_Z")
UV_PER_BIT = 0.195            # the GLANCE broadband stream's bit_volts: int16 round-trips its samples
ACC_PER_BIT = 0.001           # m/s^2 per bit: +-32 m/s^2


def held_acc(inputs: Inputs) -> np.ndarray:
    """Each accelerometer axis at every detection sample: the last IMU sample at or before that
    sample's time (causal hold; before the first IMU sample, the first one)."""
    if inputs.acc is None or inputs.acc_t is None:
        raise ValueError("inputs have no accelerometer")
    ts = inputs.times(np.arange(inputs.signal.size))
    k = np.searchsorted(inputs.acc_t, ts, "right") - 1
    return np.asarray(inputs.acc, np.float32)[np.clip(k, 0, len(inputs.acc_t) - 1)]


def export_for_file_reader(inputs: Inputs, params: PluginParams, out: str | Path, name: str = "replay_export",
                           labels: list[str] = (), first_sample: int | None = None) -> dict[str, Any]:
    """Write ``out/Record Node 1/experiment1/recording1`` (Binary format) and the manifest and sweep
    file beside it. ``labels``: label files for the sweep file, as it should name them. Returns the
    manifest."""
    out = Path(out)
    rec = out / "Record Node 1" / "experiment1" / "recording1"
    cont = rec / "continuous" / f"File_Reader-1.{STREAM}"
    cont.mkdir(parents=True, exist_ok=True)

    cols: list[tuple[str, np.ndarray, float, str]] = [(params.ripple_input or "RIPPLE", inputs.signal, UV_PER_BIT, "uV")]
    if params.noise_channel and inputs.noise is not None:
        cols.append((params.noise_channel, inputs.noise, UV_PER_BIT, "uV"))
    for k, v in inputs.extra.items():
        if k not in {c[0] for c in cols}:
            cols.append((k, v, UV_PER_BIT, "uV"))
    acc_names: tuple[str, ...] = ()
    if params.acc_veto and inputs.acc is not None:
        h = held_acc(inputs) * np.float32(params.acc_scale)      # in m/s^2, so the rerun uses acc_scale 1
        acc_names = ACC_NAMES[: h.shape[1]]
        cols += [(nm, h[:, j], ACC_PER_BIT, "m/s2") for j, nm in enumerate(acc_names)]
    n = inputs.signal.size
    # int16, interleaved, in chunks (a session is ~50 M samples)
    with open(cont / "continuous.dat", "wb") as fh:
        step = 1 << 20
        for a in range(0, n, step):
            blk = np.column_stack([np.clip(np.round(np.asarray(c[1][a:a + step], np.float64) / c[2]), -32768, 32767)
                                   for c in cols]).astype("<i2")
            fh.write(blk.tobytes())
    s0 = int(round(inputs.t0 * inputs.fs)) if first_sample is None else int(first_sample)
    np.save(cont / "sample_numbers.npy", s0 + np.arange(n, dtype=np.int64))    # gap-free: what the plugin processed
    np.save(cont / "timestamps.npy", (s0 + np.arange(n)) / inputs.fs)
    oebin = {"GUI version": "1.0.2", "continuous": [{
        "folder_name": f"File_Reader-1.{STREAM}/", "sample_rate": float(inputs.fs), "source_processor_name": "File Reader",
        "source_processor_id": 1, "stream_name": STREAM, "recorded_processor": "Record Node", "recorded_processor_id": 1,
        "num_channels": len(cols),
        "channels": [{"channel_name": c[0], "description": "replay export", "identifier": "", "history": "",
                      "bit_volts": c[2], "units": c[3]} for c in cols]}], "events": [], "spikes": []}
    (rec / "structure.oebin").write_text(json.dumps(oebin, indent=1))

    names = [c[0] for c in cols]
    rp = params.with_(mov_channels=acc_names, acc_scale=1.0) if acc_names else params
    plugin = rp.plugin_values()
    plugin["ripple_input"] = names.index(rp.ripple_input) + 1 if rp.ripple_input in names else 0
    plugin["noise_channel"] = names.index(rp.noise_channel) + 1 if rp.noise_channel in names else 0
    plugin["mov_channels"] = ",".join(acc_names)
    # the original clock, compressed: (playback index, recording time) at the start of every run of
    # evenly spaced samples
    if inputs.t is None:
        segments = [[0, float(inputs.t0)]]
    else:
        br = np.r_[0, np.flatnonzero(np.abs(np.diff(inputs.t) * inputs.fs - 1) > 0.5) + 1]
        segments = [[int(i), float(inputs.t[i])] for i in br]
    manifest = {"source": inputs.source, "fs": float(inputs.fs), "n_samples": int(n), "first_sample": s0,
                "stream": STREAM, "channels": names, "recording": str(rec),
                "params": rp.to_dict(), "plugin_values": plugin, "clock_segments": segments,
                "note": "Playback is gap-free; the original recording time of playback index i is "
                        "t_seg + (i - i_seg) / fs from the last clock segment at or before i."}
    (out / "replay_export.json").write_text(json.dumps(manifest, indent=1, default=str))
    toml = [f"# replay export of {inputs.source}: one stream the File Reader plays, the plugin's channels only", "",
            f'name = "{name}"', "", "[recording]", f'path = "{rec.resolve().as_posix()}"', f'stream = "{STREAM}"',
            'export = "replay_export.json"   # playback sample -> original recording time', "", "[labels]",
            "files = [" + ", ".join(f'"{f}"' for f in labels) + "]", "exhaustive = false", "", "[base]"]
    for k, v in rp.to_dict().items():
        if v is None or v == "":
            continue
        toml.append(f"{k} = " + (f'"{v}"' if isinstance(v, str) else str(v).lower() if isinstance(v, bool) else repr(v)))
    toml += ["", "[scoring]", "pre_ms = 20", "post_ms = 0", ""]
    (out / f"{name}.toml").write_text("\n".join(toml))
    return manifest


def playback_times(manifest: dict[str, Any], idx: np.ndarray) -> np.ndarray:
    """Original recording time of playback sample indices (``manifest['clock_segments']``)."""
    seg = np.array(manifest["clock_segments"], float)
    idx = np.asarray(idx, float)
    k = np.searchsorted(seg[:, 0], idx, "right") - 1
    return seg[k, 1] + (idx - seg[k, 0]) / manifest["fs"]
