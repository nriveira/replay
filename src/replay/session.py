"""Read what a recording session says about the closed loop that ran, and turn it into a sweep file.

An Open Ephys session folder already holds everything needed to set the simulation up the way the
plugin actually ran: settings.xml has the Ripple Detector's parameters per stream, the signal chain
(which processors sat before the plugin, which Record Node saw the data after them), and the GUI's
audio buffer; structure.oebin has each stream's channel names and rate; the session folder holds the
plugin's decision logs; the Record Node's events hold the plugin's TTL output. ``scan_session`` collects
it, ``SessionScan.recommend`` picks the Record Node, streams, channel names and block size, with a
warning for every place where the recording cannot reproduce what the plugin saw, and
``SessionScan.config_toml`` writes the sweep file (``replay-init``).

Nothing here loads samples: it reads XML, JSON and file names, so it runs on a cold drive in a second.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .params import CHOICES, PluginParams, coerce

RIPPLE = "ripple detector"


@dataclass
class Stream:
    node: str                    # Record Node id
    name: str                    # e.g. BroadbandStream-B
    fs: float
    channels: list[str]
    folder: Path                 # the continuous/<...> folder
    source: str = ""             # the processor that made it (GLANCE Neuro ...)


@dataclass
class Detector:
    """One Ripple Detector stream as settings.xml saved it."""
    node_id: str
    stream: str
    raw: dict[str, str]                      # PARAMETERS attributes, as saved
    processor: dict[str, str]                # PROCESSOR_PARAMETERS (stim lockout, laser ...)
    settings: Path

    @property
    def active(self) -> bool:
        """Enabled, and detecting on a channel (not the IMU stream's placeholder)."""
        return self.raw.get("enable_stream", "1") != "0" and str(self.raw.get("ripple_input", "0")).strip() not in ("", "0")


@dataclass
class Recommendation:
    record_node: Path
    stream: str
    acc_stream: str | None
    params: PluginParams
    block_size_note: str
    sees_plugin_input: bool                  # the Record Node is downstream of everything before the plugin
    upstream: list[dict[str, Any]]           # processors on the plugin's path before it (ephys-core's summary)
    defaulted: list[str]                     # plugin parameters missing from settings.xml (older build): defaults used
    warnings: list[str] = field(default_factory=list)


@dataclass
class SessionScan:
    path: Path
    streams: list[Stream]
    detectors: list[Detector]
    audio: dict[str, str]
    decision_logs: list[Path]
    ttl_folders: list[Path]
    videos: list[Path]
    gui_version: str = ""

    # ------------------------------------------------------------------ choice
    def detector(self, stream: str | None = None) -> Detector:
        cands = [d for d in self.detectors if (stream is None or d.stream == stream)]
        act = [d for d in cands if d.active]
        if not (act or cands):
            raise LookupError(f"no Ripple Detector{' on ' + stream if stream else ''} in the settings.xml under {self.path}")
        return (act or cands)[0]

    def recommend(self, stream: str | None = None) -> Recommendation:
        det = self.detector(stream)
        warnings: list[str] = []
        nodes = sorted({s.node for s in self.streams if s.name == det.stream})
        if not nodes:
            raise LookupError(f"no Record Node recorded {det.stream}, the stream the plugin detected on")
        # prefer a Record Node downstream of the plugin: it recorded what the plugin's input was
        chains = {n: _chain(self._node_dir(n), det.stream) for n in nodes}
        def after_plugin(n: str) -> bool:
            return any(p["on_path"] and RIPPLE in p["name"].lower() for p in chains[n])
        node = next((n for n in nodes if after_plugin(n)), nodes[0])
        chain = chains[node]
        sees = after_plugin(node)
        upstream = []
        for p in chain:
            if RIPPLE in p["name"].lower() and p.get("on_path"):
                break
            if p.get("on_path") and not p.get("recorder"):
                upstream.append({k: p.get(k) for k in ("name", "node_id", "summary", "alters")})
        if not sees:
            alt = [p["name"] for p in upstream if p.get("alters")]
            warnings.append(f"Record Node {node} is not downstream of the Ripple Detector: it did not record the plugin's "
                            f"input" + (f" (the plugin's input also went through {', '.join(alt)})" if alt else ""))
        else:
            for p in upstream:
                if p.get("alters"):
                    warnings.append(f"the plugin's input went through {p['name']} {p['node_id']} ({p['summary']}); Record Node "
                                    f"{node} recorded after it, so the simulation sees the same samples. Leave the in-plugin "
                                    f"filter as saved, do not add {p['name']}'s filter again.")
        st = next(s for s in self.streams if s.node == node and s.name == det.stream)

        # parameters: as saved; channels by name; missing keys (older plugin build) at the plugin default
        known = {f for f in PluginParams.__dataclass_fields__}
        raw = {k: v for k, v in det.raw.items() if k in known}
        raw.update({k: v for k, v in det.processor.items() if k in known})
        defaulted = sorted(k for k in known - set(raw) if k not in ("block_size", "ripple_input", "noise_channel",
                                                                     "mov_channels"))
        if any(k in defaulted for k in ("filter", "noise_mode", "acc_thresh")):
            warnings.append("settings.xml lacks parameters newer plugin builds save (" + ", ".join(
                k for k in defaulted if k in ("filter", "noise_mode", "hilbert_ms", "acc_thresh", "calib_on")) +
                "): an older build ran; replay uses the plugin defaults for them, which for that build means "
                "'not there' (no in-plugin filter, noise veto, accelerometer veto)")
        raw["ripple_input"] = _channel(det.raw.get("ripple_input"), st.channels, "ripple_input", warnings)
        raw["noise_channel"] = _channel(det.raw.get("noise_channel"), st.channels, "noise_channel", warnings)
        params = PluginParams.from_plugin(raw)
        if params.mov_detect in ("ACC", "EMG"):
            warnings.append(f"movement mode {params.mov_detect} is not simulated (MANIFEST §6); its veto is left out")

        # the accelerometer stream: same Record Node, holds every mov_channel
        acc_stream = None
        if params.acc_veto:
            have = [s for s in self.streams if s.node == node and all(c in s.channels for c in params.mov_channels)]
            if have:
                acc_stream = have[0].name
            else:
                warnings.append(f"no stream of Record Node {node} has the movement channels {list(params.mov_channels)}")

        # block size: the GUI's audio buffer drives processing; per call the plugin gets buffer x fs / audio rate
        block, note = 1024, "replay default; no AUDIO element in settings.xml"
        try:
            buf, rate = float(self.audio["bufferSize"]), float(self.audio["sampleRate"])
            block = max(1, int(round(buf * st.fs / rate)))
            note = (f"audio buffer {buf:g} samples at {rate:g} Hz -> about {block} samples of {st.fs:g} Hz per block; "
                    f"a source that delivers in its own packets can make blocks larger: check with replay-compare --ttl")
        except (KeyError, ValueError):
            pass
        params = params.with_(block_size=block)

        if not self.decision_logs:
            warnings.append("no decision log in the session folder (plugin build before the log): fidelity can only be "
                            "checked against the plugin's TTL output (replay-compare --ttl)")
        if params.detect_method == "RMS" and block < params.rms_samples:
            warnings.append(f"RMS windows restart every block: with {block}-sample blocks the {params.rms_samples}-sample "
                            f"window is cut to {block}; the block size decides this run's feature")
        return Recommendation(self._node_dir(node), det.stream, acc_stream, params, note, sees, upstream, defaulted, warnings)

    def _node_dir(self, node: str) -> Path:
        return self.path / f"Record Node {node}"

    # ------------------------------------------------------------------ output
    def summary(self, rec: Recommendation | None = None) -> str:
        rec = rec or self.recommend()
        lines = [f"session {self.path}" + (f" (Open Ephys {self.gui_version})" if self.gui_version else "")]
        for s in self.streams:
            lines.append(f"  Record Node {s.node}: {s.name} {s.fs:g} Hz, {len(s.channels)} ch")
        for d in self.detectors:
            lines.append(f"  Ripple Detector {d.node_id} on {d.stream}: {'active' if d.active else 'idle'}")
        lines.append(f"  decision logs: {len(self.decision_logs)}, plugin TTL folders: {len(self.ttl_folders)}, "
                     f"videos: {len(self.videos)}")
        p = rec.params
        lines.append(f"-> Record Node {rec.record_node.name.split()[-1]}, {rec.stream}"
                     + (f", accelerometer {rec.acc_stream}" if rec.acc_stream else ""))
        lines.append(f"   {p.detect_method}, onset {p.ripple_std:g} SD, time thresh {p.time_thresh:g} ms, "
                     f"input {p.ripple_input}, noise {p.noise_channel or 'none'}, filter {p.filter}, baseline {p.baseline}, "
                     f"movement {p.mov_detect}, block {p.block_size}")
        for w in rec.warnings:
            lines.append(f"   ! {w}")
        return "\n".join(lines)

    def config_toml(self, name: str, rec: Recommendation | None = None, labels: list[str] = (),
                    data_root: Path | None = None, extra_channels: list[str] = ()) -> str:
        """A sweep file that reproduces the run as it happened (``from_settings = true`` plus the
        resolved channel names and block size), with an empty ``[sweep]`` table to fill in."""
        rec = rec or self.recommend()
        path = rec.record_node
        if data_root is not None:
            try:
                path = path.resolve().relative_to(Path(data_root).resolve())
            except ValueError:
                pass
        p = rec.params
        out = [f"# Written by replay-init from {self.path.name} on the date of the run; the plugin as it ran.",
               "# Paths under [recording] are relative to the ephys-core data root when they are not absolute.", "",
               f'name = "{name}"', "", "[recording]", f'path = "{path.as_posix()}"', f'stream = "{rec.stream}"']
        if rec.acc_stream:
            out.append(f'acc_stream = "{rec.acc_stream}"')
        if extra_channels:
            out.append("extra_channels = [" + ", ".join(f'"{c}"' for c in extra_channels) + "]")
        if self.decision_logs:
            out.append(f'decision_log = "{self.decision_logs[-1].name}"   # in the session folder; replay-compare --log')
        out += ["", "[labels]"]
        out.append("files = [" + ", ".join(f'"{f}"' for f in labels) + "]" + ("" if labels else
                   "   # TODO: hand labels exported from the ephys-core review page"))
        out += ["exhaustive = false", 'combine = "majority"', "", "[base]",
                "# what settings.xml says the plugin ran with; channels resolved from 1-based indices to names",
                "from_settings = true"]
        out.append(f'ripple_input = "{p.ripple_input}"')
        out.append(f'noise_channel = "{p.noise_channel or ""}"')
        out.append(f"block_size = {p.block_size}   # {rec.block_size_note}")
        for w in rec.warnings:
            out.append("# NOTE: " + w)
        out += ["", "[sweep]", "# e.g. ripple_std = [2.5, 3.0, 3.5]", "", "[scoring]", "pre_ms = 20", "post_ms = 0", ""]
        return "\n".join(out)


# ---------------------------------------------------------------------------------------- scan
def scan_session(path: str | Path) -> SessionScan:
    """A session folder (``2026-12-10_17-27-41``), or a Record Node inside one."""
    path = Path(path)
    if re.fullmatch(r"Record Node \d+", path.name):
        path = path.parent
    if not path.is_dir():
        raise FileNotFoundError(path)
    streams: list[Stream] = []
    detectors: list[Detector] = []
    audio: dict[str, str] = {}
    version = ""
    ttl: list[Path] = []
    for node_dir in sorted(path.glob("Record Node *")):
        node = node_dir.name.split()[-1]
        for oebin in sorted(node_dir.glob("experiment*/recording*/structure.oebin")):
            meta = json.loads(oebin.read_text())
            for c in meta.get("continuous", []):
                if any(s.node == node and s.name == c["stream_name"] for s in streams):
                    continue                       # the first recording of the first experiment is enough
                streams.append(Stream(node, c["stream_name"], float(c["sample_rate"]),
                                      [str(ch.get("channel_name", "")) for ch in c.get("channels", [])],
                                      oebin.parent / "continuous" / c["folder_name"], c.get("source_processor_name", "")))
            for e in meta.get("events", []):
                if RIPPLE in str(e.get("source_processor", "")).lower():
                    ttl.append(oebin.parent / "events" / e["folder_name"])
        settings = node_dir / "settings.xml"
        if not settings.exists():
            continue
        root = ET.parse(settings).getroot()
        if not version and root.find("INFO/VERSION") is not None:
            version = (root.find("INFO/VERSION").text or "").strip()
        a = root.find("AUDIO")
        if a is not None and not audio:
            audio = dict(a.attrib)
        for proc in root.iter("PROCESSOR"):
            if RIPPLE not in proc.attrib.get("name", "").lower():
                continue
            nid = proc.attrib.get("nodeId", "")
            if any(d.node_id == nid for d in detectors):
                continue
            pp = proc.find("PROCESSOR_PARAMETERS")
            for st in proc.findall("STREAM"):
                par = st.find("PARAMETERS")
                detectors.append(Detector(nid, st.attrib.get("name", ""), dict(par.attrib) if par is not None else {},
                                          dict(pp.attrib) if pp is not None else {}, settings))
    logs = sorted(path.glob("RippleDetector*_decisions_*.csv")) + sorted(path.glob("Record Node */**/RippleDetector*_decisions_*.csv"))
    videos = sorted(v for v in path.parent.glob("*.mjpeg") if _same_take(v.name, path.name))
    return SessionScan(path, streams, detectors, audio, logs, ttl, videos, version)


def _same_take(video: str, session: str) -> bool:
    """ExperimentVideo_2026-12-10_1727.mjpeg goes with 2026-12-10_17-27-41 (the video may start a minute early)."""
    m = re.search(r"(\d{4}-\d{2}-\d{2})_(\d{2})(\d{2})", video)
    s = re.match(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})", session)
    if not (m and s) or m.group(1) != s.group(1):
        return False
    return abs((int(m.group(2)) * 60 + int(m.group(3))) - (int(s.group(2)) * 60 + int(s.group(3)))) <= 1


def _chain(node_dir: Path, stream: str) -> list[dict[str, Any]]:
    try:
        from ephys_core.io import oe_signal_chain
    except ImportError:                    # pragma: no cover - ephys-core is a dependency
        return []
    return oe_signal_chain(node_dir, stream)


def _channel(value: Any, names: list[str], what: str, warnings: list[str]) -> str | None:
    """settings.xml's 1-based channel index (0 = none) -> the stream's channel name."""
    v = coerce({what: value}).get(what)
    if v is None:
        return None
    if v in names:
        return v
    if v.isdigit() and 1 <= int(v) <= len(names):
        return names[int(v) - 1]
    warnings.append(f"{what} {value!r} is not a channel of the recorded stream ({len(names)} channels)")
    return v


__all__ = ["scan_session", "SessionScan", "Recommendation", "Stream", "Detector", "CHOICES"]
