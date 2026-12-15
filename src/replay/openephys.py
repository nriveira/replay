"""Rerun a recording through Open Ephys and the real plugin, and compare it with the simulation.

The simulation says what the plugin's *algorithm* does with a recording. Rerunning the recording through
the GUI (File Reader -> Ripple Detector -> Record Node) with the same parameters says what the *plugin*
does - the same decisions if ``replay.plugin_sim`` is faithful - and, with a stimulus looped back to a
digital input, how long the real system takes to act on them.

Two rerun set-ups, both driven over the GUI's HTTP remote-control API (port 37497,
https://open-ephys.github.io/gui-docs/User-Manual/Remote-control.html):

A. **Fidelity** - File Reader -> Ripple Detector -> Record Node. ``compare`` checks that the plugin's
   decision log and the simulation agree onset for onset (same sample, same veto). A disagreement is
   a bug on one side, and it must be fixed before any simulated number is trusted.
B. **Real-time latency** - as A, plus an acquisition board whose digital input receives the plugin's
   Stim. Output (Arduino Output) or the LaserHAT's TTL, set as the plugin's Stim. Input on the board's
   stream. The plugin's own latency meter pairs each onset with the returning edge across streams, and
   the recording holds both TTL lines; ``compare`` reports measured trigger latency next to the
   simulation's (decision sample + the block wait the simulation assumes).

The signal chain itself (which recording the File Reader plays, which board) is saved once from the GUI
as a config XML; ``rerun`` loads it, sets the plugin's parameters, records, and stops. Nothing here has
been run against a live GUI yet: treat ``rerun`` as a first version and check its log.
"""
from __future__ import annotations

import csv
import json
import math
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .params import PluginParams


# ---------------------------------------------------------------------------------------- HTTP API
class OpenEphysAPI:
    def __init__(self, host: str = "127.0.0.1", port: int = 37497, timeout: float = 10.0):
        self.base = f"http://{host}:{port}/api"
        self.timeout = timeout

    def _req(self, method: str, path: str, body: dict | None = None) -> Any:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data else {})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            txt = r.read().decode() or "{}"
        return json.loads(txt)

    def status(self) -> str:
        return self._req("GET", "/status")["mode"]

    def set_mode(self, mode: str) -> None:
        self._req("PUT", "/status", {"mode": mode})

    def load_config(self, path: str | Path) -> None:
        self._req("PUT", "/load", {"path": str(path)})

    def processors(self) -> list[dict]:
        return self._req("GET", "/processors")["processors"]

    def stream(self, proc_id: int, stream_index: int) -> dict:
        return self._req("GET", f"/processors/{proc_id}/streams/{stream_index}")

    def set_stream_param(self, proc_id: int, stream_index: int, name: str, value: Any) -> Any:
        return self._req("PUT", f"/processors/{proc_id}/streams/{stream_index}/parameters/{name}", {"value": value})

    def set_recording(self, parent_directory: str | Path, base_text: str = "") -> None:
        body: dict[str, Any] = {"parent_directory": str(parent_directory), "start_new_directory": True}
        if base_text:
            body["base_text"] = base_text
        self._req("PUT", "/recording", body)

    def audio(self) -> dict:
        return self._req("GET", "/audio/device")

    def latency(self) -> Any:
        return self._req("GET", "/latency")

    def ripple_detector(self) -> int:
        ids = [p["id"] for p in self.processors() if "ripple" in p.get("name", "").lower()]
        if not ids:
            raise LookupError("no Ripple Detector in the GUI's signal chain")
        return int(ids[0])


def rerun(api: OpenEphysAPI, params: PluginParams, record_to: str | Path, seconds: float,
          config: str | Path | None = None, stream_index: int = 0, tag: str = "replay",
          channel_values: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load ``config`` (optional), set the Ripple Detector's parameters on ``stream_index``, record
    ``seconds`` (calibration included: acquisition and recording start together), stop.
    Returns what was set and refused, the audio buffer, and the newest folder under ``record_to``."""
    if api.status() != "IDLE":
        api.set_mode("IDLE")
    if config is not None:
        api.load_config(config)
        time.sleep(2.0)
    pid = api.ripple_detector()
    applied, refused = {}, {}
    # channel_values: ripple_input / noise_channel (1-based, 0 = none) and mov_channels, from a replay
    # export's manifest; otherwise the chain XML's own channel choice stands
    values = {**params.plugin_values(), **(channel_values or {})}
    for name, value in values.items():
        try:
            api.set_stream_param(pid, stream_index, name, value)
            applied[name] = value
        except Exception as exc:          # a parameter this plugin build does not have (e.g. calib_on before PR 2)
            refused[name] = str(exc)
    record_to = Path(record_to)
    record_to.mkdir(parents=True, exist_ok=True)
    before = {p for p in record_to.iterdir()}
    api.set_recording(record_to, tag)
    audio = api.audio()
    api.set_mode("RECORD")
    time.sleep(seconds)
    api.set_mode("IDLE")
    time.sleep(2.0)                        # the decision log is written when acquisition stops
    new = sorted((p for p in record_to.iterdir() if p not in before), key=lambda p: p.stat().st_mtime)
    return {"applied": applied, "refused": refused, "audio": audio, "recording": str(new[-1]) if new else None,
            "params": params.to_dict()}


# ---------------------------------------------------------------------------------------- decision log
@dataclass
class DecisionLog:
    path: Path
    header: list[str]
    rows: list[dict[str, Any]]

    @property
    def settings(self) -> dict[str, str]:
        """Best-effort parse of the comment header ('# method Hilbert, onset 4.5 SD, ...')."""
        out: dict[str, str] = {}
        for line in self.header:
            for part in line.lstrip("# ").split(","):
                m = re.match(r"\s*([A-Za-z. ]+?)\s+([-\d.]+|[A-Za-z+]+)", part)
                if m:
                    out[m.group(1).strip().lower()] = m.group(2)
        return out


def read_decision_log(path: str | Path) -> DecisionLog:
    """The plugin's ``RippleDetector<node>_<stream>_decisions_<date-time>.csv``."""
    path = Path(path)
    header, body = [], []
    with open(path, newline="") as fh:
        for line in fh:
            (header if line.startswith("#") else body).append(line)
    rows = []
    for r in csv.DictReader(body):
        num = lambda v: float(v) if v not in ("", None) else math.nan
        rows.append({"sample_number": int(r["sample_number"]), "time_s": num(r["time_s"]), "decision": r["decision"],
                     "veto": r.get("veto", ""), "ripple_z": num(r.get("ripple_z")), "noise_z": num(r.get("noise_z")),
                     "acc_mean_ms2": num(r.get("acc_mean_ms2")), "stim_sent": int(r.get("stim_sent") or 0)})
    return DecisionLog(path, [h.rstrip("\n") for h in header], rows)


def find_decision_logs(folder: str | Path) -> list[Path]:
    """Decision logs under ``folder``, else in the session folder above it: the plugin writes its log
    beside the Record Nodes, not inside them."""
    folder = Path(folder)
    for f in (folder, *folder.parents[:4]):
        logs = sorted(f.glob("RippleDetector*_decisions_*.csv")) or sorted(f.rglob("RippleDetector*_decisions_*.csv"))
        if logs:
            return logs
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", f.name):
            break                          # the session folder: stop there
    return []


# ---------------------------------------------------------------------------------------- comparison
def compare_decisions(real: list[dict[str, Any]], sim: list[dict[str, Any]], first_sample: int = 0,
                      tol_samples: int = 0) -> dict[str, Any]:
    """Onset by onset: the plugin's decision log against the simulation (sample index + ``first_sample``,
    the recording's first sample number). ``tol_samples`` > 0 allows small shifts (e.g. float rounding
    of a filter); fidelity should hold at 0."""
    rs = np.array([d["sample_number"] for d in real], np.int64)
    ss = np.array([d["sample_number"] + first_sample for d in sim], np.int64)
    pairs, used = [], np.zeros(ss.size, bool)
    for i, s in enumerate(rs):
        j = int(np.searchsorted(ss, s - tol_samples))
        while j < ss.size and ss[j] <= s + tol_samples and used[j]:
            j += 1
        if j < ss.size and abs(int(ss[j]) - int(s)) <= tol_samples and not used[j]:
            used[j] = True
            pairs.append((i, j))
    agree = sum(1 for i, j in pairs if real[i]["decision"] == sim[j]["decision"] and (real[i]["veto"] or "") == (sim[j]["veto"] or ""))
    only_real = [real[i]["sample_number"] for i in sorted(set(range(len(real))) - {i for i, _ in pairs})]
    only_sim = [int(ss[j]) for j in np.flatnonzero(~used)]
    shifts = [int(ss[j] - rs[i]) for i, j in pairs if ss[j] != rs[i]]
    # the n_* fields are the counts; the lists keep the first 50 of each, for a look
    return {"n_real": len(real), "n_sim": len(sim), "matched": len(pairs), "same_decision": agree,
            "n_only_real": len(only_real), "n_only_sim": len(only_sim), "n_shifted": len(shifts),
            "exact": len(pairs) - len(shifts),
            "only_real": only_real[:50], "only_sim": only_sim[:50], "shift_samples": shifts[:50]}


def fit_baseline_from_log(real: list[dict[str, Any]], feature: np.ndarray, first_sample: int = 0) -> dict[str, float]:
    """The plugin's baseline (mean, SD of the feature) backed out of its decision log.

    The log's ``ripple_z`` at each onset is (feature - mean) / SD with the plugin's baseline; the
    simulation's feature on the same samples is the same feature (the parity test's contract), so a
    least-squares line through (feature, z) gives SD = 1 / slope and mean = -intercept / slope. Use it
    when the plugin calibrated before Record was pressed: the recording does not hold its calibration.
    ``r`` near 1 says the baseline was constant (Fixed); an Adaptive baseline drifts and the fit is an
    average. Feed the result to ``plugin_sim.simulate(baseline=...)`` for a fidelity check only."""
    f = np.asarray(feature, float)
    idx = np.array([d["sample_number"] - first_sample for d in real], np.int64)
    z = np.array([float(d.get("ripple_z", math.nan)) for d in real], float)
    ok = (idx >= 0) & (idx < f.size) & np.isfinite(z)
    if ok.sum() < 3:
        raise ValueError("fewer than 3 logged onsets inside the recording: cannot fit the plugin's baseline")
    fv, z = f[idx[ok]], z[ok]
    if fv.std() == 0:
        raise ValueError("the feature is constant at the logged onsets")
    (a, b), *_ = np.linalg.lstsq(np.c_[fv, np.ones_like(fv)], z, rcond=None)
    resid = z - (a * fv + b)
    return {"mean": float(-b / a), "sd": float(1.0 / a), "r": float(np.corrcoef(fv, z)[0, 1]),
            "resid_z_median_abs": float(np.median(np.abs(resid))), "n": int(ok.sum())}


def read_plugin_ttl(record_node: str | Path, stream: str | None = None, line: int | None = None) -> np.ndarray:
    """Sample numbers of the Ripple Detector's TTL rising edges, as a Record Node saved them
    (``events/Ripple_Detector-<id>.<stream>/TTL``). For plugin builds without a decision log, these are
    the only record of what fired. ``line`` (1-based) keeps one TTL line; the Ripple Out line carries
    the movement output too when both were set to the same line."""
    folders = [p for p in Path(record_node).glob("experiment*/recording*/events/Ripple_Detector-*")
               if stream is None or p.name.endswith("." + stream)]
    if not folders:
        raise FileNotFoundError(f"no Ripple Detector events under {record_node}" + (f" for {stream}" if stream else ""))
    ttl = folders[0] / "TTL"
    states = np.load(ttl / "states.npy")
    sn = np.load(ttl / "sample_numbers.npy").astype(np.int64)
    rising = states > 0 if line is None else states == line
    return np.sort(sn[rising])


def stim_latency(onset_s: np.ndarray, stim_on_s: np.ndarray, window_s: float = 0.5) -> np.ndarray:
    """Each onset's latency to the next rising stim edge within ``window_s`` (NaN: none), as the plugin's
    StimLatencyMeter pairs them."""
    out = np.full(onset_s.size, np.nan)
    j = np.searchsorted(stim_on_s, onset_s, "left")
    ok = j < stim_on_s.size
    d = np.full(onset_s.size, np.inf)
    d[ok] = stim_on_s[j[ok]] - onset_s[ok]
    hit = d <= window_s
    out[hit] = d[hit]
    return out


def latency_table(sim_decisions: list[dict[str, Any]], fs: float, real_onset_s: np.ndarray,
                  stim_on_s: np.ndarray | None) -> list[dict[str, Any]]:
    """Per fired onset: the simulation's prediction of when the system could act (its block end) next to
    the measured stimulus edge, both from the onset sample."""
    fired = [d for d in sim_decisions if d["decision"] == "fired"]
    rows = []
    real_sorted = np.sort(np.asarray(real_onset_s, float))
    meas = (stim_latency(real_sorted, np.sort(stim_on_s)) if stim_on_s is not None
            else np.full(real_sorted.size, np.nan))
    for d in fired:
        t = d["time_s"]
        k = int(np.searchsorted(real_sorted, t - 0.5 / fs))
        has = k < real_sorted.size and abs(real_sorted[k] - t) <= 1.0 / fs
        rows.append({"onset_s": t, "in_real": bool(has),
                     "sim_block_wait_ms": 1000.0 * (d["block_end_sample"] - d["sample_number"]) / fs,
                     "measured_stim_ms": 1000.0 * float(meas[k]) if has else math.nan})
    return rows
