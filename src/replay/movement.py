"""Movement gates from the headstage IMU: vetoes on triggers while the animal moves.

Ripples come mostly in immobility and false triggers mostly in movement (chewing, grooming, running
artefacts), so a gate that removes triggers during movement lets the threshold go lower for the same
number of doubtful stimuli. The plugin has one gate (``ACC m/s2``: mean |acceleration - gravity| over a
trailing window, ``plugin_sim.acc_score``); this module adds others to test against it.

A gate is a string of terms joined by ``|`` (moving when any term says so), each ``kind:window_ms:threshold``,
plus an optional ``hang:<ms>`` term (stay "moving" that long after the last moving sample):

    acc:500:1.2            the plugin's veto: mean dynamic acceleration (m/s^2), gravity removed by a 1 Hz low-pass
    gyro:200:40            mean angular speed |omega| (deg/s): head turns the accelerometer misses
    accsd:300:0.5          SD of |a| over the window (m/s^2): shaking, chewing
    jerk:200:30            mean |da/dt| (m/s^3): abrupt starts and impacts
    acc:500:1.2|gyro:200:40|hang:500

Every statistic is a trailing window at the IMU rate (causal), and a trigger is gated by the last IMU
sample that has arrived by its decision time, as the plugin applies its veto.
"""
from __future__ import annotations

import numpy as np

from .plugin_sim import acc_score, smooth


def _win(fs: float, ms: float) -> int:
    return max(1, int(round(ms / 1000.0 * fs)))


def _trailing_sd(v: np.ndarray, n: int) -> np.ndarray:
    m = smooth(v, n)
    m2 = smooth(v * v, n)
    return np.sqrt(np.maximum(m2 - m * m, 0.0))


def term_score(kind: str, imu: dict[str, np.ndarray], fs: float, window_ms: float) -> np.ndarray:
    """One statistic per IMU sample. ``imu``: 'acc' (n, 3) m/s^2, 'gyro' (n, 3) deg/s."""
    n = _win(fs, window_ms)
    if kind == "acc":
        return acc_score(imu["acc"], fs, window_ms)
    if kind == "gyro":
        return smooth(np.linalg.norm(np.asarray(imu["gyro"], float), axis=1), n)
    if kind == "accsd":
        return _trailing_sd(np.linalg.norm(np.asarray(imu["acc"], float), axis=1), n)
    if kind == "jerk":
        a = np.asarray(imu["acc"], float)
        j = np.r_[0.0, np.linalg.norm(np.diff(a, axis=0), axis=1) * fs]
        return smooth(j, n)
    raise ValueError(f"unknown movement term {kind!r}")


def moving(gate: str, imu: dict[str, np.ndarray], fs: float) -> np.ndarray:
    """Boolean per IMU sample."""
    out = None
    hang = 0.0
    for term in gate.split("|"):
        parts = term.strip().split(":")
        if parts[0] == "hang":
            hang = float(parts[1])
            continue
        kind, win, thr = parts[0], float(parts[1]), float(parts[2])
        m = term_score(kind, imu, fs, win) >= thr
        out = m if out is None else (out | m)
    if out is None:
        raise ValueError(f"gate {gate!r} has no movement term")
    if hang > 0:
        # still "moving" for `hang` ms after the last moving sample (forward in time only)
        k = _win(fs, hang)
        idx = np.arange(out.size)
        last = np.maximum.accumulate(np.where(out, idx, -10 ** 9))
        out = (idx - last) <= k
    return out


def apply_gate(decisions: list[dict], imu: dict[str, np.ndarray], imu_t: np.ndarray, fs: float, gate: str) -> int:
    """Veto (in place) the fired decisions whose decision time finds the gate moving; returns how many."""
    if not gate:
        return 0
    mv = moving(gate, imu, fs)
    n = 0
    for d in decisions:
        if d["decision"] != "fired":
            continue
        k = int(np.searchsorted(imu_t, d["time_s"], "right")) - 1
        if k >= 0 and mv[k]:
            d["decision"], d["veto"], d["stim_sent"] = "vetoed", "movement", 0
            n += 1
    return n


def gate_cost(gate: str) -> dict[str, float]:
    """Rough operations per IMU sample (100 Hz): nothing next to the ripple path, and no added latency
    (a gate removes triggers; it never delays one)."""
    ops = 0.0
    for term in gate.split("|") if gate else []:
        kind = term.split(":")[0]
        ops += {"acc": 3 * 5 + 6, "gyro": 6, "accsd": 8, "jerk": 9, "hang": 1}.get(kind, 0)
    return {"gate_ops_per_imu_sample": ops}
