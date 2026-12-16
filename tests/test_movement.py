from __future__ import annotations

import numpy as np
import pytest

from replay.designs import Design
from replay.filterstudy import study
from replay.movement import apply_gate, moving, term_score


def _imu(n=3000, fs=100.0, bout=(1000, 1500), seed=0):
    rng = np.random.default_rng(seed)
    acc = np.tile([0.0, 0.0, 9.81], (n, 1)) + rng.normal(0, 0.02, (n, 3))
    gyro = rng.normal(0, 1, (n, 3))
    acc[bout[0]:bout[1]] += rng.normal(0, 3, (bout[1] - bout[0], 3))
    gyro[bout[0]:bout[1]] += rng.normal(0, 80, (bout[1] - bout[0], 3))
    return {"acc": acc, "gyro": gyro}, fs


@pytest.mark.parametrize("kind", ["acc", "gyro", "accsd", "jerk"])
def test_terms_are_causal(kind):
    imu, fs = _imu()
    s = term_score(kind, imu, fs, 300)
    imu2 = {k: v.copy() for k, v in imu.items()}
    imu2["acc"][2000:] += 50
    imu2["gyro"][2000:] += 500
    s2 = term_score(kind, imu2, fs, 300)
    assert np.array_equal(s[:2000], s2[:2000]) and not np.array_equal(s[2000:], s2[2000:])


@pytest.mark.parametrize("gate", ["acc:500:1.2", "gyro:200:40", "accsd:300:0.5", "jerk:200:30"])
def test_each_term_sees_the_bout(gate):
    imu, fs = _imu()
    m = moving(gate, imu, fs)
    assert m[1100:1500].mean() > 0.9 and m[200:900].mean() < 0.05


def test_hangover_extends_forward_only():
    imu, fs = _imu()
    a = moving("gyro:200:40", imu, fs)
    b = moving("gyro:200:40|hang:500", imu, fs)
    end = np.flatnonzero(a)[-1]
    assert b[end + 1:end + 50].all() and not b[end + 60:].any()
    first = np.flatnonzero(a)[0]
    assert not b[:first].any()


def test_apply_gate_vetoes_by_arrival():
    imu, fs = _imu()
    t = np.arange(3000) / fs
    dec = [{"time_s": x, "decision": "fired", "veto": "", "stim_sent": 1} for x in (5.0, 12.0, 25.0)]
    assert apply_gate(dec, imu, t, fs, "acc:500:1.2") == 1
    assert [d["decision"] for d in dec] == ["fired", "vetoed", "fired"]


def test_gate_in_study_removes_triggers_in_movement(synth):
    inputs, labels = synth
    from dataclasses import replace
    gyro = np.zeros_like(inputs.acc)
    gyro[(inputs.acc_t > 60) & (inputs.acc_t < 75)] = 200.0
    inputs = replace(inputs, imu={"acc": inputs.acc, "gyro": gyro}, imu_t=inputs.acc_t, imu_fs=inputs.acc_fs)
    base = Design(filter="iir:butter:2", band=(150, 220), feature="rms:2", smooth_ms=0, hop=32)
    summary, curves = study(inputs, labels, base, {"gate": ["acc:500:1.2", "gyro:200:40"]}, [2.5, 3.0, 4.0],
                            block_s=10, n_boot=50)
    gated = [c for c in curves if c["change"] != "reference"]
    assert all(c["n_gated"] > 0 for c in gated)
