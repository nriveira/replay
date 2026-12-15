"""The simulator against the plugin's own C++ detection code.

``tools/plugin_harness.cpp`` is compiled against a ripple-detector checkout (``$RIPPLE_DETECTOR_DIR``,
else ``../ripple-detector`` beside this repo) and run on the same synthetic recordings as
``replay.plugin_sim.simulate``. Every onset must land on the same sample with the same decision.
Skipped when there is no checkout or no C++ compiler, so the rest of the suite runs anywhere.
"""
from __future__ import annotations

import csv
import io
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from replay import PluginParams, simulate
from replay.plugin_sim import acc_score

ROOT = Path(__file__).resolve().parents[1]
RD = Path(os.environ.get("RIPPLE_DETECTOR_DIR", ROOT.parent / "ripple-detector"))
CXX = shutil.which("g++") or shutil.which("clang++")

pytestmark = pytest.mark.skipif(not (RD / "Source" / "DetectionMethods").is_dir() or CXX is None,
                                reason="needs a ripple-detector checkout and a C++ compiler")


@pytest.fixture(scope="module")
def harness(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("harness") / "plugin_harness"
    src = RD / "Source"
    cpp = [str(p) for p in sorted((src / "DetectionMethods").glob("*.cpp")) if "PulseEdge" not in p.name]
    subprocess.run([CXX, "-O2", "-std=c++17", f"-I{src}", str(ROOT / "tools" / "plugin_harness.cpp"), *cpp, "-o", str(out)],
                   check=True)
    return out


def recording(fs=2500.0, seconds=90.0, seed=1):
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    t = np.arange(n) / fs
    sig = rng.normal(0, 20, n)
    noise = rng.normal(0, 20, n)
    for k, o in enumerate(np.arange(22.0, seconds - 1, 0.7)):
        m = (t >= o) & (t < o + 0.04 + 0.03 * rng.random())
        w = np.hanning(m.sum())
        amp = rng.uniform(30, 110)
        sig[m] += amp * np.sin(2 * np.pi * rng.uniform(140, 220) * (t[m] - o)) * w
        if k % 4 == 0:                      # common-mode burst: the noise channel sees it too
            noise[m] += amp * np.sin(2 * np.pi * 190 * (t[m] - o)) * w
    sig += 40 * np.sin(2 * np.pi * 180 * t)   # mains harmonic, for the notches
    return sig.astype(np.float32), noise.astype(np.float32)


def run_harness(harness: Path, tmp: Path, p: PluginParams, fs: float, sig, noise=None) -> list[dict]:
    (tmp / "r.f32").write_bytes(np.asarray(sig, np.float32).tobytes())
    args = [str(harness), "detect", f"method={p.detect_method}", f"fs={fs}", f"block={p.block_size}",
            f"onset={p.ripple_std}", f"offset={p.ripple_std_off}", f"time_thresh={p.time_thresh}", f"refr={p.refr_time}",
            f"rms={p.rms_samples}", f"smooth={p.smooth_ms}", f"hilbert_ms={p.hilbert_ms}", f"max_dur={p.max_dur}",
            f"adaptive={int(p.baseline == 'Adaptive')}", f"tau={p.adapt_tau}",
            f"filter={['Off', 'Notch', 'Band+Notch'].index(p.filter)}", f"lo={p.filt_lo}", f"hi={p.filt_hi}",
            f"order={p.filt_order}", "notches=" + ",".join(f"{v:g}" for v in p.notch_hz), f"noise_std={p.noise_std}",
            f"noise_mode={['Veto', 'Subtract', 'Both'].index(p.noise_mode)}", f"ripple={tmp / 'r.f32'}"]
    if noise is not None:
        (tmp / "n.f32").write_bytes(np.asarray(noise, np.float32).tobytes())
        args.append(f"noise={tmp / 'n.f32'}")
    out = subprocess.run(args, check=True, capture_output=True, text=True).stdout
    return list(csv.DictReader(io.StringIO(out)))


CASES = [
    dict(detect_method="RMS", rms_samples=11, ripple_std=3.0),
    dict(detect_method="RMS", rms_samples=16, ripple_std=3.0, time_thresh=0, block_size=100),
    dict(detect_method="Envelope", smooth_ms=5, ripple_std=3.0),
    dict(detect_method="TKEO", smooth_ms=4, ripple_std=3.0, max_dur=30),
    dict(detect_method="Hilbert", smooth_ms=4, ripple_std=4.0),
    dict(detect_method="Hilbert", smooth_ms=4, ripple_std=4.0, hilbert_ms=12),
    dict(detect_method="Hilbert", smooth_ms=4, ripple_std=4.0, filter="Band+Notch", filt_order=2),
    dict(detect_method="Envelope", smooth_ms=4, ripple_std=3.5, filter="Notch", notch_hz=(180.0,)),
    dict(detect_method="Hilbert", smooth_ms=4, ripple_std=4.0, filter="Band+Notch", baseline="Adaptive", adapt_tau=5),
    dict(detect_method="RMS", rms_samples=11, ripple_std=3.0, baseline="Adaptive", adapt_tau=5, filter="Band+Notch"),
]


@pytest.mark.parametrize("case", CASES, ids=lambda c: "-".join(f"{k}={v}" for k, v in c.items() if k != "detect_method") or "default")
@pytest.mark.parametrize("noise_mode", [None, "Veto", "Subtract", "Both"])
def test_onsets_match_plugin(harness, tmp_path, case, noise_mode):
    fs = 2500.0
    sig, noise = recording(fs)
    kw = dict(block_size=256, filter="Band+Notch", notch_hz=(180.0, 240.0)) | case
    if noise_mode:
        kw |= dict(noise_channel="N", noise_mode=noise_mode, noise_std=2.0)
    p = PluginParams(**kw)
    sim = simulate(sig, fs, p, noise=noise if noise_mode else None)
    ref = run_harness(harness, tmp_path, p, fs, sig, noise if noise_mode else None)
    assert ref, "the plugin found no onsets: the synthetic case is not testing anything"
    got = [(d["sample_number"], d["decision"] == "fired") for d in sim.decisions]
    want = [(int(r["sample"]), r["fired"] == "1") for r in ref]
    assert got == want
    assert sim.calib_end == int(ref[0]["calib_end"])
    np.testing.assert_allclose([d["ripple_z"] for d in sim.decisions], [float(r["ripple_z"]) for r in ref], rtol=1e-4, atol=1e-4)


def test_acc_score_matches_plugin(harness, tmp_path):
    rng = np.random.default_rng(3)
    fs = 100.0
    n = 6000
    acc = np.tile([0.3, -0.2, 9.8], (n, 1)) + rng.normal(0, 0.05, (n, 3))
    acc[2000:2600] += rng.normal(0, 2.0, (600, 3))          # a bout of movement
    acc = acc.astype(np.float32)
    (tmp_path / "a.f32").write_bytes(acc.tobytes())
    out = subprocess.run([str(harness), "acc", "fs=100", "window_ms=500", "scale=1", "axes=3", f"acc={tmp_path / 'a.f32'}"],
                         check=True, capture_output=True, text=True).stdout
    ref = np.array([float(v) for v in out.split()])
    np.testing.assert_allclose(acc_score(acc, fs, 500.0, 1.0), ref, rtol=1e-6, atol=1e-6)
