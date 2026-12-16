"""The compiled adaptive loops (replay._kernels) against the Python ones they replace."""
from __future__ import annotations

import numpy as np
import pytest

from replay import PluginParams, plugin_sim, simulate
from replay._kernels import AVAILABLE
from replay.plugin_sim import Baseline

from test_plugin_parity import recording

pytestmark = pytest.mark.skipif(not AVAILABLE, reason="numba is not installed")

CASES = [
    dict(detect_method="Hilbert", smooth_ms=4, ripple_std=3.0, baseline="Adaptive", adapt_tau=5),
    dict(detect_method="Envelope", smooth_ms=4, ripple_std=2.5, baseline="Adaptive", adapt_tau=2, max_dur=30),
    dict(detect_method="TKEO", smooth_ms=4, ripple_std=3.0, baseline="Adaptive", adapt_tau=5),
    dict(detect_method="RMS", rms_samples=11, ripple_std=3.0, baseline="Adaptive", adapt_tau=5),
    dict(detect_method="RMS", rms_samples=16, ripple_std=2.5),
]


def _run(p, sig, noise, compiled):
    old = plugin_sim.USE_COMPILED
    plugin_sim.USE_COMPILED = compiled
    try:
        return simulate(sig, 2500.0, p, noise=noise)
    finally:
        plugin_sim.USE_COMPILED = old


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["detect_method"] + "-" + c.get("baseline", "Fixed"))
@pytest.mark.parametrize("noise", [False, True])
def test_compiled_equals_python(case, noise):
    sig, nz = recording(2500.0, seconds=60.0)
    kw = dict(block_size=64, filter="Band+Notch") | case
    if noise:
        kw |= dict(noise_channel="N", noise_mode="Veto")
    p = PluginParams(**kw)
    a = _run(p, sig, nz if noise else None, True)
    b = _run(p, sig, nz if noise else None, False)
    assert len(a.decisions) > 0
    assert [(d["sample_number"], d["decision"], d["end_sample"]) for d in a.decisions] == \
           [(d["sample_number"], d["decision"], d["end_sample"]) for d in b.decisions]
    np.testing.assert_array_equal([d["ripple_z"] for d in a.decisions], [d["ripple_z"] for d in b.decisions])


def test_baseline_adapts_in_double():
    """BaselineStats is double: a float32 feature value must not turn the state into float32."""
    b = Baseline(1.0, 2.0, 10)
    b.adapt(np.float32(3.3), 0.001)
    assert type(b.mean) is float and type(b.var) is float


def test_cache_gives_identical_results():
    sig, nz = recording(2500.0, seconds=60.0)
    cache: dict = {}
    for kw in [dict(detect_method="Hilbert", smooth_ms=4, ripple_std=3.0), dict(detect_method="Hilbert", smooth_ms=4, ripple_std=4.0),
               dict(detect_method="RMS", rms_samples=11, ripple_std=3.0), dict(detect_method="Hilbert", smooth_ms=4, ripple_std=3.0, filt_order=4),
               dict(detect_method="Envelope", smooth_ms=6, ripple_std=3.0, noise_channel="N")]:
        p = PluginParams(block_size=64, filter="Band+Notch", **kw)
        n = nz if p.noise_channel else None
        a = simulate(sig, 2500.0, p, noise=n, cache=cache)
        b = simulate(sig, 2500.0, p, noise=n)
        assert [(d["sample_number"], d["decision"]) for d in a.decisions] == [(d["sample_number"], d["decision"]) for d in b.decisions]
        np.testing.assert_array_equal(a.feature, b.feature)
