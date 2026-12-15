from __future__ import annotations

import numpy as np

from replay.designs import Design
from replay.filterstudy import settings, study


def test_settings_one_at_a_time():
    base = Design(filter="iir:butter:2", band=(150, 250))
    s = settings(base, {"filter": ["iir:butter:2", "iir:butter:4"], "lo": [100, 150]}, [["filter", "lo"]])
    names = [c for c, _ in s]
    assert names[0] == "reference" and "filter=iir:butter:4" in names and "lo=100" in names
    assert dict(s)["lo=100"].band == (100.0, 250.0)
    assert "filter=iir:butter:4 & lo=100" in names and len(names) == len(set(names))


def test_study_reports_deltas_with_intervals(synth):
    inputs, labels = synth
    base = Design(filter="iir:butter:2", band=(150, 220), feature="rms:2", smooth_ms=0, hop=32)
    summary, curves = study(inputs, labels, base, {"filter": ["iir:butter:4"], "lo": [40]}, [2.5, 3.0, 4.0],
                            block_s=10, n_boot=200)
    ref = summary[0]
    assert ref["change"] == "reference" and ref["d_f1"] == 0 and ref["d_f1_ci_lo"] <= 0 <= ref["d_f1_ci_hi"]
    assert len(curves) == 3 * 3
    wide = next(r for r in summary if r["change"] == "lo=40")    # a band reaching into the LFP: worse, and it shows
    assert wide["d_f1"] < 0 and wide["d_f1_ci_lo"] <= wide["d_f1"] <= wide["d_f1_ci_hi"]
    assert all(np.isfinite(r["at_ref_rate_recall"]) for r in summary)
    assert ref["d_recall_at_ref_rate"] == 0 and ref["d_recall_ci_lo"] <= 0 <= ref["d_recall_ci_hi"]
    s2, _ = study(inputs, labels, base, {"lo": [40]}, [2.5, 3.0, 4.0], block_s=10, n_boot=50, rate_per_min=5.0)
    assert s2[0]["meta.reference_rate_per_min"] == 5.0
