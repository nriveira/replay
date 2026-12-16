"""How detectors performed on each session: what is already on the drive and under results/, gathered per session.

Nothing is computed here; it reads what the analyses wrote:

* ``_analysis/<key>/swr/evaluation.json``: the plugin as it ran (its online detections) and the other detectors
  (offline swr_laminar, NSS / FindRipples, EKL Kay) scored on the session's hand labels.
* ``_analysis/<key>/swr/causal/results.json``: causal design variants (band-pass + Hilbert, noise veto,
  accelerometer veto, cortical re-reference ...), each at its best threshold, on the same labels.
* replay runs: every sweep file (``configs/*.toml`` in the repo and ``_analysis/<day>/replay/configs``) whose
  recording is this session, with the output under ``results/<name>/``: ``backtest/metrics.json`` (the simulated
  plugin) and the newest ``runs.csv`` of a sweep or a ``designs`` run, read at a fixed false-or-unreviewed
  trigger rate (``RATE_BUDGET``), never by F1 on reviewed events alone. Each run says which labels it was
  scored against: hand labels, or offline proxy labels (agreement with the offline detector, not accuracy).

Links to view individual ripples: the session's review page (every candidate, with its label) and, where it was
built, ``browse.html`` (the labelled events).
"""
from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

RATE_BUDGET = 10.0     # false-or-unreviewed triggers per minute at which grids are read (see STATUS / replay-filters)


@dataclass
class Detector:
    name: str
    kind: str                  # plugin | offline | causal variant | simulation | design | sweep point
    labels: str                # hand | proxy
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    events: float | None = None
    per_min: float | None = None
    latency_ms: float | None = None
    note: str = ""


@dataclass
class Performance:
    n_yes: int | None = None
    n_no: int | None = None
    detectors: list[Detector] = field(default_factory=list)
    links: dict[str, str] = field(default_factory=dict)     # label -> absolute path
    notes: list[str] = field(default_factory=list)

    @property
    def plugin(self) -> Detector | None:
        hand = [d for d in self.detectors if d.kind == "plugin" and d.labels == "hand"]
        return hand[0] if hand else None

    def best(self, online: bool) -> Detector | None:
        """Best F1 on hand labels among detectors that could run online (causal variants, simulations, sweep
        points, designs) or among the offline ones. The offline swr_laminar proposed most candidates, so the
        candidate review favours it (MANIFEST hazard 1)."""
        kinds = ("causal variant", "simulation", "sweep point", "design") if online else ("offline",)
        c = [d for d in self.detectors if d.kind in kinds and d.labels == "hand" and d.f1 is not None]
        return max(c, key=lambda d: d.f1) if c else None


def _f(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def _f1(p: float | None, r: float | None) -> float | None:
    return None if p is None or r is None or p + r == 0 else 2 * p * r / (p + r)


def _read_json(p: Path) -> Any:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------------------------------- sweep files
@dataclass
class RunConfig:
    name: str
    recording: str
    labels: str            # hand | proxy
    results: list[Path]    # candidate results/<name> folders


_NAME = re.compile(r'^\s*name\s*=\s*"([^"]+)"', re.M)
_PATH = re.compile(r'^\s*path\s*=\s*"([^"]+)"', re.M)
_FILES = re.compile(r'^\s*files\s*=\s*\[([^\]]*)\]', re.M)


def read_configs(paths: list[Path], results_dirs: list[Path]) -> list[RunConfig]:
    """Name, recording and label kind of each sweep file, read with regexes so a half-edited file never stops
    the page (and no TOML library is needed)."""
    out = []
    for p in paths:
        try:
            txt = p.read_text(errors="ignore")
        except OSError:
            continue
        n, r = _NAME.search(txt), _PATH.search(txt)
        if not n or not r:
            continue
        f = _FILES.search(txt)
        proxy = bool(f and "proxy" in f.group(1).lower())
        dirs = {(d / n.group(1)).resolve() for d in results_dirs + [p.parent.parent / "results"]}
        out.append(RunConfig(n.group(1), r.group(1), "proxy" if proxy else "hand", sorted(d for d in dirs if d.is_dir())))
    return out


def _newest(folder: Path, sub: str | None = None) -> Path | None:
    base = folder / sub if sub else folder
    runs = sorted(p for p in base.glob("20*_*/runs.csv")) if base.is_dir() else []
    return runs[-1] if runs else None


def _grid(runs_csv: Path, kind: str, labels: str, top: int = 3) -> tuple[list[Detector], str]:
    with open(runs_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    ok = [r for r in rows if (_f(r.get("fp_per_min_upper")) or 1e9) <= RATE_BUDGET and _f(r.get("recall")) is not None]
    ok.sort(key=lambda r: -_f(r["recall"]))
    dets = []
    for r in ok[:top]:
        p = _f(r.get("precision_reviewed"))
        params = ", ".join(f"{k[2:]} {v}" for k, v in r.items() if k.startswith("p.") and v not in ("", None))
        name = r.get("d.label") or params or r.get("run", "")
        if kind == "design" and r.get("platform"):
            name += f" [{r['platform']}]"
        dets.append(Detector(name, kind, labels, p, _f(r["recall"]), _f(r.get("f1_reviewed")) or _f1(p, _f(r["recall"])),
                             _f(r.get("n_fired")), _f(r.get("fp_per_min_upper")),
                             _f(r.get("latency_start_ms_median")),
                             f"{_f(r.get('fp_unreviewed')) or 0:.0f} unreviewed triggers"))
    return dets, f"{len(rows)} points, {len(ok)} at <= {RATE_BUDGET:g} false-or-unreviewed / min"


# ------------------------------------------------------------------------------------------- per session
def collect(session_folder: str, analysis_dir: Path | None, configs: list[RunConfig]) -> Performance:
    """``session_folder``: the Open Ephys session folder name (2026-12-15_12-53-09)."""
    perf = Performance()
    swr = analysis_dir / "swr" if analysis_dir else None
    if swr and swr.is_dir():
        ev = _read_json(swr / "evaluation.json")
        if isinstance(ev, dict):
            perf.n_yes, perf.n_no = ev.get("n_yes"), ev.get("n_no")
            rows = ev.get("detectors", [])
            # the same detectors are scored once per event-extent definition; keep the first ("detector")
            first = rows[0].get("extent") if rows else None
            for d in rows:
                if d.get("extent") != first:
                    continue
                name = d.get("detector", "?")
                kind = "plugin" if "online" in name.lower() else "offline"
                perf.detectors.append(Detector(name, kind, "hand", _f(d.get("precision")), _f(d.get("recall")),
                                               _f(d.get("F1")), _f(d.get("n_events_total"))))
            if ev.get("note"):
                perf.notes.append(ev["note"])
        cz = _read_json(swr / "causal" / "results.json")
        if isinstance(cz, dict):
            for name, d in (cz.get("best") or {}).items():
                perf.detectors.append(Detector(name, "causal variant", "hand", _f(d.get("precision")),
                                               _f(d.get("recall")), _f(d.get("F1")), _f(d.get("events")),
                                               _f(d.get("per_min")), None,
                                               f"{d.get('threshold_sd')} SD · {d.get('unlabelled_events', '?')} "
                                               f"events on no labelled candidate"))
        for label, rel in (("summary", "summary_page/index.html"), ("causal designs", "causal/index.html"),
                           ("candidates", "index.html")):
            if (swr / rel).exists():
                perf.links[label] = str(swr / rel)
        if (swr / "review" / "browse.html").exists():
            perf.links["browse ripples"] = str(swr / "review" / "browse.html")
        if (swr / "review" / "index.html").exists():
            perf.links["review page"] = str(swr / "review" / "index.html")
    seen: set[Path] = set()
    for c in configs:
        if session_folder not in c.recording:
            continue
        for res in c.results:
            if res in seen:
                continue
            seen.add(res)
            m = _read_json(res / "backtest" / "metrics.json")
            if isinstance(m, dict):
                p, r = _f(m.get("precision_reviewed")), _f(m.get("recall"))
                perf.detectors.append(Detector(c.name, "simulation", c.labels, p, r, _f1(p, r), _f(m.get("n_fired")),
                                               _f(m.get("fp_per_min_upper")), _f(m.get("latency_start_ms_median")),
                                               f"{_f(m.get('fp_unreviewed')) or 0:.0f} unreviewed triggers · "
                                               f"precision if all unreviewed are false {_f(m.get('precision_lower')) or 0:.2f}"))
            for kind, sub in (("design", "designs"), ("sweep point", None)):
                runs = _newest(res, sub)
                if runs:
                    dets, summary = _grid(runs, kind, c.labels)
                    perf.detectors += dets
                    perf.notes.append(f"{c.name} {sub or 'sweep'} ({runs.parent.name}): {summary}")
    return perf
