"""Where each recording session is in the pipeline, read from the files on disk, plus what the animal was doing.

An animal's folder (e.g. ``U1`` under the ephys-core data root) holds day folders (``20261215RecordWVideo``),
each with one Open Ephys session folder per recording (``2026-12-15_12-53-09``) and the camera's
``ExperimentVideo_<date>_<HHMM>.mjpeg``. The offline analyses live beside them in ``_analysis/<key>``, where the
key is ``YYYYMMDD`` when the day has one recording and ``YYYYMMDD_HHMM`` when it has several.

``scan`` turns that into one ``SessionStatus`` per recording, with these stages in order:

=============  ==============================================================================================
recorded       the session folder, its streams and length (``structure.oebin`` and the size of ``continuous.dat``)
video          the camera file for that minute, with its frame count (empty files are flagged)
decision log   the Ripple Detector's own log of every candidate onset (builds from 2026-12-15 on)
analyzed       ``_analysis/<key>/swr/candidates.csv`` (offline SWR candidates), and which other analyses ran
review page    ``_analysis/<key>/swr/review/index.html``: ready to label
labeled        a review export in ``swr/labels/`` (by hand; ``labels_proxy/`` holds offline proxies and does
               not count) with yes / no / unsure counts; complete when every row has a label
backtested     replay results for the key in ``_analysis/<day>/replay/results`` or a repo config on the session
=============  ==============================================================================================

The behavioural context (sleep box, linear track, open field ...) is not on disk, so it comes from a small
editable file, ``metadata/sessions.toml`` by default, keyed ``"<animal>/<session folder>"``.

Stdlib only, and nothing here reads samples: a scan of a whole animal on a cold drive takes seconds.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 (outside uv's 3.11+): tomli has the same API
    import tomli as tomllib  # type: ignore[no-redef]

CONTEXTS = ["sleep box", "linear track", "open field", "home cage", "other"]
STAGES = ["recorded", "video", "decision log", "analyzed", "review page", "labeled", "backtested"]
SESSION_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})$")
ANALYSES = ["laminar", "sync", "imu_orientation", "imu_speed", "head_vs_body", "swr_csd", "swr_ica",
            "swr_subtypes", "swr_topology", "clips"]


@dataclass
class Stage:
    state: str = "missing"          # done | partial | missing | n/a
    summary: str = ""
    links: dict[str, str] = field(default_factory=dict)   # label -> path relative to the animal folder


@dataclass
class SessionStatus:
    key: str                        # "<animal>/<session folder>", the metadata key
    animal: str
    day: str                        # YYYY-MM-DD
    time: str                       # HH:MM:SS
    folder: str                     # relative to the animal folder
    analysis_key: str               # _analysis/<this>, or "" when none was found
    stages: dict[str, Stage]
    context: str = ""
    arena: str = ""
    notes: str = ""
    confirmed: bool = False         # context set by a person, not inferred

    @property
    def stage(self) -> str:
        """The furthest stage reached (video and decision log are optional and do not count)."""
        last = "none"
        for s in STAGES:
            if s in ("video", "decision log"):
                continue
            if self.stages[s].state in ("done", "partial"):
                last = s if self.stages[s].state == "done" else f"{s} (partial)"
        return last

    @property
    def gaps(self) -> list[str]:
        """Required stages before the furthest one that are not done (e.g. labeling still under way)."""
        req = [s for s in STAGES if s not in ("video", "decision log")]
        reached = [i for i, s in enumerate(req) if self.stages[s].state in ("done", "partial")]
        if not reached:
            return []
        return [s for s in req[:reached[-1]] if self.stages[s].state != "done"]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["stage"] = self.stage
        d["gaps"] = self.gaps
        return d


# ------------------------------------------------------------------------------------------------- metadata
def load_metadata(path: Path) -> dict[str, dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return {}
    return dict(tomllib.loads(path.read_text()).get("sessions", {}))


def _toml_str(v: str) -> str:
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


HEADER = """# What the animal was doing in each recording session; read by replay-sessions (replay.catalog).
# Keys are "<animal>/<session folder>". context is one of: {contexts}.
# confirmed = false marks a context inferred from notes, not yet checked by a person.
# Edit here or in the replay-sessions page (Save writes this file).
"""


def save_metadata(path: Path, meta: dict[str, dict[str, Any]]) -> None:
    """Write the file back: one table per session, sorted, fields in a fixed order."""
    lines = [HEADER.format(contexts=", ".join(CONTEXTS))]
    for key in sorted(meta):
        m = meta[key]
        lines.append(f"[sessions.{_toml_str(key)}]")
        for f in ("context", "arena", "notes"):
            if m.get(f):
                lines.append(f"{f} = {_toml_str(m[f])}")
        lines.append(f"confirmed = {'true' if m.get('confirmed') else 'false'}")
        lines.append("")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    tomllib.loads(text)  # never write a file the next read cannot parse
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def update_metadata(path: Path, key: str, context: str = "", arena: str = "", notes: str = "",
                    confirmed: bool = True) -> dict[str, Any]:
    meta = load_metadata(path)
    meta[key] = {"context": context.strip(), "arena": arena.strip(), "notes": notes.strip(), "confirmed": confirmed}
    save_metadata(path, meta)
    return meta[key]


# ------------------------------------------------------------------------------------------------- scanning
def _visible(p: Path) -> bool:
    return not p.name.startswith(".")          # skips macOS ._ AppleDouble files and .DS_Store


def _rel(p: Path, root: Path) -> str:
    return p.relative_to(root).as_posix()


def _count_lines(p: Path) -> int:
    with open(p, "rb") as fh:
        return sum(1 for _ in fh)


def _recorded(sess: Path, root: Path) -> Stage:
    nodes = sorted(p for p in sess.glob("Record Node *") if p.is_dir())
    best: tuple[float, str] | None = None
    streams: list[str] = []
    for node in nodes:
        for oebin in sorted(node.glob("experiment*/recording*/structure.oebin")):
            try:
                info = json.loads(oebin.read_text())
            except (OSError, ValueError):
                continue
            for c in info.get("continuous", []):
                name = c.get("folder_name", "").strip("/")
                dat = oebin.parent / "continuous" / name / "continuous.dat"
                fs, nch = float(c.get("sample_rate", 0) or 0), int(c.get("num_channels", 0) or 0)
                if dat.exists() and fs > 0 and nch > 0:
                    dur = dat.stat().st_size / (2 * nch) / fs
                    short = name.split(".")[-1]
                    if short not in streams:
                        streams.append(short)
                    if best is None or dur > best[0]:
                        best = (dur, f"{short} {fs / 1000:g} kHz x {nch}")
    if not nodes:
        return Stage("missing", "no Record Node")
    summary = f"{best[0] / 60:.1f} min" if best else "no continuous data"
    detail = f"{len(nodes)} Record Node{'s' * (len(nodes) > 1)}; " + ", ".join(streams) if streams else ""
    return Stage("done" if best else "partial", summary + (f" · {detail}" if detail else ""),
                 {"settings.xml": _rel(nodes[-1] / "settings.xml", root)} if (nodes[-1] / "settings.xml").exists() else {})


def _video(day_dir: Path, sess_name: str, root: Path) -> Stage:
    m = SESSION_RE.match(sess_name)
    if not m:
        return Stage("n/a")
    y, mo, d, hh, mm, _ = m.groups()
    # the camera starts within a minute or two of Open Ephys; take the nearest file of that day
    cands = []
    for v in day_dir.glob(f"ExperimentVideo_{y}-{mo}-{d}_*.mjpeg"):
        if not _visible(v):
            continue
        hm = v.stem.rsplit("_", 1)[-1]
        if hm.isdigit() and len(hm) == 4:
            delta = abs((int(hm[:2]) * 60 + int(hm[2:])) - (int(hh) * 60 + int(mm)))
            if delta <= 3:
                cands.append((delta, v))
    if not cands:
        return Stage("missing", "no video file")
    v = min(cands)[1]
    size = v.stat().st_size
    if size == 0:
        return Stage("partial", "video file is empty (0 bytes)")
    ts = v.with_name(v.stem + "_timestamps.csv")
    frames = max(_count_lines(ts) - 1, 0) if ts.exists() and ts.stat().st_size else None
    s = f"{size / 1e9:.1f} GB" + (f" · {frames:,} frames" if frames is not None else "")
    return Stage("done" if (frames or 0) > 100 else "partial", s if frames else s + " · few or no timestamps")


def _decision_log(sess: Path, root: Path) -> Stage:
    logs = sorted(p for p in sess.glob("*_decisions_*.csv") if _visible(p))
    if not logs:
        return Stage("missing", "none (plugin build before the log)")
    n = sum(max(_count_lines(p) - 1, 0) for p in logs)
    return Stage("done", f"{len(logs)} log{'s' * (len(logs) > 1)} · ~{n:,} rows", {"log": _rel(logs[-1], root)})


def _day_folder_owner(folder: Path, sessions: list[str]) -> str | None:
    """Which of a day's sessions a ``_analysis/YYYYMMDD`` folder belongs to: the one its notes name (README,
    inventory, summaries), else the first of the day (the folder was made when it was the only one)."""
    for f in ("README.md", "DATA_INVENTORY.md", "swr/summary.json", "imu_orientation/summary.json"):
        try:
            txt = (folder / f).read_text(errors="ignore")
        except OSError:
            continue
        named = [s for s in sessions if s in txt]
        if len(named) == 1:
            return named[0]
    return sorted(sessions)[0] if sessions else None


def analysis_key(ana: Path, day: str, hhmm: str, day_sessions: list[str], session: str) -> str:
    """``YYYYMMDD_HHMM`` when that folder exists; else ``YYYYMMDD`` when it is this session's (the only one that
    day, or the one the folder's notes name: a day folder from before later recordings that day)."""
    if (ana / f"{day}_{hhmm}").is_dir():
        return f"{day}_{hhmm}"
    if (ana / day).is_dir() and (len(day_sessions) == 1 or _day_folder_owner(ana / day, day_sessions) == session):
        return day
    return ""


def _analyzed(d: Path | None, root: Path) -> Stage:
    if d is None:
        return Stage("missing", "no _analysis folder")
    cand = d / "swr" / "candidates.csv"
    others = [a for a in ANALYSES if (d / a).exists()]
    links = {n: _rel(d / n / "index.html", root) for n in ("swr", "laminar", "swr_csd")
             if (d / n / "index.html").exists()}
    if cand.exists():
        n = max(_count_lines(cand) - 1, 0)
        return Stage("done", f"{n:,} offline SWR candidates" + (f" · also {', '.join(others)}" if others else ""), links)
    return Stage("partial" if others else "missing", ("ran " + ", ".join(others)) if others else "nothing yet", links)


def _label_counts(p: Path) -> Counter:
    with open(p, newline="") as fh:
        return Counter((r.get("label") or "").strip().lower() for r in csv.DictReader(fh))


def _review(d: Path | None, root: Path) -> Stage:
    if d is None:
        return Stage("missing")
    page = d / "swr" / "review" / "index.html"
    blind = sorted(p for p in (d / "swr").glob("*_review_blind.zip") if _visible(p))
    if page.exists():
        return Stage("done", "review page built" + (" · blind bundle" if blind else ""), {"review": _rel(page, root)})
    return Stage("missing", "no review page")


def _labeled(d: Path | None, root: Path, extra: list[Path]) -> Stage:
    files = []
    if d is not None:
        files += sorted(p for p in (d / "swr" / "labels").glob("*_labels*.csv") if _visible(p))
    files += [p for p in extra if p not in files]
    proxy = d is not None and any(_visible(p) for p in (d / "swr" / "labels_proxy").glob("*.csv"))
    if not files:
        return Stage("missing", "offline proxy labels only (not hand labels)" if proxy else "not labeled")
    parts, complete, any_label = [], True, False
    for p in files:
        c = _label_counts(p)
        n = sum(c.values())
        blank = c.get("", 0)
        complete &= blank == 0 and n > 0
        any_label |= n > blank
        lab = " / ".join(f"{c[k]} {k}" for k in ("yes", "no", "unsure") if c.get(k))
        parts.append(f"{p.name}: {lab or 'none yet'}" + (f" ({n - blank} of {n} labeled)" if blank else ""))
    state = "done" if complete else ("partial" if any_label else "missing")
    return Stage(state, "; ".join(parts), {p.name: _rel(p, root) for p in files if root in p.parents})


def _backtested(ana: Path, day: str, hhmm: str, akey: str, folder: str, repo_configs: list[Path],
                root: Path) -> Stage:
    hits: list[str] = []
    res = ana / day / "replay" / "results"
    if res.is_dir():
        owns_day = akey == day          # the day folder is this session's: its replay results are too
        for p in res.iterdir():
            if _visible(p) and (owns_day or hhmm in p.name):
                hits.append(p.name)
    cfgs = [c.name for c in repo_configs if folder.split("/")[-1] in c.read_text(errors="ignore")]
    if not hits and not cfgs:
        return Stage("missing", "no replay results")
    s = []
    if hits:
        runs = [h for h in hits if not Path(h).suffix]
        s.append(f"{len(runs)} replay runs, {len(hits) - len(runs)} result files on the drive")
    if cfgs:
        s.append("repo configs: " + ", ".join(sorted(cfgs)))
    return Stage("done", " · ".join(s), {"results": _rel(res, root)} if res.is_dir() else {})


def scan(animal_dir: Path, meta: dict[str, dict[str, Any]] | None = None, analysis_dir: Path | None = None,
         repo_configs: list[Path] | None = None, repo_labels: list[Path] | None = None) -> list[SessionStatus]:
    """One ``SessionStatus`` per Open Ephys session folder under ``animal_dir``, oldest first."""
    root = Path(animal_dir)
    ana = Path(analysis_dir) if analysis_dir else root / "_analysis"
    meta = meta or {}
    animal = root.name
    sessions = sorted((p for p in root.glob("*/*") if p.is_dir() and SESSION_RE.match(p.name)),
                      key=lambda p: p.name)
    per_day = Counter(p.name[:10] for p in sessions)
    out = []
    for sess in sessions:
        y, mo, d, hh, mm, ss = SESSION_RE.match(sess.name).groups()
        day, hhmm = f"{y}{mo}{d}", f"{hh}{mm}"
        day_sessions = [p.name for p in sessions if p.name[:10] == sess.name[:10]]
        akey = analysis_key(ana, day, hhmm, day_sessions, sess.name)
        adir = ana / akey if akey else None
        extra = [p for p in (repo_labels or []) if p.name.startswith(day)
                 and (per_day[sess.name[:10]] == 1 or hhmm in p.name)]
        key = f"{animal}/{sess.name}"
        stages = {
            "recorded": _recorded(sess, root),
            "video": _video(sess.parent, sess.name, root),
            "decision log": _decision_log(sess, root),
            "analyzed": _analyzed(adir, root),
            "review page": _review(adir, root),
            "labeled": _labeled(adir, root, extra),
            "backtested": _backtested(ana, day, hhmm, akey, _rel(sess, root), repo_configs or [], root),
        }
        m = meta.get(key, {})
        out.append(SessionStatus(key, animal, f"{y}-{mo}-{d}", f"{hh}:{mm}:{ss}", _rel(sess, root), akey, stages,
                                 m.get("context", ""), m.get("arena", ""), m.get("notes", ""),
                                 bool(m.get("confirmed", False))))
    return out
