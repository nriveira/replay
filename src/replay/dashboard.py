"""The session status page: every recording, its pipeline stage, and what the animal was doing.

``replay-sessions U1`` serves it on http://127.0.0.1:8765 (local only). The page rescans the drive on every
load, so it is never stale, and its Save buttons write the behavioural context to the metadata file
(``metadata/sessions.toml``). Links open the analysis pages (review page, laminar, swr) through the same
server, read-only and confined to the animal's folder. ``--html out.html`` writes a static copy instead.
"""
from __future__ import annotations

import html
import json
import mimetypes
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

from .catalog import CONTEXTS, STAGES, SessionStatus, load_metadata, scan, update_metadata

COLOURS = {"done": "#1a7f37", "partial": "#bf8700", "missing": "#afb8c1", "n/a": "#d0d7de"}
SHORT = {"recorded": "rec", "video": "video", "decision log": "log", "analyzed": "analyzed",
         "review page": "review", "labeled": "labels", "backtested": "backtest"}

CSS = """
body{font:14px/1.4 -apple-system,system-ui,sans-serif;margin:24px;color:#1f2328;background:#fff}
h1{font-size:20px;margin:0 0 4px} .sub{color:#57606a;margin-bottom:16px}
.bar{display:flex;gap:12px;align-items:center;margin:12px 0 16px;flex-wrap:wrap}
.tally span{display:inline-block;margin-right:14px}
table{border-collapse:collapse;width:100%} th,td{padding:8px 10px;border-bottom:1px solid #d8dee4;vertical-align:top;text-align:left}
th{background:#f6f8fa;font-weight:600;position:sticky;top:0;z-index:1}
tr.day td{background:#f6f8fa;font-weight:600;color:#57606a;padding:4px 10px}
.pill{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:3px;vertical-align:middle}
.chip{display:inline-block;padding:1px 7px;border-radius:10px;margin:0 3px 3px 0;font-size:12px;color:#fff;cursor:help}
.chip.missing{color:#57606a;background:#eaeef2!important} .gap{color:#9a6700;font-size:12px;font-weight:400}
td.sess{white-space:nowrap}
.stage{font-weight:600;white-space:nowrap} .detail{color:#57606a;font-size:12px;margin-top:3px;max-width:520px}
.detail div{margin:1px 0} .detail b{color:#1f2328;font-weight:600}
a{color:#0969da;text-decoration:none} a:hover{text-decoration:underline}
select,input{font:inherit;padding:3px 5px;border:1px solid #d0d7de;border-radius:5px}
input.notes{width:220px} input.arena{width:130px}
button{font:inherit;padding:3px 10px;border-radius:5px;border:1px solid #d0d7de;background:#f6f8fa;cursor:pointer}
.ctx{white-space:nowrap} .guess{color:#9a6700;font-size:12px} .ok{color:#1a7f37;font-size:12px}
.legend .pill{cursor:default}
details summary{cursor:pointer;color:#0969da;font-size:12px}
"""

JS = """
async function save(key, btn){
  const row = btn.closest('tr');
  const body = {key, context: row.querySelector('select').value,
                arena: row.querySelector('.arena').value, notes: row.querySelector('.notes').value};
  const r = await fetch('/api/context', {method:'POST', headers:{'Content-Type':'application/json'},
                                          body: JSON.stringify(body)});
  const msg = row.querySelector('.msg');
  msg.textContent = r.ok ? 'saved' : 'error: ' + await r.text();
  msg.className = 'msg ' + (r.ok ? 'ok' : 'guess');
  if (r.ok) row.dataset.context = body.context;
}
function filt(){
  const c = document.getElementById('fctx').value, s = document.getElementById('fstage').value;
  document.querySelectorAll('tr.s').forEach(r => {
    r.hidden = (c && r.dataset.context !== c) || (s && !r.dataset.stage.startsWith(s));
  });
}
"""


def _link(rel: str, label: str, live: bool, root: Path) -> str:
    href = "/files/" + quote(rel) if live else (root / rel).as_uri()
    return f'<a href="{href}" target="_blank">{html.escape(label)}</a>'


def render(sessions: list[SessionStatus], root: Path, meta_path: Path, live: bool = True) -> str:
    tally = {s: sum(1 for x in sessions if x.stages[s].state == "done") for s in STAGES}
    head = "".join(f"<th>{s}</th>" for s in ["Session", "Stage", "Pipeline", "What the animal was doing"])
    rows, day = [], None
    for x in sessions:
        if x.day != day:
            day = x.day
            n = sum(1 for y in sessions if y.day == day)
            rows.append(f'<tr class="day"><td colspan="4">{day} · {n} recording{"s" * (n > 1)}</td></tr>')
        pills, details = [], []
        for name in STAGES:
            st = x.stages[name]
            tip = html.escape(f"{name}: {st.state}" + (f" - {st.summary}" if st.summary else ""))
            pills.append(f'<span class="chip {st.state}" style="background:{COLOURS[st.state]}" title="{tip}">'
                         f'{SHORT[name]}</span>')
            links = " ".join(_link(r, l, live, root) for l, r in st.links.items())
            if st.summary or links:
                details.append(f"<div><b>{name}</b> {html.escape(st.summary)} {links}</div>")
        opts = "".join(f'<option{" selected" * (c == x.context)}>{html.escape(c)}</option>' for c in [""] + CONTEXTS)
        if x.context and x.context not in CONTEXTS:
            opts += f"<option selected>{html.escape(x.context)}</option>"
        flag = ('<span class="ok">confirmed</span>' if x.confirmed else
                '<span class="guess">inferred, please check</span>' if x.context else "")
        if live:
            ctx = (f'<div class="ctx"><select>{opts}</select> '
                   f'<input class="arena" placeholder="arena / size" value="{html.escape(x.arena)}"> '
                   f'<input class="notes" placeholder="notes" value="{html.escape(x.notes)}"> '
                   f'<button onclick="save({html.escape(json.dumps(x.key))}, this)">Save</button> '
                   f'<span class="msg">{flag}</span></div>')
        else:
            ctx = (f"<b>{html.escape(x.context or '—')}</b> {html.escape(x.arena)} "
                   f"<div class='detail'>{html.escape(x.notes)}</div> {flag}")
        analysis = f"<br>_analysis/{x.analysis_key}" if x.analysis_key else ""
        gaps = "".join(f'<div class="gap">{html.escape(g)}: {html.escape(x.stages[g].state)}</div>' for g in x.gaps)
        rows.append(
            f'<tr class="s" data-context="{html.escape(x.context)}" data-stage="{html.escape(x.stage)}">'
            f"<td class='sess'><b>{x.time[:5]}</b><div class='detail'>{html.escape(x.folder.split('/')[-1])}{analysis}</div></td>"
            f'<td class="stage">{html.escape(x.stage)}{gaps}</td>'
            f"<td>{''.join(pills)}<details><summary>details</summary><div class='detail'>{''.join(details)}</div>"
            f"</details></td><td>{ctx}</td></tr>")
    legend = " ".join(f'<span><span class="pill" style="background:{c}"></span>{s}</span>' for s, c in COLOURS.items()
                      if s != "n/a")
    fctx = "".join(f"<option>{c}</option>" for c in CONTEXTS)
    fstage = "".join(f"<option>{s}</option>" for s in STAGES if s not in ("video", "decision log"))
    tallies = " ".join(f"<span><b>{tally[s]}</b> {s}</span>" for s in STAGES)
    root_name = html.escape(root.name)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{root_name} sessions · replay</title>
<style>{CSS}</style><script>{JS}</script></head><body>
<h1>{root_name}: recording sessions</h1>
<div class="sub">{len(sessions)} sessions read from the drive. Hover a stage for what was found; "details" lists it all.
Context is saved to <code>{html.escape(str(meta_path))}</code>.</div>
<div class="bar"><span class="tally">{tallies}</span></div>
<div class="bar legend">{legend}
 <span>Filter: <select id="fctx" onchange="filt()"><option value="">any context</option>{fctx}</select>
 <select id="fstage" onchange="filt()"><option value="">any stage</option>{fstage}</select></span></div>
<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    app: "Dashboard"

    def log_message(self, *a) -> None:  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str = "text/html; charset=utf-8") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/":
                return self._send(200, self.app.page().encode())
            if path == "/api/sessions":
                body = json.dumps([s.to_dict() for s in self.app.sessions()], indent=1)
                return self._send(200, body.encode(), "application/json")
            if path.startswith("/files/"):
                f = self.app.resolve(unquote(path[len("/files/"):]))
                if f is None:
                    return self._send(404, b"not found")
                ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
                return self._send(200, f.read_bytes(), ctype)
            self._send(404, b"not found")
        except Exception as e:  # show the error rather than drop the connection
            self._send(500, f"error: {e}".encode(), "text/plain")

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/context":
            return self._send(404, b"not found")
        try:
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            keys = {s.key for s in self.app.sessions()}
            if d.get("key") not in keys:
                return self._send(400, b"unknown session", "text/plain")
            with self.app.lock:
                m = update_metadata(self.app.meta_path, d["key"], d.get("context", ""), d.get("arena", ""),
                                    d.get("notes", ""))
            self._send(200, json.dumps(m).encode(), "application/json")
        except Exception as e:
            self._send(400, f"error: {e}".encode(), "text/plain")


class Dashboard:
    def __init__(self, root: Path, meta_path: Path, analysis_dir: Path | None = None,
                 repo_configs: list[Path] | None = None, repo_labels: list[Path] | None = None):
        self.root, self.meta_path, self.analysis_dir = Path(root), Path(meta_path), analysis_dir
        self.repo_configs, self.repo_labels = repo_configs or [], repo_labels or []
        self.lock = threading.Lock()

    def sessions(self) -> list[SessionStatus]:
        return scan(self.root, load_metadata(self.meta_path), self.analysis_dir, self.repo_configs, self.repo_labels)

    def page(self, live: bool = True) -> str:
        return render(self.sessions(), self.root, self.meta_path, live)

    def resolve(self, rel: str) -> Path | None:
        """A file under the animal folder, or None (no escaping it with .. or links)."""
        f = (self.root / rel).resolve()
        root = self.root.resolve()
        return f if f.is_file() and (f == root or root in f.parents) else None

    def serve(self, port: int = 8765, host: str = "127.0.0.1") -> ThreadingHTTPServer:
        handler = type("Handler", (_Handler,), {"app": self})
        return ThreadingHTTPServer((host, port), handler)
