#!/usr/bin/env python
"""
author: May Lynn Espinola
email : maylynnespinola {at} gmail {dot} com
Read-only inspector for run folders.

    .venv/bin/python scripts/viewer.py --runs-root runs --port 8770
    # then open http://127.0.0.1:8770 ON THAT MACHINE, or forward the port

Reads files. Never writes to a run folder, never loads model weights,
never starts or stops training. Missing data is reported as missing and
is never filled in from another run.

"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

RUNS_ROOT = Path("runs")


# ----------------------------------------------------------------------
# reading
# ----------------------------------------------------------------------

def read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue          # a partial last line while training writes
    return rows[-limit:] if limit else rows


def describe_run(directory: Path) -> dict:
    metrics = directory / "metrics.jsonl"
    config = directory / "config.json"
    kind = "training" if metrics.exists() else (
        "evaluation" if (directory / "summary.json").exists() else "other"
    )
    return {
        "name": directory.name,
        "kind": kind,
        "updates": len(read_jsonl(metrics)),
        "has_config": config.exists(),
        "modified": max(
            (p.stat().st_mtime for p in directory.glob("*") if p.is_file()),
            default=0.0,
        ),
    }


def list_runs(root: Path) -> list[dict]:
    if not root.is_dir():
        return []
    runs = [describe_run(p) for p in root.iterdir() if p.is_dir()]
    return sorted(runs, key=lambda r: r["modified"], reverse=True)


def load_run(root: Path, name: str) -> dict:
    if not name or Path(name).name != name or name in {".", ".."}:
        return {"error": "invalid run name"}
    directory = root / name
    if not directory.is_dir():
        return {"error": f"no such run: {name}"}

    config = None
    config_path = directory / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text())

    summary = None
    summary_path = directory / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())

    checkpoints = sorted(
        p.name for p in (directory / "checkpoints").glob("*")
        if p.is_dir()
    ) if (directory / "checkpoints").is_dir() else []

    return {
        "name": name,
        "config": config,
        "summary": summary,
        "metrics": read_jsonl(directory / "metrics.jsonl"),
        "episodes": read_jsonl(directory / "episodes.jsonl", limit=100),
        "decisions": read_jsonl(directory / "decisions.jsonl", limit=100),
        "checkpoints": checkpoints,
        "live": json.loads((directory / "live.json").read_text()) if (directory / "live.json").exists() else None,
    }


# ----------------------------------------------------------------------
# page
# ----------------------------------------------------------------------

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>glimmer-rl runs</title>
<style>
 :root{--bg:#0f1115;--fg:#e6e8ec;--dim:#8b93a3;--line:#2a2f3a;--accent:#7aa2f7}
 body{margin:0;background:var(--bg);color:var(--fg);
      font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}
 header{padding:12px 16px;border-bottom:1px solid var(--line);
        display:flex;gap:12px;align-items:center;flex-wrap:wrap}
 select{background:#171a21;color:var(--fg);border:1px solid var(--line);
        padding:6px 8px;border-radius:6px;font:inherit}
 main{padding:16px;display:grid;gap:16px;
      grid-template-columns:repeat(auto-fit,minmax(340px,1fr))}
 .card{background:#141720;border:1px solid var(--line);border-radius:10px;padding:12px}
 .card h2{margin:0 0 8px;font-size:12px;letter-spacing:.08em;
          text-transform:uppercase;color:var(--dim);font-weight:600}
 .missing{color:var(--dim);font-style:italic}
 table{border-collapse:collapse;width:100%}
 td{padding:2px 8px 2px 0;vertical-align:top}
 td:first-child{color:var(--dim);white-space:nowrap}
 pre{margin:0;max-height:260px;overflow:auto;font-size:12px;color:var(--dim)}
 svg{width:100%;height:150px;display:block}
 .live{grid-column:1/-1}.frames{display:flex;gap:10px;flex-wrap:wrap}
 .frames img{width:min(320px,100%);image-rendering:auto;border-radius:6px}
 .live pre{white-space:pre-wrap;max-height:360px;color:var(--fg)}
</style></head>
<body>
<header>
  <strong style="color:var(--accent)">glimmer-rl</strong>
  <select id="run"></select>
  <span id="meta" class="missing"></span>
</header>
<main id="main"></main>
<script>
const qs = new URLSearchParams(location.search);

function chart(rows, key, color){
  const pts = rows.map((r,i)=>[i, r[key]]).filter(p=>typeof p[1]==='number');
  if(!pts.length) return '<div class="missing">no data</div>';
  const ys = pts.map(p=>p[1]);
  let lo = Math.min(...ys), hi = Math.max(...ys);
  if(hi-lo < 1e-9){ hi = lo + 1; lo = lo - 1; }
  const W=400, H=150, P=18;
  const x = i => P + i*(W-2*P)/Math.max(1, pts.length-1);
  const y = v => H-P - (v-lo)*(H-2*P)/(hi-lo);
  const d = pts.map((p,i)=>`${i?'L':'M'}${x(i).toFixed(1)},${y(p[1]).toFixed(1)}`).join('');
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
    <path d="${d}" fill="none" stroke="${color}" stroke-width="1.6"/>
    <text x="${P}" y="12" fill="#8b93a3" font-size="10">${hi.toFixed(3)}</text>
    <text x="${P}" y="${H-4}" fill="#8b93a3" font-size="10">${lo.toFixed(3)}</text>
  </svg>`;
}

function table(obj){
  if(!obj) return '<div class="missing">not recorded</div>';
  return '<table>' + Object.entries(obj).map(([k,v])=>
    `<tr><td>${k}</td><td>${typeof v==='object'?JSON.stringify(v):v}</td></tr>`
  ).join('') + '</table>';
}

async function show(name){
  const data = await (await fetch('/api/run?name='+encodeURIComponent(name))).json();
  if(document.getElementById('run').value !== name) return;
  const m = data.metrics || [];
  const last = m[m.length-1] || null;
  document.getElementById('meta').textContent =
    m.length ? `${m.length} updates` : 'no metrics yet';

  const cards = [];
  const push = (title, body) => cards.push(`<div class="card"><h2>${title}</h2>${body}</div>`);

  cards.push('<div class="card live" id="live"><h2>Live decision</h2><div id="live-content"></div></div>');

  push('mean reward', chart(m,'mean_reward','#7aa2f7'));
  push('success rate', chart(m,'success_rate','#9ece6a'));
  push('approx KL', chart(m,'approx_kl','#e0af68'));
  push('clip fraction', chart(m,'clipfrac','#bb9af7'));
  push('value loss', chart(m,'value_loss','#f7768e'));
  push('grad norm', chart(m,'grad_norm','#7dcfff'));
  push('latest update', table(last));
  push('run summary', table(data.summary));
  push('checkpoints', (data.checkpoints||[]).length
       ? '<pre>'+data.checkpoints.join('\\n')+'</pre>'
       : '<div class="missing">none saved</div>');
  push('config', data.config
       ? '<pre>'+JSON.stringify(data.config,null,1)+'</pre>'
       : '<div class="missing">no config.json</div>');
  push('last episodes', (data.episodes||[]).length
       ? '<pre>'+data.episodes.slice(-20).map(e=>JSON.stringify(e)).join('\\n')+'</pre>'
       : '<div class="missing">none recorded</div>');
  push('last decisions', (data.decisions||[]).length
       ? '<pre>'+data.decisions.slice(-20).map(e=>JSON.stringify(e)).join('\\n')+'</pre>'
       : '<div class="missing">none recorded</div>');

  document.getElementById('main').innerHTML = cards.join('');
  const root=document.getElementById('live-content'), live=data.live;
  if(!live){root.textContent='No live snapshot yet. Start a new evaluation or training run.'; return;}
  const add=(title,value)=>{const h=document.createElement('h3');h.textContent=title;root.appendChild(h);const p=document.createElement('pre');p.textContent=typeof value==='string'?value:JSON.stringify(value,null,2);root.appendChild(p);};
  add('Status', `${live.phase} · ${new Date(live.timestamp*1000).toLocaleString()} · ${JSON.stringify(live.task)}`);
  add('System prompt',live.system_prompt);
  (live.history||[]).forEach((item,i)=>{
    add(`Observation ${i+1}`,item.text);
    const frames=document.createElement('div');frames.className='frames';
    (item.images||[]).forEach((src,j)=>{const box=document.createElement('figure');const img=document.createElement('img');img.src=src;img.alt=(live.camera_names||[])[j]||`Camera ${j+1}`;const caption=document.createElement('figcaption');caption.textContent=img.alt;box.append(img,caption);frames.appendChild(box);});
    root.appendChild(frames);
    if(item.reply!==null) add(`Reply ${i+1}`,item.reply);
  });
  if(live.decision) add('Decision and reward',live.decision);
  if(live.previous_decision) add('Previous decision and reward',live.previous_decision);
  add('Simulator state before',live.state_before);
  if(live.state_after) add('Simulator state after',live.state_after);
  add('Reward potential before',live.potential_detail_before);
  if(live.potential_detail_after) add('Reward potential after',live.potential_detail_after);
  add('Reward settings',live.reward_config);
}

async function boot(){
  const runs = await (await fetch('/api/runs')).json();
  const select = document.getElementById('run');
  select.innerHTML = runs.map(r=>
    `<option value="${r.name}">${r.name} (${r.kind}, ${r.updates})</option>`
  ).join('');
  const wanted = qs.get('run');
  if(wanted && runs.some(r=>r.name===wanted)) select.value = wanted;
  select.onchange = () => {
    history.replaceState(null,'','?run='+encodeURIComponent(select.value));
    show(select.value);
  };
  if(runs.length) show(select.value);
  else document.getElementById('main').innerHTML =
    '<div class="card"><h2>no runs</h2><div class="missing">nothing in the runs root yet</div></div>';
}
boot();
setInterval(async()=>{ const s=document.getElementById('run'); const selected=s.value;
  const runs=await (await fetch('/api/runs')).json();
  const known=new Set([...s.options].map(o=>o.value));
  runs.forEach(r=>{if(!known.has(r.name)){const o=document.createElement('option');o.value=r.name;o.textContent=`${r.name} (${r.kind})`;s.appendChild(o);}});
  if(!selected && runs.length) s.value=runs[0].name;
  if(s.value) show(s.value);
}, 5000);
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:      # quiet
        pass

    def _send(self, body: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send(PAGE.encode(), "text/html; charset=utf-8")
        elif parsed.path == "/api/runs":
            payload = json.dumps(list_runs(RUNS_ROOT)).encode()
            self._send(payload, "application/json")
        elif parsed.path == "/api/run":
            name = parse_qs(parsed.query).get("name", [""])[0]
            payload = json.dumps(load_run(RUNS_ROOT, name)).encode()
            self._send(payload, "application/json")
        else:
            self.send_error(404)


def main() -> None:
    global RUNS_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    RUNS_ROOT = args.runs_root
    print(f"[viewer] {RUNS_ROOT.resolve()} -> http://{args.host}:{args.port}")
    # Bound to localhost by default: this serves run contents, and a
    # shared lab machine is not the place to open that to the network.
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
