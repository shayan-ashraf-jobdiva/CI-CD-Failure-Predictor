"""Live dashboard for the prediction API: one self-contained HTML page (no external assets) that polls
``/dashboard/data``. Read-only; it never triggers retraining or promotion."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

DEFAULT_MONITOR_REPORT = "logs/monitor.json"
DEFAULT_AUTOPILOT_LOG = "logs/autopilot.jsonl"


def _finite(v):
    """JSON responses cannot carry NaN/inf; the page shows None as n/a."""
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_finite(x) for x in v]
    return None if isinstance(v, float) and not math.isfinite(v) else v


def monitor_summary(path: str | None = None) -> dict:
    """Condensed view of the last monitor report (written by ``iew.mlops.monitor --out``)."""
    p = Path(path or os.environ.get("MONITOR_REPORT", DEFAULT_MONITOR_REPORT))
    if not p.is_file():
        return {"available": False}
    try:
        rep = json.loads(p.read_text(encoding="utf-8"))
        drift, perf, dec = rep["drift"], rep["performance"], rep["decision"]
    except (OSError, ValueError, KeyError):
        return {"available": False, "error": "report unreadable"}
    metrics = drift.get("metrics", {})
    worst = sorted(((n, m.get("psi", 0.0)) for n, m in metrics.items() if n in drift.get("drifted_metrics", [])),
                   key=lambda kv: -kv[1])[:5]
    return _finite({
        "available": True,
        "created_utc": rep.get("created_utc"),
        "model": rep.get("model", {}).get("name"),
        "dataset_id": rep.get("model", {}).get("dataset_id"),
        "n_predictions": rep.get("n_predictions"),
        "drift_detected": dec.get("drift_detected"),
        "drift_share": drift.get("drift_share"),
        "drifted_metrics": [{"metric": n, "psi": psi} for n, psi in worst],
        "performance_judged": dec.get("performance_judged"),
        "pr_auc": None if perf.get("insufficient_data") else perf.get("pr_auc"),
        "reference_pr_auc": rep.get("reference_pr_auc"),
        "retrain_recommended": dec.get("retrain_recommended"),
        "reasons": dec.get("reasons", []),
        "accuracy": None if perf.get("insufficient_data") else {
            k: perf.get(k) for k in ("alert_precision", "alert_recall", "alert_false_positive_rate", "roc_auc", "positive_rate")},
        "business": None if perf.get("insufficient_data") else {
            k: perf.get(k) for k in ("n_incidents", "n_warned", "incident_recall", "median_lead_s", "false_alarms_per_machine_hour")},
    })





def autopilot_summary(path: str | None = None) -> dict:
    """Last cycle of the automated retrain-and-deploy loop (``iew.mlops.autopilot``), if it is running."""
    p = Path(path or os.environ.get("AUTOPILOT_LOG", DEFAULT_AUTOPILOT_LOG))
    try:
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rec = json.loads(lines[-1]) if lines else None
    except (OSError, ValueError):
        rec = None
    if not isinstance(rec, dict):
        return {"available": False}
    return {"available": True, "time_utc": rec.get("time_utc"), "action": rec.get("action"),
            "summary": rec.get("summary", rec.get("action")), "cycles": len(lines),
            "deployments": sum('"action": "deployed"' in ln for ln in lines)}

# Visual design ported from the group's Meridian dashboard (iew-app); data is the live API, never simulated.
DASHBOARD_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Meridian | Incident Early-Warning</title>
<style>
:root{--bg-canvas:#0B0F17;--bg-surface:#131926;--bg-inset:#0E131D;--border-subtle:#222B3E;--border-strong:#334155;
--text-primary:#F1F5F9;--text-secondary:#94A3B8;--text-muted:#64748B;--accent-telemetry:#06B6D4;--accent-mlops:#818CF8;
--state-normal:#10B981;--state-normal-fill:rgba(16,185,129,.12);--state-elevated:#F59E0B;--state-elevated-fill:rgba(245,158,11,.12);
--state-warning:#F97316;--state-warning-fill:rgba(249,115,22,.15);--state-breach:#EF4444;--state-breach-fill:rgba(239,68,68,.15);--track:#1E293B;
--sans:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;--mono:"JetBrains Mono","Fira Code",ui-monospace,monospace}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg-canvas);color:var(--text-primary);font:14px/1.45 var(--sans)}
.mono{font-family:var(--mono);font-variant-numeric:tabular-nums}.na{color:var(--text-muted)}
svg.i{width:1em;height:1em;vertical-align:-.15em;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
:focus-visible{outline:2px solid var(--accent-telemetry);outline-offset:2px}
.top{display:flex;flex-wrap:wrap;gap:10px 20px;align-items:center;justify-content:space-between;padding:12px 22px;border-bottom:1px solid var(--border-subtle);background:var(--bg-surface)}
.brand{display:flex;align-items:center;gap:12px}.brand svg{width:40px;height:40px}
.wordmark{font-weight:800;letter-spacing:.14em;font-size:18px;line-height:1}.subtitle{color:var(--text-secondary);font-size:12px;margin-top:3px}
.hright{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.pill{display:inline-flex;gap:6px;align-items:center;border:1px solid var(--border-subtle);border-radius:999px;padding:3px 10px;font-size:12px;background:var(--bg-inset);color:var(--text-secondary);white-space:nowrap}
.pill b{color:var(--text-primary);font-weight:600}.pill.mlops{border-color:#3b3f78;color:#C7D2FE}
.dot{width:8px;height:8px;border-radius:50%;background:var(--text-muted);display:inline-block}
.dot.live{background:var(--accent-telemetry)}.dot.bad{background:var(--state-breach)}
.sub{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center;padding:8px 22px;border-bottom:1px solid var(--border-subtle);color:var(--text-secondary);font-size:12.5px}
.banner{margin:14px 22px 0;padding:12px 16px;border-radius:10px;display:flex;gap:12px;align-items:center;border:1px solid var(--border-subtle);background:var(--bg-inset)}
.banner svg.i{font-size:22px;flex:none}.banner b{display:block;font-size:16px}.banner span{color:var(--text-secondary)}
.banner.normal{border-color:var(--state-normal);background:var(--state-normal-fill);color:var(--state-normal)}
.banner.elevated{border-color:var(--state-elevated);background:var(--state-elevated-fill);color:var(--state-elevated)}
.banner.warning{border-color:var(--state-warning);background:var(--state-warning-fill);color:var(--state-warning)}
.banner.err{border-color:var(--state-breach);background:var(--state-breach-fill);color:#FCA5A5}
.banner b{color:var(--text-primary)}
main{display:grid;grid-template-columns:repeat(12,1fr);gap:14px;padding:14px 22px 20px}
.card{background:var(--bg-surface);border:1px solid var(--border-subtle);border-radius:12px;padding:14px 16px;min-width:0}
.card>h2{font-size:11.5px;letter-spacing:.1em;text-transform:uppercase;color:var(--text-secondary);margin:0 0 10px;font-weight:600}
.c4{grid-column:span 4}.c5{grid-column:span 5}.c6{grid-column:span 6}.c7{grid-column:span 7}.c8{grid-column:span 8}.c12{grid-column:span 12}
@media (max-width:1100px){.c4,.c5,.c6,.c7,.c8{grid-column:span 12}}
#gauge{width:100%;max-width:300px;display:block;margin:0 auto}
.g-track{fill:none;stroke:var(--track);stroke-width:16}.g-fg{fill:none;stroke-width:16;transition:stroke-dasharray .4s,stroke .3s}
#gVal{font:700 34px var(--mono);fill:var(--text-primary);text-anchor:middle}#gVal.na{fill:var(--text-muted)}
.gscale{font:10px var(--mono);fill:var(--text-muted)}
.badge{display:inline-flex;gap:7px;align-items:center;font-weight:700;border-radius:8px;padding:5px 11px;border:1px solid var(--border-subtle);background:var(--bg-inset);color:var(--text-muted);white-space:nowrap}
.badge.normal{color:var(--state-normal);background:var(--state-normal-fill);border-color:var(--state-normal)}
.badge.elevated{color:var(--state-elevated);background:var(--state-elevated-fill);border-color:var(--state-elevated)}
.badge.warning{color:var(--state-warning);background:var(--state-warning-fill);border-color:var(--state-warning)}
.gmeta{text-align:center;margin-top:6px}.kn{margin-top:8px;font-size:12.5px;color:var(--text-secondary);text-align:center;line-height:1.6}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}@media (max-width:700px){.tiles{grid-template-columns:repeat(2,1fr)}}
.tile{background:var(--bg-inset);border:1px solid var(--border-subtle);border-radius:10px;padding:10px 12px;min-width:0}
.tile.breach{border:1.5px solid var(--state-breach);background:var(--state-breach-fill)}
.tile .l{color:var(--text-secondary);font-size:12px;display:flex;justify-content:space-between;gap:6px}
.tile .v{font:700 24px var(--mono);margin:3px 0 1px}.tile .v small{font:500 12px var(--sans);color:var(--text-secondary);margin-left:4px}
.tile .n{font-size:11.5px;color:var(--text-secondary)}.tile.good .v{color:var(--state-normal)}.tile.warn .v{color:var(--state-warning)}.tile.muted .v{color:var(--text-muted);font-size:18px}
canvas{display:block;width:100%}.tile canvas{height:30px;margin-top:5px}
.mgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:12px}
.m{background:var(--bg-inset);border:1px solid var(--border-subtle);border-radius:10px;padding:12px;cursor:pointer;text-align:left;color:inherit;font:inherit;width:100%}
.m:hover{border-color:var(--border-strong)}.m[aria-pressed=true]{border-color:var(--accent-telemetry);box-shadow:inset 0 0 0 1px var(--accent-telemetry)}
.m.alert{border-color:var(--state-warning)}
.mhead{display:flex;justify-content:space-between;align-items:center;gap:8px}.mname{font:600 14px var(--mono);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.say{color:var(--text-secondary);font-size:12.5px;margin:8px 0}
.zbar{position:relative;height:8px;border-radius:99px;display:flex;overflow:hidden}
.zbar span{height:100%}.z1{width:30%;background:var(--state-normal);opacity:.45}.z2{width:20%;background:var(--state-elevated);opacity:.5}.z3{width:50%;background:var(--state-warning);opacity:.45}
.zwrap{position:relative}.pin{position:absolute;top:-3px;width:4px;height:14px;border-radius:2px;background:var(--text-primary);transform:translateX(-2px);transition:left .5s}
.m canvas{height:34px;margin-top:8px}
.empty{padding:14px;color:var(--text-muted);border:1px dashed var(--border-strong);border-radius:10px}
#chRisk{height:200px}.cwrap{position:relative}
.tip{position:absolute;pointer-events:none;background:var(--bg-inset);border:1px solid var(--border-strong);border-radius:8px;padding:5px 9px;font:12px var(--mono);display:none;white-space:nowrap}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;color:var(--text-secondary);font-size:12px;margin-top:8px}
.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
.card.ml{border-top:2px solid var(--accent-mlops)}.card.ml>h2{color:#C7D2FE}
.todo{display:flex;gap:8px;align-items:center;font-weight:650;margin-bottom:12px;padding:9px 12px;border-radius:8px}
.todo.bad{color:var(--state-warning);background:var(--state-warning-fill);border:1px solid var(--state-warning)}
.todo.good{color:var(--state-normal);background:var(--state-normal-fill);border:1px solid var(--state-normal)}
.mlhead{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:10px;margin-bottom:12px}
.kv{background:var(--bg-inset);border:1px solid var(--border-subtle);border-radius:10px;padding:8px 10px}
.kv .k{font-size:11.5px;color:var(--text-secondary)}.kv .v{font:700 18px var(--mono)}.kv .v.good{color:var(--state-normal)}.kv .v.bad{color:var(--state-warning)}
.q{color:var(--text-secondary);font-size:12.5px;margin:4px 0 8px}
.pscale{display:flex;flex-wrap:wrap;gap:14px;font-size:11px;color:var(--text-secondary);margin:6px 0 10px}
.psi{display:grid;grid-template-columns:minmax(130px,190px) 1fr 52px 18px;gap:6px 10px;align-items:center;font-size:12.5px}
.psi .name{color:var(--text-secondary);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pbar{height:10px;background:var(--track);border-radius:99px;position:relative}
.pbar>span{position:absolute;left:0;top:0;bottom:0;border-radius:99px;transition:width .35s}
.pbar i{position:absolute;top:-3px;bottom:-3px;width:2px}.pbar i.m1{left:20%;background:var(--state-elevated)}.pbar i.m2{left:50%;background:var(--state-breach)}
.note{color:var(--text-secondary);font-size:12px;margin-top:10px}
code{font:12px var(--mono);background:var(--bg-inset);border:1px solid var(--border-subtle);padding:2px 6px;border-radius:6px;word-break:break-all;color:#CBD5E1}
.logwrap{max-height:300px;overflow:auto;border:1px solid var(--border-subtle);border-radius:10px;background:var(--bg-inset)}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th{position:sticky;top:0;background:var(--bg-inset);color:var(--text-secondary);text-align:left;font-weight:600;padding:6px 8px;border-bottom:1px solid var(--border-subtle)}
td{padding:6px 8px;border-bottom:1px solid #1a2233;vertical-align:top}
details.help{margin:0 22px 22px;background:var(--bg-inset);border:1px solid var(--border-subtle);border-radius:12px;padding:10px 16px}
details.help summary{cursor:pointer;color:var(--text-secondary);font-weight:600}
.help dt{font-weight:650;margin-top:10px}.help dd{margin:2px 0 6px;color:var(--text-secondary)}
footer{color:var(--text-muted);font-size:12px;padding:0 22px 24px}
.pulse{animation:pulse 1.6s ease-in-out infinite}@keyframes pulse{50%{box-shadow:0 0 0 5px rgba(249,115,22,.18)}}
@media (prefers-reduced-motion:reduce){.pulse{animation:none}.pin,.g-fg{transition:none}}
@media (max-width:520px){.top,.sub{padding-left:16px;padding-right:16px}main{padding:12px 16px}.banner,details.help{margin-left:16px;margin-right:16px}}
</style></head><body>
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
<symbol id="i-ok" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M8 12.5l3 3 5-6"/></symbol>
<symbol id="i-elev" viewBox="0 0 24 24"><path d="M12 3.5l9 16H3z"/><path d="M12 10v4.5M12 17.5v.1"/></symbol>
<symbol id="i-warn" viewBox="0 0 24 24"><path d="M6 17V11a6 6 0 0112 0v6l1.5 2h-15z"/><path d="M10 21h4"/></symbol>
<symbol id="i-breach" viewBox="0 0 24 24"><path d="M8 3h8l5 5v8l-5 5H8l-5-5V8z"/><path d="M9 9l6 6M15 9l-6 6"/></symbol>
<symbol id="i-none" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M8 12h8"/></symbol>
<symbol id="i-wait" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></symbol>
</svg>
<header class="top">
 <div class="brand">
  <svg viewBox="0 0 64 64" role="img" aria-label="Meridian emblem">
   <defs><linearGradient id="wg" x1="8" y1="40" x2="52" y2="14" gradientUnits="userSpaceOnUse"><stop offset="0" stop-color="#06B6D4"/><stop offset=".55" stop-color="#06B6D4"/><stop offset="1" stop-color="#F59E0B"/></linearGradient></defs>
   <circle cx="32" cy="32" r="22" fill="none" stroke="#06B6D4" stroke-width="2.4" stroke-dasharray="26 4 40 4 30 4"/>
   <circle cx="32" cy="32" r="16.5" fill="none" stroke="#06B6D4" stroke-width="1.8" stroke-dasharray="18 5 30 5 22 5" opacity=".8"/>
   <line x1="32" y1="3" x2="32" y2="61" stroke="#06B6D4" stroke-width="2.6" stroke-linecap="round"/>
   <line x1="7" y1="32" x2="58" y2="32" stroke="#06B6D4" stroke-width="2.6" stroke-linecap="round"/>
   <path d="M7 40h4c2 0 3-3 5-3s2 5 4 5 2-14 4-14 2 12 4 14 4-6 6-8 3 1 5 1 4-3 8-8" fill="none" stroke="url(#wg)" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
   <path d="M56 11l-9 1 6 6z" fill="#F59E0B"/><circle cx="46" cy="44" r="2.3" fill="#F59E0B"/>
  </svg>
  <div><div class="wordmark">MERIDIAN</div><div class="subtitle">Production Incident Early-Warning AI</div></div>
 </div>
 <div class="hright">
  <span class="pill"><span class="dot" id="dot"></span><span id="conn">Connecting…</span></span>
  <span class="pill mlops"><b>Model</b> <span id="pModel" class="mono na">n/a</span></span>
  <span class="pill mono" id="pClock">--:--:--</span>
 </div>
</header>
<div class="sub"><span id="horizonNote">Incident Early-Warning: watches your machines and warns shortly <em>before</em> a problem.</span><span id="knNote"></span></div>
<div id="hero" class="banner" role="status"></div>
<main>
 <section class="card c4" aria-labelledby="h-g">
  <h2 id="h-g">Warning level · <span id="gName" class="mono">no machine</span></h2>
  <svg id="gauge" viewBox="0 0 240 150" role="img" aria-label="Warning level gauge">
   <path class="g-track" d="M28 120 A92 92 0 0 1 212 120" pathLength="100"/>
   <path id="gFg" class="g-fg" d="M28 120 A92 92 0 0 1 212 120" pathLength="100" stroke-dasharray="0 100"/>
   <line stroke="#E2E8F0" stroke-width="2.2" stroke-dasharray="4 2.5" x1="120" y1="40" x2="120" y2="14"/>
   <text id="gVal" class="na" x="120" y="112">n/a</text>
   <text class="gscale" x="24" y="138">0</text><text class="gscale" x="204" y="138">100</text>
   <text class="gscale" x="120" y="138" text-anchor="middle">alert line 50</text>
  </svg>
  <div class="gmeta" id="gBadge"></div>
  <div class="kn" id="gSay"></div>
 </section>
 <section class="card c8" aria-labelledby="h-t"><h2 id="h-t">Live signals · <span id="tName" class="mono">no machine</span></h2><div class="tiles" id="tiles"></div></section>
 <section class="card c12" aria-labelledby="h-m"><h2 id="h-m">Your machines</h2><div id="machines" class="mgrid"></div></section>
 <section class="card c12" aria-labelledby="h-c">
  <h2 id="h-c">Warning level history · <span id="cName" class="mono">no machine</span></h2>
  <div class="cwrap"><canvas id="chRisk" aria-label="Warning level over recent readings"></canvas><div class="tip" id="tip"></div></div>
  <div class="legend"><span><i style="background:#06B6D4"></i>Warning level</span><span><i style="background:#94A3B8"></i>Alert line (50)</span><span><i style="background:#F97316;height:10px;opacity:.5"></i>Above the alert line</span></div>
 </section>
 <section class="card c6" aria-labelledby="h-s"><h2 id="h-s">Service health · prediction API</h2><div class="tiles" id="service"></div></section>
 <section class="card c6" aria-labelledby="h-b"><h2 id="h-b">Business impact</h2><div class="tiles" id="business"></div></section>
 <section class="card c7 ml" aria-labelledby="h-r"><h2 id="h-r">Is the early-warning model still reliable?</h2><div id="monitor"></div></section>
 <section class="card c5" aria-labelledby="h-e"><h2 id="h-e">Model updates</h2><div id="events"></div></section>
</main>
<details class="help"><summary>How to read this page</summary><dl>
<dt>Calm, Watch, Warning</dt><dd>Calm: normal. Watch: slightly elevated, nothing to do yet. Warning: the model sees patterns that usually appear shortly before an incident.</dd>
<dt>Warning level (0 to 100)</dt><dd>How close a machine is to the alert line. 50 is exactly the alert line, higher is a stronger warning. It is a display scale, not a probability.</dd>
<dt>Live signals</dt><dd>The latest raw readings of the selected machine. Click a machine card to select it. A red tile means that signal alone already breaks the service level.</dd>
<dt>Does today's data look like the training data?</dt><dd>The model learned from past recordings. If live data looks very different (called drift, measured with PSI), its predictions may become less reliable.</dd>
<dt>Accuracy score (PR-AUC)</dt><dd>How well past warnings matched real incidents, from 0 to 1. Higher is better, and 1 is perfect.</dd>
<dt>Service health</dt><dd>How the prediction service itself is doing: how fast it answers (p95 = 95% of answers are faster), how many requests it handles, how many fail, and what it costs to run. Tokens only apply to systems that use a large language model; this one does not.</dd>
<dt>Business impact</dt><dd>What the warnings are worth: how many real incidents were warned before users were affected, how early, and how many false alarms that cost.</dd>
<dt>Retrain</dt><dd>Teach the model again with newer data. A new model only replaces the old one if it proves better on a fair test.</dd>
</dl></details>
<footer>Group Chaudhry Pipeline Walay. Production AI and MLOps, Fall 2026. Live data from the prediction API; this page only reads.</footer>
<script>
(() => {
'use strict';
const NAMES={req_rate:'Request rate',err_rate:'Error rate',lat_mean:'Average response time',inflight:'Requests in progress',
 db_pool_in_use:'Database connections in use',db_pool_waiting:'Requests waiting for the database',loop_lag:'Server delay',
 cpu_pct:'CPU use',rss_mb:'Memory use',threads:'Threads',open_fds:'Open files'};
const nice=k=>NAMES[k]||(k.replace(/_/g,' ').replace(/^./,c=>c.toUpperCase()));
const $=s=>document.querySelector(s);
const NS='http://www.w3.org/2000/svg';
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e}
function icon(n){const s=document.createElementNS(NS,'svg');s.setAttribute('class','i');s.setAttribute('aria-hidden','true');const u=document.createElementNS(NS,'use');u.setAttribute('href','#i-'+n);s.appendChild(u);return s}
const f=(x,d=2)=>x===null||x===undefined||!Number.isFinite(Number(x))?'n/a':Number(x).toFixed(d);
const CSS=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const LOOK={alert:{cls:'warning',ic:'warn',label:'Warning',say:'Warning signs detected. An incident may be starting, so check this machine.',col:'--state-warning'},
 watch:{cls:'elevated',ic:'elev',label:'Watch',say:'Slightly elevated. Nothing to do yet, but keep an eye on it.',col:'--state-elevated'},
 calm:{cls:'normal',ic:'ok',label:'Calm',say:'Looks normal.',col:'--state-normal'},
 warming:{cls:'',ic:'wait',label:'Getting ready',say:'',col:'--text-muted'}};
function badge(status){const L=LOOK[status]||LOOK.warming,b=el('span','badge '+L.cls);b.appendChild(icon(L.ic));b.appendChild(el('span','',L.label));return b}
const TILES=[
 {k:'lat_mean',label:'Average response time',unit:'ms',mul:1000,d:0,col:'#06B6D4',slo:'SLO: p95 under 500 ms',over:m=>m.lat_mean>0.5},
 {k:'err_rate',label:'Errors',unit:'/s',d:2,col:'#F59E0B',slo:'SLO: under 5% of requests',over:m=>m.req_rate>0&&m.err_rate/m.req_rate>0.05},
 {k:'req_rate',label:'Requests',unit:'/s',d:0,col:'#06B6D4',slo:'traffic, no limit'},
 {k:'cpu_pct',label:'CPU use',unit:'%',d:0,col:'#94A3B8',slo:'no limit set'},
 {k:'rss_mb',label:'Memory use',unit:'MB',d:0,col:'#818CF8',slo:'no limit set'},
 {k:'db_pool_waiting',label:'Waiting for the database',unit:'req',d:0,col:'#F97316',slo:'no limit set'}];
let sel=null,last=null,hover=null;const hist={};

function setupCanvas(c){const d=window.devicePixelRatio||1,r=c.getBoundingClientRect();c.width=Math.max(1,Math.round(r.width*d));c.height=Math.max(1,Math.round(r.height*d));const x=c.getContext('2d');x.setTransform(d,0,0,d,0,0);x.clearRect(0,0,r.width,r.height);return{x,w:r.width,h:r.height}}
function spark(c,vals,col,lo,hi){const{x,w,h}=setupCanvas(c);vals=vals.filter(v=>Number.isFinite(v));if(vals.length<2)return;
 if(lo===undefined){lo=Math.min(...vals);hi=Math.max(...vals)}const sp=hi-lo||1;x.strokeStyle=col;x.lineWidth=1.6;x.beginPath();
 vals.forEach((v,i)=>{const px=i/(vals.length-1)*w,py=h-3-(v-lo)/sp*(h-6);i?x.lineTo(px,py):x.moveTo(px,py)});x.stroke()}

function hero(d){
 const b=$('#hero');b.replaceChildren();const ms=d.machines,n=ms.length,al=ms.filter(m=>m.status==='alert'),wa=ms.filter(m=>m.status==='watch');
 let cls,ic,title,text;
 if(!n){cls='';ic='wait';title='Waiting for data';text='No machines have reported yet. Readings appear here as soon as they arrive.'}
 else if(al.length){cls='warning pulse';ic='warn';title=al.length===1?al[0].machine+' needs attention':al.length+' of '+n+' machines need attention';text='Warning signs: '+al.map(m=>m.machine).join(', ')+'. An incident may be starting soon.'}
 else if(!ms.some(m=>m.status!=='warming')){cls='';ic='wait';title=n===1?'Getting ready':'Getting ready: '+n+' machines connected';text="Learning each machine's normal behaviour before the first prediction."}
 else if(wa.length){cls='elevated';ic='elev';title='All machines are running, '+wa.length+' worth watching';text='Slightly elevated: '+wa.map(m=>m.machine).join(', ')+'. No action needed yet.'}
 else{const ok=ms.filter(m=>m.status==='calm').length;cls='normal';ic='ok';title=ok===n?(n===1?'The machine looks healthy':'All '+n+' machines look healthy'):ok+' of '+n+' machines look healthy';
  text=ok===n?'No warning signs right now.':'No warning signs right now. Still getting ready: '+ms.filter(m=>m.status==='warming').map(m=>m.machine).join(', ')+'.'}
 b.className='banner '+cls;b.appendChild(icon(ic));const t=el('div');t.appendChild(el('b','',title));t.appendChild(el('span','',text));b.appendChild(t)}

function gauge(m,d){
 $('#gName').textContent=m?m.machine:'no machine';const has=m&&m.level!==null,L=LOOK[m?m.status:'warming'];
 const fg=$('#gFg');fg.setAttribute('stroke-dasharray',(has?m.level:0).toFixed(1)+' 100');fg.style.stroke=CSS(L.col);
 const v=$('#gVal');v.textContent=has?Math.round(m.level):'n/a';v.setAttribute('class',has?'':'na');
 $('#gBadge').replaceChildren(badge(m?m.status:'warming'));
 const s=$('#gSay');s.replaceChildren();
 if(!m)s.appendChild(el('div','','No machine selected.'));
 else if(!has)s.appendChild(el('div','',"Learning this machine's normal behaviour ("+m.buffered+' of '+m.needed+' readings).'));
 else{s.appendChild(el('div','',L.say));s.appendChild(el('div','mono','raw score '+f(m.score)+' · threshold '+f(d.model.threshold)))}}

function tiles(m){
 $('#tName').textContent=m?m.machine:'no machine';const box=$('#tiles');box.replaceChildren();
 const cur=m&&m.metrics&&Object.keys(m.metrics).length?m.metrics:null,h=m?(hist[m.machine]||[]):[];
 const draws=[];
 TILES.forEach(t=>{const tile=el('div','tile'),l=el('div','l');l.appendChild(el('span','',t.label));
  const v=cur?cur[t.k]:null,mul=t.mul||1,back=h.length>5?h[h.length-6][t.k]:null;
  l.appendChild(el('span','mono',v!==null&&v!==undefined&&back!==null&&back!==undefined?((v-back)*mul>=0?'+':'')+((v-back)*mul).toFixed(t.d)+' /10s':''));tile.appendChild(l);
  const val=el('div','v');if(v===null||v===undefined)val.appendChild(el('span','na','n/a'));else{val.appendChild(document.createTextNode((v*mul).toFixed(t.d)));val.appendChild(el('small','',t.unit))}
  tile.appendChild(val);tile.appendChild(el('div','n',t.slo));if(cur&&t.over&&t.over(cur))tile.classList.add('breach');
  const c=el('canvas');tile.appendChild(c);box.appendChild(tile);draws.push(()=>spark(c,h.map(p=>p[t.k]*mul),t.col))});
 draws.forEach(fn=>fn())}

function machines(d){
 const box=$('#machines');box.replaceChildren();
 if(!d.machines.length){box.appendChild(el('div','empty','Nothing to show yet. Start sending readings to see each machine here.'));return}
 const draws=[];
 d.machines.forEach(m=>{
  const c=el('button','m'+(m.status==='alert'?' alert':''));c.type='button';c.setAttribute('aria-pressed',String(m.machine===sel));
  c.addEventListener('click',()=>{sel=m.machine;render(last)});
  const head=el('div','mhead');head.appendChild(el('span','mname',m.machine));head.appendChild(badge(m.status));c.appendChild(head);
  if(m.status==='warming'){c.appendChild(el('div','say',"Learning this machine's normal behaviour ("+m.buffered+' of '+m.needed+' readings).'));
   const zw=el('div','pbar'),fill=el('span');fill.style.width=Math.round(100*m.buffered/m.needed)+'%';fill.style.background=CSS('--accent-telemetry');zw.appendChild(fill);c.appendChild(zw);box.appendChild(c);return}
  c.appendChild(el('div','say',LOOK[m.status].say));
  const zw=el('div','zwrap'),zb=el('div','zbar');['z1','z2','z3'].forEach(z=>zb.appendChild(el('span',z)));zw.appendChild(zb);
  const pin=el('div','pin');pin.style.left=Math.max(1,Math.min(99,m.level))+'%';zw.appendChild(pin);c.appendChild(zw);
  const cv=el('canvas');c.appendChild(cv);box.appendChild(c);draws.push(()=>spark(cv,m.levels,'#06B6D4',0,100))});
 draws.forEach(fn=>fn())}

function chart(m){
 $('#cName').textContent=m?m.machine:'no machine';const c=$('#chRisk'),{x,w,h}=setupCanvas(c),LP=34,RP=10,T=8,B=20,ph=h-T-B;
 const lv=m?m.levels:[],n=lv.length,X=i=>LP+(n<2?0:i/(n-1))*(w-LP-RP),Y=v=>T+(1-v/100)*ph;
 x.font='11px '+CSS('--mono');x.lineWidth=1;
 [0,25,50,75,100].forEach(v=>{x.strokeStyle='#1E293B';x.beginPath();x.moveTo(LP,Y(v));x.lineTo(w-RP,Y(v));x.stroke();x.fillStyle='#94A3B8';x.fillText(String(v),4,Y(v)+4)});
 lv.forEach((v,i)=>{if(v>=50){x.fillStyle='rgba(249,115,22,.16)';const a=X(Math.max(0,i-.5)),b=X(Math.min(n-1,i+.5));x.fillRect(a,T,Math.max(2,b-a),ph)}});
 x.setLineDash([6,4]);x.strokeStyle='#94A3B8';x.beginPath();x.moveTo(LP,Y(50));x.lineTo(w-RP,Y(50));x.stroke();x.setLineDash([]);
 if(n>1){x.beginPath();lv.forEach((v,i)=>i?x.lineTo(X(i),Y(v)):x.moveTo(X(i),Y(v)));x.strokeStyle='#06B6D4';x.lineWidth=2;x.stroke()}
 else{x.fillStyle='#64748B';x.fillText(m?'Waiting for scored readings…':'No machine selected.',LP+8,T+ph/2)}
 x.fillStyle='#94A3B8';x.textAlign='left';x.fillText(n?'-'+(n-1)+' readings':'',LP,h-5);x.textAlign='right';x.fillText('now',w-RP,h-5);x.textAlign='left';
 if(hover!==null&&n>1){const i=Math.round(hover*(n-1));x.strokeStyle='rgba(226,232,240,.45)';x.beginPath();x.moveTo(X(i),T);x.lineTo(X(i),T+ph);x.stroke()}}
$('#chRisk').addEventListener('mousemove',e=>{const m=pick(last);if(!m||m.levels.length<2)return;const r=e.currentTarget.getBoundingClientRect(),n=m.levels.length;
 hover=Math.min(1,Math.max(0,(e.clientX-r.left-34)/(r.width-44)));const i=Math.round(hover*(n-1)),tip=$('#tip');
 tip.textContent=(i===n-1?'now':'-'+(n-1-i)+' readings')+'  level '+Math.round(m.levels[i])+'  score '+f(m.history[i]);tip.style.display='block';
 tip.style.left=Math.min(r.width-220,e.clientX-r.left+12)+'px';tip.style.top=(e.clientY-r.top+10)+'px';chart(m)});
$('#chRisk').addEventListener('mouseleave',()=>{hover=null;$('#tip').style.display='none';chart(pick(last))});

function kv(k,v,cls){const b=el('div','kv');b.appendChild(el('div','k',k));b.appendChild(el('div','v'+(cls?' '+cls:''),v));return b}
function health(d){
 const mon=$('#monitor');mon.replaceChildren();const s=d.monitor;
 const head=el('div','mlhead');head.appendChild(kv('Champion model',d.model.name));head.appendChild(kv('Trained on',d.model.dataset_id));
 if(!s.available){mon.appendChild(head);const e=el('div','empty','The model health check has not run yet. It runs automatically every few minutes when you start the app with start.bat. To run it by hand: ');
  e.appendChild(el('code','','python -m iew.mlops.monitor --dataset data/processed/'+d.model.dataset_id+' --out logs/monitor.json'));mon.appendChild(e);return}
 const bad=s.retrain_recommended,todo=el('div','todo '+(bad?'bad':'good'));todo.appendChild(icon(bad?'warn':'ok'));
 todo.appendChild(el('span','',bad?'Recommended action: retrain the model with newer data.':'No action needed: the model is healthy.'));mon.appendChild(todo);
 head.appendChild(kv('Live PR-AUC',s.pr_auc===null?'n/a':f(s.pr_auc,3)));head.appendChild(kv('PR-AUC at training',f(s.reference_pr_auc,3)));
 if(s.accuracy){head.appendChild(kv('Alert precision',pct(s.accuracy.alert_precision)+'%'));head.appendChild(kv('Alert recall',pct(s.accuracy.alert_recall)+'%'))}
 head.appendChild(kv('Signals drifted',f(s.drift_share*100,0)+'%',s.drift_detected?'bad':'good'));mon.appendChild(head);
 mon.appendChild(el('div','q',"Does today's data look like the data the model learned from? "+(s.drift_detected?'No, it has changed.':'Yes, it matches.')+' A retrain is suggested when more than 30% of signals change.'));
 const sc=el('div','pscale');[['< 0.10','stable','--state-normal'],['0.10 to 0.25','drift warning','--state-elevated'],['> 0.25','critical drift','--state-breach']].forEach(([a,b,c])=>{const sp=el('span');const bb=el('b','',a+' ');bb.style.color=CSS(c);sp.appendChild(bb);sp.appendChild(document.createTextNode(b));sc.appendChild(sp)});mon.appendChild(sc);
 const rows=el('div','psi');
 if(!s.drifted_metrics.length)rows.appendChild(el('span','na','No signal has drifted.'));
 s.drifted_metrics.forEach(x=>{const p=x.psi,col=p>=.25?'--state-breach':p>=.1?'--state-elevated':'--state-normal',ic=p>=.25?'breach':p>=.1?'elev':'ok';
  const nm=el('span','name',nice(x.metric));nm.title=x.metric;rows.appendChild(nm);
  const bar=el('div','pbar'),fill=el('span');fill.style.width=Math.min(100,p/.5*100).toFixed(0)+'%';fill.style.background=CSS(col);bar.appendChild(fill);bar.appendChild(el('i','m1'));bar.appendChild(el('i','m2'));rows.appendChild(bar);
  rows.appendChild(el('span','mono',f(p)));const ics=el('span');ics.style.color=CSS(col);ics.appendChild(icon(ic));rows.appendChild(ics)});
 mon.appendChild(rows);
 mon.appendChild(el('div','note','Checked '+s.n_predictions+' predictions. Last check: '+(s.created_utc||'unknown').replace('T',' ').slice(0,16)+' UTC.'+(s.pr_auc===null?' Accuracy needs more labelled outcomes.':'')))}

function events(d){
 const ev=$('#events');ev.replaceChildren();const ap=d.autopilot||{available:false};
 const box=el('div','todo '+(ap.action==='rolled_back'?'bad':'good'));box.style.fontWeight='500';
 box.appendChild(icon(!ap.available?'none':ap.action==='rolled_back'?'breach':ap.action==='deployed'?'ok':'wait'));
 const at=el('div');at.appendChild(el('b','',ap.available?'Automatic retraining is on':'Automatic retraining is off'));
 at.appendChild(el('div','q',ap.available?'Last check '+(ap.time_utc||'').replace('T',' ').slice(0,19)+' UTC: '+ap.summary+'. '+ap.cycles+(ap.cycles===1?' check, ':' checks, ')+ap.deployments+(ap.deployments===1?' automatic deployment':' automatic deployments')+' so far.'
  :'Start the app with start.bat (or the autopilot command) to retrain and redeploy the model automatically.'));
 box.appendChild(at);ev.appendChild(box);
 if(!d.events.length){ev.appendChild(el('div','empty','The model has not been replaced since the app started.'));return}
 const wrap=el('div','logwrap'),t=el('table'),th=el('thead'),hr=el('tr');['Time','What happened'].forEach(x=>hr.appendChild(el('th','',x)));th.appendChild(hr);t.appendChild(th);
 const tb=el('tbody');d.events.slice().reverse().forEach(e=>{const r=el('tr');r.appendChild(el('td','mono',e.time));r.appendChild(el('td','',e.text));tb.appendChild(r)});t.appendChild(tb);wrap.appendChild(t);ev.appendChild(wrap)}

function stat(label,value,unit,note,cls){const t=el('div','tile'+(cls?' '+cls:'')),l=el('div','l');l.appendChild(el('span','',label));t.appendChild(l);
 const v=el('div','v');if(value===null||value===undefined)v.appendChild(el('span','na','n/a'));else{v.appendChild(document.createTextNode(value));if(unit)v.appendChild(el('small','',unit))}
 t.appendChild(v);if(note)t.appendChild(el('div','n',note));return t}
const pct=x=>x===null||x===undefined?null:(x*100).toFixed(x<0.01&&x>0?2:1);
function dur(s){if(s<60)return s+' s';if(s<3600)return Math.floor(s/60)+' min';return (s/3600).toFixed(1)+' h'}
function service(d){
 const box=$('#service');box.replaceChildren();const v=d.service||{},lat=v.latency_ms,pr=v.process,c=v.cost||{};
 box.appendChild(stat('Prediction latency (p95)',lat?lat.p95.toFixed(1):null,'ms',lat?'median '+lat.p50.toFixed(1)+' ms over the last '+lat.n+' predictions':'no predictions yet',lat&&lat.p95>250?'warn':''));
 box.appendChild(stat('Throughput',v.predictions_per_min,'pred/min',(v.requests_per_min||0)+' requests/min in total, '+(v.predictions_total||0)+' predictions since start'));
 const e5=v.error_rate_5xx;box.appendChild(stat('Server errors (5xx)',pct(e5),'%','rejected inputs (4xx): '+(pct(v.error_rate_4xx)||'0')+'% of the last '+(v.window_requests||0)+' requests',e5>0.01?'warn':e5===0?'good':''));
 box.appendChild(stat('API resources',pr?pr.cpu_pct.toFixed(0):null,'% CPU',pr?Math.round(pr.rss_mb)+' MB memory, '+pr.threads+' threads, up '+dur(v.uptime_s):'process metrics unavailable'));
 box.appendChild(stat('Inference cost (est.)',c.usd_per_million_predictions===null||c.usd_per_million_predictions===undefined?null:'$'+c.usd_per_million_predictions.toFixed(3),'per 1M pred.','CPU time at $'+(c.usd_per_vcpu_hour||0)+'/vCPU-hour; this session $'+(c.usd_so_far||0).toFixed(5)));
 box.appendChild(stat('Tokens','Not applicable','','no large language model in this system, so no token usage or token cost','muted'))}
function business(d){
 const box=$('#business');box.replaceChildren();const s=d.monitor||{},b=s.business,a=s.accuracy,cf=d.confidence||{};
 if(!s.available||!b){box.appendChild(stat('Incidents warned in time',null,'','appears after the first health check with known outcomes'));}
 else{const r=b.incident_recall;
  box.appendChild(stat('Incidents warned in time',b.n_warned+' of '+b.n_incidents,'',pct(r)+'% warned before users were affected',r>=0.8?'good':r<0.5?'warn':''));
  box.appendChild(stat('Median warning time',b.median_lead_s===null?null:b.median_lead_s.toFixed(0),'s','how long before the incident the first warning came'));
  box.appendChild(stat('False alarms',b.false_alarms_per_machine_hour===null?null:b.false_alarms_per_machine_hour.toFixed(1),'per machine-hour','the cost side: alerts with no incident following',b.false_alarms_per_machine_hour>60?'warn':''));
  box.appendChild(stat('Alert precision',a?pct(a.alert_precision):null,'%','of alerts were followed by a real incident'))}
 box.appendChild(stat('Confident predictions',cf.clear_share===null||cf.clear_share===undefined?null:pct(cf.clear_share),'%','clearly calm or clearly warning (not near the alert line), last '+(cf.n||0)+' predictions'))}

function pick(d){if(!d||!d.machines.length)return null;const m=d.machines.find(x=>x.machine===sel);if(m)return m;
 const scored=d.machines.filter(x=>x.status!=='warming');const best=(scored.length?scored:d.machines).slice().sort((a,b)=>(b.level||0)-(a.level||0))[0];sel=best.machine;return best}
function render(d){
 if(!d)return;const m=pick(d);
 const pm=$('#pModel');pm.textContent=d.model.name+' · '+d.model.dataset_id;pm.className='mono';
 const sm=d.model.smoothing||{};$('#knNote').textContent='Alert rule: '+sm.k+' of the last '+sm.n+' readings above the line'+(sm.cooldown?', hold '+sm.cooldown:'')+'. Horizon: '+d.model.horizon_ticks+' ticks.';
 hero(d);gauge(m,d);tiles(m);machines(d);chart(m);service(d);business(d);health(d);events(d)}
async function poll(){
 try{const r=await fetch('dashboard/data',{cache:'no-store'});if(!r.ok)throw new Error('HTTP '+r.status);const d=await r.json();
  d.machines.forEach(m=>{if(m.metrics&&Object.keys(m.metrics).length){const h=hist[m.machine]=hist[m.machine]||[];h.push(m.metrics);if(h.length>90)h.shift()}});
  last=d;render(d);$('#dot').className='dot live';$('#conn').textContent='Live';$('#pClock').textContent=new Date().toTimeString().slice(0,8)}
 catch(e){$('#dot').className='dot bad';$('#conn').textContent='Connection lost. Retrying…'}}
window.addEventListener('resize',()=>render(last));
poll();setInterval(poll,2000);
})();
</script></body></html>
"""
