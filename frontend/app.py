"""
Interactive Web Frontend for Operation DEAD DROP (`frontend/app.py`).

Allows users to:
  - Run & step-replay Map A and Map B
  - Upload custom map JSON + intel_live.csv + sigint_pings.csv + listening_posts.csv
    (or generate randomized test maps) and verify AI/ML execution end-to-end
  - Inspect live 8x8 mine_belief / file_belief heatmaps, Rule 1 intel contradictions,
    propositional resolution / FOL proof traces, and ML CV benchmarks

Run: .venv\\Scripts\\python.exe -m frontend.app
URL: http://127.0.0.1:8765
"""

from __future__ import annotations

import json
import os
import random
import sys
from flask import Flask, jsonify, request, send_from_directory

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from frontend.components import (
    get_ml_summary,
    run_practice_map,
    run_uploaded_mission,
)

app = Flask(__name__)


HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Operation DEAD DROP — AI & ML Verification Studio</title>
  <style>
    :root {
      --bg:#0b1120; --panel:#111827; --card:#1e293b; --border:#334155;
      --text:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444;
    }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 18px 22px; }
    h1 { margin: 0 0 4px; font-size: 22px; }
    .sub { color: var(--muted); font-size: 13px; margin-bottom: 14px; }
    .tabs { display: flex; gap: 8px; margin-bottom: 14px; }
    .tab-btn, button, select {
      background: var(--card); color: var(--text); border: 1px solid var(--border);
      padding: 7px 14px; border-radius: 8px; cursor: pointer; font-size: 13px;
    }
    button:hover { border-color: var(--accent); }
    button.active { background: #0284c7; border-color: #38bdf8; font-weight: 600; }
    button.primary { background: #059669; border-color: #10b981; font-weight: 600; }
    .layout { display: grid; grid-template-columns: 440px 1fr; gap: 16px; align-items: start; }
    @media (max-width: 1020px) { .layout { grid-template-columns: 1fr; } }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 15px; margin-bottom: 14px; }
    .bar { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 12px; }
    .grid { display: grid; grid-template-columns: repeat(8, 49px); gap: 4px; margin-top: 10px; }
    .cell {
      width: 49px; height: 49px; border-radius: 6px; border: 1px solid var(--border);
      display: flex; flex-direction: column; align-items: center; justify-content: center;
      position: relative; background: #0b1220; transition: background 0.15s;
    }
    .cell .coord { font-size: 9px; color: #64748b; position: absolute; top: 2px; left: 3px; }
    .cell .badge { font-weight: 700; font-size: 13px; }
    .cell .prob { font-size: 9px; color: #e2e8f0; }
    .cell.safe { background: rgba(34,197,94,0.16); border-color: rgba(34,197,94,0.45); }
    .cell.visited { background: rgba(56,189,248,0.22); border-color: #38bdf8; }
    .cell.mine { background: rgba(239,68,68,0.34); border-color: #ef4444; }
    .cell.filecell { background: rgba(245,158,11,0.32); border-color: #fbbf24; }
    .cell.agent { outline: 3px solid #f8fafc; z-index: 2; }
    .stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 12px; font-size: 12px; }
    .stat { background: #0f172a; padding: 8px 10px; border-radius: 8px; }
    .stat b { display: block; color: var(--accent); font-size: 13px; margin-top: 2px; }
    pre {
      background: #0b1220; padding: 12px; border-radius: 8px; overflow: auto;
      max-height: 360px; font-size: 11.5px; line-height: 1.45; color: #cbd5e1; margin: 8px 0 0;
    }
    .upload-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; margin: 10px 0; }
    .file-box { background: #0f172a; border: 1px dashed #475569; padding: 10px; border-radius: 8px; font-size: 12px; }
    .file-box label { display: block; font-weight: 600; margin-bottom: 5px; color: var(--accent); }
    .file-box input { width: 100%; font-size: 11px; color: var(--muted); }
    table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }
    th, td { padding: 6px 8px; border-bottom: 1px solid #334155; text-align: left; }
    th { color: var(--muted); font-weight: 600; }
    .pill { display: inline-block; padding: 2px 7px; border-radius: 99px; font-size: 10.5px; font-weight: 600; }
    .pill.CONTRADICTED { background: rgba(239,68,68,0.22); color: #fca5a5; }
    .pill.CONSISTENT { background: rgba(34,197,94,0.22); color: #86efac; }
    .pill.UNVERIFIED { background: rgba(148,163,184,0.22); color: #cbd5e1; }
    .plots { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    @media (max-width: 900px) { .plots { grid-template-columns: 1fr; } }
    .plots img { width: 100%; border-radius: 8px; border: 1px solid var(--border); background: white; }
    .hidden { display: none; }
    .err { color: #fca5a5; font-size: 12.5px; margin-top: 8px; }
  </style>
</head>
<body>
  <h1>Operation DEAD DROP — AI, ML &amp; File Upload Verification Studio</h1>
  <div class="sub">Modular packages: <code>ai/</code> (Prop DPLL + FOL Chaining + Planner) • <code>ml/</code> (Classifier + DBSCAN/GMM + Trilateration) • <code>agent.py</code> + unmodified <code>sim.py</code></div>

  <div class="tabs">
    <button id="tabMissionBtn" class="active" onclick="switchTab('mission')">1. Tactical Simulator &amp; Custom File Upload</button>
    <button id="tabMlBtn" onclick="switchTab('ml')">2. ML Benchmarks, Cost Thresholding &amp; Plots</button>
  </div>

  <div id="tabMission">
    <div class="card">
      <div class="bar" style="margin-bottom:6px;">
        <strong>Quick Scenarios:</strong>
        <button id="btnA" class="active" onclick="loadPractice('map_A')">Run Map A</button>
        <button id="btnB" onclick="loadPractice('map_B')">Run Map B</button>
        <button onclick="runRandomScenario()">Generate &amp; Test Random Map</button>
        <span id="statusBanner" style="margin-left:auto;font-size:12.5px;color:#4ade80;"></span>
      </div>

      <details>
        <summary style="cursor:pointer;font-size:13px;color:#38bdf8;font-weight:600;">Upload Custom Map JSON &amp; Intel / SIGINT / Listening Post CSVs to Test</summary>
        <div class="upload-grid">
          <div class="file-box">
            <label>Map JSON (optional)</label>
            <input type="file" id="upMapJson" accept=".json" />
            <div style="color:#64748b;margin-top:4px;">Keys: mines, file, actions</div>
          </div>
          <div class="file-box">
            <label>intel_live.csv (optional)</label>
            <input type="file" id="upIntelLive" accept=".csv" />
            <div style="color:#64748b;margin-top:4px;">report_id,row,col,claim,source,...</div>
          </div>
          <div class="file-box">
            <label>sigint_pings.csv (optional)</label>
            <input type="file" id="upSigint" accept=".csv" />
            <div style="color:#64748b;margin-top:4px;">ping_id,x,y</div>
          </div>
          <div class="file-box">
            <label>listening_posts.csv (optional)</label>
            <input type="file" id="upPosts" accept=".csv" />
            <div style="color:#64748b;margin-top:4px;">post_id,row,col,foliage,strength_dbm</div>
          </div>
        </div>
        <div class="bar" style="margin-bottom:0;">
          <label style="font-size:12px;">Fallback defaults for omitted files:
            <select id="baseMapSelect"><option value="map_A">map_A</option><option value="map_B">map_B</option></select>
          </label>
          <button class="primary" onclick="submitUpload()">Run Agent on Uploaded Files</button>
        </div>
        <div id="uploadErr" class="err"></div>
      </details>
    </div>

    <div class="bar">
      <button onclick="prevStep()">◀ Prev</button>
      <button id="playBtn" onclick="togglePlay()">▶ Play</button>
      <button onclick="nextStep()">Next ▶</button>
      <input id="slider" type="range" min="0" max="0" value="0" oninput="goStep(+this.value)" style="width:210px" />
      <span id="stepLabel" style="font-size:13px;color:#94a3b8;">Step 0</span>
      <label style="font-size:12px;margin-left:12px;">Heatmap:
        <select id="heatMode" onchange="render()">
          <option value="both">Mine &amp; File Beliefs</option>
          <option value="mine">Mine Posterior P(Mine)</option>
          <option value="file">File Posterior P(File)</option>
        </select>
      </label>
      <label style="font-size:12px;margin-left:auto;"><input type="checkbox" id="revealMines" checked onchange="render()" /> Reveal true mines/file</label>
    </div>

    <div class="layout">
      <div>
        <div class="card">
          <strong>8×8 Tactical Grid (North ↑)</strong>
          <div id="grid" class="grid"></div>
          <div class="stats" id="stats"></div>
        </div>
        <div class="card">
          <strong>Scored Intel Reports (Rule 1: Sensors Beat Intel)</strong>
          <div style="max-height:240px;overflow:auto;">
            <table>
              <thead><tr><th>ID</th><th>Cell</th><th>Claim</th><th>Source</th><th>P(acc)</th><th>Status</th></tr></thead>
              <tbody id="intelTable"></tbody>
            </table>
          </div>
        </div>
      </div>

      <div>
        <div class="card">
          <strong>Spatial ML Summary (DBSCAN + Trilateration)</strong>
          <div id="spatialInfo" style="font-size:12.5px;color:#cbd5e1;margin-top:6px;"></div>
        </div>
        <div class="card">
          <strong>Logic KB Trace, Resolution Refutations &amp; FOL Proofs</strong>
          <pre id="traceBox">Loading...</pre>
        </div>
      </div>
    </div>
  </div>

  <div id="tabMl" class="hidden">
    <div class="card">
      <strong>5-Fold Stratified Cross-Validation Results (intel_history.csv, N=600)</strong>
      <div id="mlTables" style="margin-top:8px;">Loading...</div>
    </div>
    <div class="plots">
      <div class="card">
        <strong>Classifier ROC Curves, Confusion Matrix &amp; Cost Thresholding</strong>
        <img src="/plots/ml_classifier_evaluation.png" alt="Classifier Evaluation" />
      </div>
      <div class="card">
        <strong>Calibration Regression &amp; Spatial Fusion</strong>
        <img src="/plots/ml_spatial_fusion.png" alt="Spatial Fusion" />
      </div>
    </div>
  </div>

<script>
let DATA = null;
let CUR = 0;
let TIMER = null;

function switchTab(tab) {
  document.getElementById('tabMission').classList.toggle('hidden', tab !== 'mission');
  document.getElementById('tabMl').classList.toggle('hidden', tab !== 'ml');
  document.getElementById('tabMissionBtn').classList.toggle('active', tab === 'mission');
  document.getElementById('tabMlBtn').classList.toggle('active', tab === 'ml');
  if (tab === 'ml') loadMlMetrics();
}

async function loadPractice(name) {
  document.getElementById('uploadErr').textContent = '';
  document.getElementById('btnA').classList.toggle('active', name === 'map_A');
  document.getElementById('btnB').classList.toggle('active', name === 'map_B');
  const res = await fetch('/api/run/' + name);
  applyRunData(await res.json());
}

async function runRandomScenario() {
  document.getElementById('uploadErr').textContent = '';
  document.getElementById('btnA').classList.remove('active');
  document.getElementById('btnB').classList.remove('active');
  const res = await fetch('/api/random');
  applyRunData(await res.json());
}

async function submitUpload() {
  const errEl = document.getElementById('uploadErr');
  errEl.textContent = '';
  const fd = new FormData();
  fd.append('base_map', document.getElementById('baseMapSelect').value);
  const fMap = document.getElementById('upMapJson').files[0];
  const fIntel = document.getElementById('upIntelLive').files[0];
  const fSig = document.getElementById('upSigint').files[0];
  const fPost = document.getElementById('upPosts').files[0];
  if (fMap) fd.append('map_json', fMap);
  if (fIntel) fd.append('intel_live', fIntel);
  if (fSig) fd.append('sigint_pings', fSig);
  if (fPost) fd.append('listening_posts', fPost);

  const res = await fetch('/api/upload_run', { method: 'POST', body: fd });
  const json = await res.json();
  if (!res.ok || json.error) {
    errEl.textContent = 'Upload Error: ' + (json.error || res.statusText);
    return;
  }
  document.getElementById('btnA').classList.remove('active');
  document.getElementById('btnB').classList.remove('active');
  applyRunData(json);
}

function applyRunData(data) {
  if (TIMER) { clearInterval(TIMER); TIMER = null; document.getElementById('playBtn').textContent = '▶ Play'; }
  DATA = data;
  CUR = 0;
  const sl = document.getElementById('slider');
  sl.max = DATA.steps.length - 1;
  sl.value = 0;
  document.getElementById('traceBox').textContent = DATA.trace;
  const s = DATA.summary;
  const ok = s.file_extracted && s.agent_alive;
  const banner = document.getElementById('statusBanner');
  banner.style.color = ok ? '#4ade80' : '#f87171';
  banner.textContent = `${s.map}: extracted=${s.file_extracted} | alive=${s.agent_alive} | actions=${s.actions_used} (${DATA.elapsed_s}s)`;

  const tb = document.getElementById('intelTable');
  tb.innerHTML = DATA.reports.map(r => `
    <tr>
      <td>${r.report_id}</td>
      <td>(${r.cell[0]},${r.cell[1]})</td>
      <td>${r.claim}</td>
      <td>${r.source}</td>
      <td>${r.p_accurate.toFixed(3)}</td>
      <td><span class="pill ${r.status}">${r.status}</span></td>
    </tr>
  `).join('');

  const topT = DATA.top_trilat.map(t => `(${t.cell[0]},${t.cell[1]}): ${(t.prob*100).toFixed(1)}%`).join(' | ');
  document.getElementById('spatialInfo').innerHTML =
    `DBSCAN eps=${DATA.sigint.best_eps}, clusters=${DATA.sigint.n_clusters}, noise=${DATA.sigint.n_noise}<br/>Trilateration Top Cells: ${topT}`;

  render();
}

function goStep(i) {
  if (!DATA) return;
  CUR = Math.max(0, Math.min(DATA.steps.length - 1, i));
  document.getElementById('slider').value = CUR;
  render();
}
function prevStep() { goStep(CUR - 1); }
function nextStep() { goStep(CUR + 1); }
function togglePlay() {
  if (TIMER) {
    clearInterval(TIMER); TIMER = null;
    document.getElementById('playBtn').textContent = '▶ Play';
  } else {
    document.getElementById('playBtn').textContent = '⏸ Pause';
    TIMER = setInterval(() => {
      if (CUR >= DATA.steps.length - 1) { togglePlay(); return; }
      goStep(CUR + 1);
    }, 320);
  }
}

function render() {
  if (!DATA) return;
  const st = DATA.steps[CUR];
  document.getElementById('stepLabel').textContent = `Step ${CUR} / ${DATA.steps.length - 1}`;
  const reveal = document.getElementById('revealMines').checked;
  const heatMode = document.getElementById('heatMode').value;
  const visitedSet = new Set(st.visited.map(p => p[0]+','+p[1]));
  const safeSet = new Set(st.proven_safe.map(p => p[0]+','+p[1]));
  const mineSet = new Set(st.proven_mines.map(p => p[0]+','+p[1]));
  const trueMines = new Set(DATA.mines.map(p => p[0]+','+p[1]));
  const fileKey = DATA.file[0]+','+DATA.file[1];
  const agKey = st.pos[0]+','+st.pos[1];

  const gridEl = document.getElementById('grid');
  gridEl.innerHTML = '';
  for (let r = 8; r >= 1; r--) {
    for (let c = 1; c <= 8; c++) {
      const k = r+','+c;
      const div = document.createElement('div');
      div.className = 'cell';
      if (safeSet.has(k)) div.classList.add('safe');
      if (visitedSet.has(k)) div.classList.add('visited');
      if (mineSet.has(k) || (reveal && trueMines.has(k))) div.classList.add('mine');
      if (reveal && k === fileKey) div.classList.add('filecell');
      if (k === agKey) div.classList.add('agent');

      let badge = '';
      if (k === agKey) badge = '🤖';
      else if (reveal && k === fileKey) badge = '📄';
      else if (mineSet.has(k) || (reveal && trueMines.has(k))) badge = '💣';
      else if (r === 1 && c === 1) badge = 'MP';

      const pf = st.file_belief[k] || 0;
      const pm = st.mine_belief[k] || 0;
      let probTxt = '';
      if (heatMode === 'file') {
        probTxt = pf >= 0.01 ? `F:${(pf*100).toFixed(0)}%` : '';
      } else if (heatMode === 'mine') {
        probTxt = !safeSet.has(k) ? `M:${(pm*100).toFixed(0)}%` : '0%';
      } else {
        probTxt = pf >= 0.05 ? `F:${(pf*100).toFixed(0)}%` : (pm >= 0.05 && !safeSet.has(k) ? `M:${(pm*100).toFixed(0)}%` : '');
      }

      div.innerHTML = `<span class="coord">${r},${c}</span><span class="badge">${badge}</span><span class="prob">${probTxt}</span>`;
      gridEl.appendChild(div);
    }
  }

  document.getElementById('stats').innerHTML = `
    <div class="stat">Position<b>(${st.pos[0]}, ${st.pos[1]})</b></div>
    <div class="stat">Action<b>${st.action}</b></div>
    <div class="stat">Result<b>${st.last_result}</b></div>
    <div class="stat">Tremor / Signal<b>${st.tremor} / ${st.signal}</b></div>
    <div class="stat">Has File / Left<b>${st.has_file} / ${st.actions_left}</b></div>
    <div class="stat">File Candidates<b>${st.file_candidates.length}</b></div>
  `;
}

async function loadMlMetrics() {
  const res = await fetch('/api/ml_summary');
  const m = await res.json();
  let rows = '';
  for (const [name, v] of Object.entries(m.clf_results)) {
    const star = name === m.best_clf_name ? ' ⭐' : '';
    rows += `<tr>
      <td><b>${name}${star}</b></td>
      <td>${v.roc_auc.toFixed(4)} [${v.roc_auc_ci95[0].toFixed(3)}, ${v.roc_auc_ci95[1].toFixed(3)}]</td>
      <td>${v.pr_auc.toFixed(4)}</td>
      <td>${v.brier.toFixed(4)}</td>
      <td>${v.f1_at_05.toFixed(4)}</td>
      <td>${v.acc_at_05.toFixed(4)}</td>
    </tr>`;
  }
  const t = m.thresh_info;
  let regRows = '';
  for (const [name, v] of Object.entries(m.reg_results)) {
    regRows += `<tr><td>${name}</td><td>${v.rmse.toFixed(4)}</td><td>${v.mae.toFixed(4)}</td><td>${v.r2.toFixed(4)}</td></tr>`;
  }
  document.getElementById('mlTables').innerHTML = `
    <table>
      <thead><tr><th>Classifier</th><th>ROC-AUC (95% CI)</th><th>PR-AUC</th><th>Brier</th><th>F1 (@0.5)</th><th>Acc (@0.5)</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
    <p style="font-size:12.5px;color:#cbd5e1;margin:10px 0;">
      <b>Cost-Optimal Thresholds:</b> Empirical tau*=${t.empirical_tau.toFixed(2)} (min cost ${t.min_expected_cost.toFixed(3)} vs ${t.cost_at_05.toFixed(3)} at 0.50) |
      Analytical tau*=${t.analytical_tau.toFixed(3)} | CLEAR=${t.tau_clear.toFixed(3)}, MINE=${t.tau_mine.toFixed(3)}, FILE=${t.tau_file.toFixed(3)}
    </p>
    <table>
      <thead><tr><th>Calibration Regressor (${m.best_reg_name} selected)</th><th>CV RMSE (cells)</th><th>CV MAE</th><th>CV R²</th></tr></thead>
      <tbody>${regRows}</tbody>
    </table>
  `;
}

loadPractice('map_A');
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return HTML_UI


@app.route("/api/run/<map_name>")
def api_run_practice(map_name: str):
    if map_name not in ("map_A", "map_B"):
        return jsonify({"error": "Invalid map name"}), 400
    return jsonify(run_practice_map(map_name))


@app.route("/api/random")
def api_run_random():
    rng = random.Random()
    candidates = [
        (r, c)
        for r in range(1, 9)
        for c in range(1, 9)
        if (r, c) not in ((1, 1), (1, 2), (2, 1))
    ]
    n_mines = rng.choice([3, 4, 5])
    picked = rng.sample(candidates, n_mines + 1)
    payload = {
        "size": 8,
        "mp": [1, 1],
        "mines": [list(x) for x in picked[:n_mines]],
        "file": list(picked[-1]),
        "actions": 100,
    }
    return jsonify(
        run_uploaded_mission(
            base_map="map_A",
            map_json_bytes=json.dumps(payload).encode("utf-8"),
        )
    )


@app.route("/api/upload_run", methods=["POST"])
def api_upload_run():
    base_map = request.form.get("base_map", "map_A")

    def read_opt(field: str):
        f = request.files.get(field)
        return f.read() if f and f.filename else None

    try:
        out = run_uploaded_mission(
            base_map=base_map,
            map_json_bytes=read_opt("map_json"),
            intel_live_bytes=read_opt("intel_live"),
            sigint_pings_bytes=read_opt("sigint_pings"),
            listening_posts_bytes=read_opt("listening_posts"),
        )
        return jsonify(out)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/ml_summary")
def api_ml_summary():
    return jsonify(get_ml_summary())


@app.route("/plots/<path:filename>")
def serve_plot(filename: str):
    return send_from_directory(os.path.join(ROOT_DIR, "ml", "plots"), filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8765, debug=False, use_reloader=False)
