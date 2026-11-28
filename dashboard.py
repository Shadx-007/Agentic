"""
Read-only local Mission Control web viewer for Operation DEAD DROP (`dashboard.py`).
Imports `sim.py` and `agent.py` without modifying any competition files.
Run: .venv\\Scripts\\python.exe dashboard.py
Open: http://127.0.0.1:8765
"""

from __future__ import annotations

import os
from flask import Flask, jsonify, send_from_directory

from agent import DeadDropAgent
from sim import SIZE, Sim

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)


def _simulate_map(map_name: str) -> dict:
    sim = Sim.practice(map_name, kit_dir=BASE_DIR)
    percept = sim.reset()
    ag = DeadDropAgent(sim)

    steps = []
    # Initial state before first move
    init_res = ag.prop_kb.infer(mine_priors=ag.belief_map.mine_prior)
    ag.belief_map.update_from_kb(
        init_res.proven_safe,
        init_res.proven_mines,
        init_res.file_candidates,
        init_res.mine_posteriors,
    )
    steps.append({
        "step": 0,
        "pos": list(percept["pos"]),
        "tremor": percept["tremor"],
        "signal": percept["signal"],
        "has_file": percept["has_file"],
        "actions_left": percept["actions_left"],
        "last_result": percept["last_result"],
        "action": "START",
        "visited": [list(c) for c in sim._visited],
        "proven_safe": [list(c) for c in init_res.proven_safe],
        "proven_mines": [list(c) for c in init_res.proven_mines],
        "file_candidates": [list(c) for c in init_res.file_candidates],
        "mine_belief": {f"{r},{c}": round(ag.belief_map.mine_belief[(r, c)], 3) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)},
        "file_belief": {f"{r},{c}": round(ag.belief_map.file_belief[(r, c)], 3) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)},
    })

    while not percept["mission_over"]:
        action = ag.step_and_decide(percept)
        percept = sim.step(action)
        res = ag.prop_kb.infer(mine_priors=ag.belief_map.mine_prior)
        ag.belief_map.update_from_kb(
            res.proven_safe, res.proven_mines, res.file_candidates, res.mine_posteriors
        )
        steps.append({
            "step": len(steps),
            "pos": list(percept["pos"]),
            "tremor": percept["tremor"],
            "signal": percept["signal"],
            "has_file": percept["has_file"],
            "actions_left": percept["actions_left"],
            "last_result": percept["last_result"],
            "action": " ".join(str(x) for x in action),
            "visited": [list(c) for c in sim._visited],
            "proven_safe": [list(c) for c in res.proven_safe],
            "proven_mines": [list(c) for c in res.proven_mines],
            "file_candidates": [list(c) for c in res.file_candidates],
            "mine_belief": {f"{r},{c}": round(ag.belief_map.mine_belief[(r, c)], 3) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)},
            "file_belief": {f"{r},{c}": round(ag.belief_map.file_belief[(r, c)], 3) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)},
        })

    return {
        "summary": sim.summary(),
        "mines": [list(m) for m in sorted(sim._mines)],
        "file": list(sim._file),
        "steps": steps,
        "trace": "\n".join(ag.trace_lines),
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Operation DEAD DROP — Mission Control</title>
  <style>
    :root { --bg:#0f172a; --card:#1e293b; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; --safe:#16a34a; --mine:#dc2626; --file:#f59e0b; }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 20px; }
    h1 { margin: 0 0 6px; font-size: 22px; }
    .sub { color: var(--muted); font-size: 13px; margin-bottom: 16px; }
    .bar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 16px; }
    button, select { background: var(--card); color: var(--text); border: 1px solid #334155; padding: 7px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; }
    button:hover { border-color: var(--accent); }
    button.active { background: #0284c7; border-color: #38bdf8; }
    .layout { display: grid; grid-template-columns: 440px 1fr; gap: 18px; align-items: start; }
    @media (max-width: 960px) { .layout { grid-template-columns: 1fr; } }
    .card { background: var(--card); border: 1px solid #334155; border-radius: 12px; padding: 16px; }
    .grid { display: grid; grid-template-columns: repeat(8, 48px); gap: 4px; margin-top: 10px; }
    .cell { width: 48px; height: 48px; border-radius: 6px; border: 1px solid #334155; display: flex; flex-direction: column; align-items: center; justify-content: center; font-size: 11px; position: relative; background: #0b1220; }
    .cell .coord { font-size: 9px; color: #64748b; position: absolute; top: 2px; left: 3px; }
    .cell .badge { font-weight: 700; font-size: 13px; }
    .cell .prob { font-size: 9px; color: #cbd5e1; }
    .cell.safe { background: rgba(22,163,74,0.18); border-color: rgba(22,163,74,0.5); }
    .cell.visited { background: rgba(56,189,248,0.22); border-color: #38bdf8; }
    .cell.mine { background: rgba(220,38,38,0.35); border-color: #ef4444; }
    .cell.filecell { background: rgba(245,158,11,0.30); border-color: #fbbf24; }
    .cell.agent { outline: 3px solid #f8fafc; z-index: 2; }
    .stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 12px; font-size: 12px; }
    .stat { background: #0f172a; padding: 8px 10px; border-radius: 8px; }
    .stat b { display: block; color: var(--accent); font-size: 14px; margin-top: 2px; }
    pre { background: #0b1220; padding: 12px; border-radius: 8px; overflow: auto; max-height: 410px; font-size: 11.5px; line-height: 1.45; color: #cbd5e1; }
    .plots { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 16px; }
    .plots img { width: 100%; border-radius: 8px; border: 1px solid #334155; background: white; }
  </style>
</head>
<body>
  <h1>Operation DEAD DROP — Mission Control</h1>
  <div class="sub">Live replay of <code>agent.py</code> + Propositional DPLL / FOL Chaining + Bayesian ML Fusion on unmodified <code>sim.py</code></div>

  <div class="bar">
    <button id="btnA" class="active" onclick="loadMap('map_A')">Map A</button>
    <button id="btnB" onclick="loadMap('map_B')">Map B</button>
    <button onclick="prevStep()">◀ Prev</button>
    <button id="playBtn" onclick="togglePlay()">▶ Play</button>
    <button onclick="nextStep()">Next ▶</button>
    <input id="slider" type="range" min="0" max="0" value="0" oninput="goStep(+this.value)" style="width:200px" />
    <span id="stepLabel" style="font-size:13px;color:#94a3b8;">Step 0</span>
    <label style="font-size:12px;margin-left:auto;"><input type="checkbox" id="revealMines" checked onchange="render()" /> Reveal true mines/file</label>
  </div>

  <div class="layout">
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong>8×8 Tactical Sector (North ↑)</strong>
        <span id="summaryPill" style="font-size:12px;color:#4ade80;"></span>
      </div>
      <div id="grid" class="grid"></div>
      <div class="stats" id="stats"></div>
    </div>

    <div class="card">
      <strong>Reasoning &amp; Proof Trace</strong>
      <pre id="traceBox">Loading...</pre>
    </div>
  </div>

  <div class="plots">
    <div class="card">
      <strong>Classifier ROC, Confusion Matrix &amp; Cost Thresholding</strong>
      <img src="/plots/ml_classifier_evaluation.png" alt="Classifier Evaluation" />
    </div>
    <div class="card">
      <strong>Calibration Regression &amp; Spatial Trilateration + DBSCAN</strong>
      <img src="/plots/ml_spatial_fusion.png" alt="Spatial Fusion" />
    </div>
  </div>

<script>
let DATA = null;
let CUR = 0;
let TIMER = null;

async function loadMap(name) {
  if (TIMER) { clearInterval(TIMER); TIMER = null; document.getElementById('playBtn').textContent = '▶ Play'; }
  document.getElementById('btnA').classList.toggle('active', name === 'map_A');
  document.getElementById('btnB').classList.toggle('active', name === 'map_B');
  const res = await fetch('/api/run/' + name);
  DATA = await res.json();
  CUR = 0;
  const sl = document.getElementById('slider');
  sl.max = DATA.steps.length - 1;
  sl.value = 0;
  document.getElementById('traceBox').textContent = DATA.trace;
  const s = DATA.summary;
  document.getElementById('summaryPill').textContent =
    `${s.map}: extracted=${s.file_extracted} | alive=${s.agent_alive} | actions=${s.actions_used}`;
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
    }, 350);
  }
}

function render() {
  if (!DATA) return;
  const st = DATA.steps[CUR];
  document.getElementById('stepLabel').textContent = `Step ${CUR} / ${DATA.steps.length - 1}`;
  const reveal = document.getElementById('revealMines').checked;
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
      const probTxt = pf >= 0.05 ? `F:${(pf*100).toFixed(0)}%` : (pm >= 0.05 && !safeSet.has(k) ? `M:${(pm*100).toFixed(0)}%` : '');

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

loadMap('map_A');
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return HTML_PAGE


@app.route("/api/run/<map_name>")
def run_map(map_name: str):
    if map_name not in ("map_A", "map_B"):
        return jsonify({"error": "Invalid map"}), 400
    return jsonify(_simulate_map(map_name))


@app.route("/plots/<path:filename>")
def serve_plot(filename: str):
    return send_from_directory(os.path.join(BASE_DIR, "plots"), filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8765, debug=False, use_reloader=False)
