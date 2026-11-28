"""
Clean Dark Tactical Verification UI for Operation DEAD DROP (`frontend/app.py`).

Run: .venv\\Scripts\\python.exe -m frontend.app
URL: http://127.0.0.1:8765
"""

from __future__ import annotations

import json
import os
import random
import sys
from flask import Flask, Response, jsonify, request, send_from_directory

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

CUSTOM_MAPS_DIR = os.path.join(ROOT_DIR, "custom_maps")

from frontend.components import (
    generate_synthetic_intel_for_map,
    get_ml_summary,
    render_dark_ml_plot,
    run_practice_map,
    run_uploaded_mission,
)

app = Flask(__name__)


HTML_UI = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Operation DEAD DROP — Tactical Command</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    :root {
      --bg: #0B0E14;
      --card: #131822;
      --card-2: #0F141D;
      --border: #232B3A;
      --gold: #E5B84B;
      --safe: #22C55E;
      --danger: #EF4444;
      --info: #38BDF8;
      --text: #F1F5F9;
      --muted: #94A3B8;
      --dim: #64748B;
      --r: 10px;
      --rs: 7px;
      --sans: 'Inter', system-ui, -apple-system, sans-serif;
      --mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Consolas, monospace;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      font-size: 13.5px;
      line-height: 1.5;
      min-height: 100vh;
    }
    .mono { font-family: var(--mono); }

    .shell {
      max-width: 1360px;
      margin: 0 auto;
      padding: 18px 22px 42px;
    }

    /* ── Compact Top Header ── */
    .topbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      padding: 14px 18px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--r);
      margin-bottom: 14px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .brand-mark {
      width: 10px;
      height: 10px;
      border-radius: 2px;
      background: var(--gold);
      box-shadow: 0 0 10px rgba(229, 184, 75, 0.45);
    }
    .brand h1 {
      font-size: 16px;
      font-weight: 700;
      letter-spacing: 0.6px;
      text-transform: uppercase;
    }
    .header-pills {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 11.5px;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--card-2);
      color: var(--muted);
    }
    .pill b { color: var(--text); font-family: var(--mono); font-weight: 600; }
    .pill.gold { border-color: rgba(229, 184, 75, 0.45); color: var(--gold); }
    .pill.safe { border-color: rgba(34, 197, 94, 0.45); color: var(--safe); background: rgba(34, 197, 94, 0.08); }
    .pill.danger { border-color: rgba(239, 68, 68, 0.45); color: var(--danger); background: rgba(239, 68, 68, 0.08); }
    .pill.info { border-color: rgba(56, 189, 248, 0.45); color: var(--info); background: rgba(56, 189, 248, 0.08); }

    /* ── Top-Level Tabs ── */
    .nav-tabs {
      display: flex;
      gap: 4px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 16px;
    }
    .nav-tab {
      background: transparent;
      border: none;
      border-bottom: 2px solid transparent;
      color: var(--muted);
      padding: 9px 16px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: color 0.15s, border-color 0.15s;
    }
    .nav-tab:hover { color: var(--text); }
    .nav-tab.active {
      color: var(--gold);
      border-bottom-color: var(--gold);
    }

    /* ── Cards & Panels ── */
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--r);
      padding: 16px;
      margin-bottom: 14px;
    }
    .card-hd {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 12px;
      flex-wrap: wrap;
    }
    .card-title {
      font-size: 12.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.7px;
      color: var(--muted);
    }

    /* ── Controls & Buttons ── */
    .toolbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      padding: 10px 14px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--r);
      margin-bottom: 14px;
    }
    .btn-group { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }

    .btn {
      background: var(--card-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: var(--rs);
      padding: 6px 12px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      font-family: var(--sans);
      transition: border-color 0.15s, background 0.15s, color 0.15s;
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }
    .btn:hover { border-color: var(--muted); }
    .btn.active {
      border-color: var(--gold);
      color: var(--gold);
      background: rgba(229, 184, 75, 0.10);
    }
    .btn-primary {
      background: var(--gold);
      color: #0B0E14;
      border-color: var(--gold);
    }
    .btn-primary:hover { filter: brightness(1.06); border-color: var(--gold); }
    .btn-safe {
      border-color: rgba(34, 197, 94, 0.45);
      color: var(--safe);
      background: rgba(34, 197, 94, 0.08);
    }
    .btn-danger {
      border-color: rgba(239, 68, 68, 0.45);
      color: var(--danger);
      background: rgba(239, 68, 68, 0.08);
    }
    .btn:disabled { opacity: 0.4; cursor: not-allowed; }

    select, input[type="text"] {
      background: var(--card-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: var(--rs);
      padding: 6px 10px;
      font-size: 12px;
      font-family: var(--sans);
    }
    select:focus, input[type="text"]:focus, textarea:focus {
      outline: none;
      border-color: var(--gold);
    }

    /* Segmented toggle */
    .seg {
      display: inline-flex;
      background: var(--card-2);
      border: 1px solid var(--border);
      border-radius: var(--rs);
      padding: 2px;
      gap: 2px;
    }
    .seg button {
      background: transparent;
      border: none;
      color: var(--muted);
      padding: 5px 10px;
      border-radius: 5px;
      font-size: 11.5px;
      font-weight: 600;
      cursor: pointer;
    }
    .seg button.active {
      background: var(--card);
      color: var(--gold);
      border: 1px solid var(--border);
    }

    /* ── KPI Row (Max 4 per row) ── */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }
    @media (max-width: 820px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
    .kpi {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--r);
      padding: 12px 14px;
    }
    .kpi-label {
      font-size: 10.5px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.7px;
      color: var(--muted);
    }
    .kpi-val {
      font-family: var(--mono);
      font-size: 18px;
      font-weight: 700;
      margin-top: 4px;
      color: var(--text);
    }
    .kpi-sub {
      font-size: 11px;
      color: var(--dim);
      margin-top: 2px;
      font-family: var(--mono);
    }

    /* ── 2-Column Workspace ── */
    .grid-2 {
      display: grid;
      grid-template-columns: 1.05fr 1fr;
      gap: 14px;
      align-items: start;
    }
    .grid-charts {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }
    @media (max-width: 980px) {
      .grid-2, .grid-charts { grid-template-columns: 1fr; }
    }

    /* ── 8x8 Tactical Board (with external row/col axes) ── */
    .board-outer {
      display: flex;
      flex-direction: column;
      align-items: center;
    }
    .board-with-rows {
      display: grid;
      grid-template-columns: 20px 1fr;
      gap: 6px;
      align-items: center;
      width: 100%;
      max-width: 460px;
    }
    .row-axis {
      display: grid;
      grid-template-rows: repeat(8, 1fr);
      gap: 5px;
      height: 100%;
      font-family: var(--mono);
      font-size: 10.5px;
      color: var(--dim);
      text-align: right;
    }
    .row-axis span { display: flex; align-items: center; justify-content: flex-end; }
    .col-axis {
      display: grid;
      grid-template-columns: repeat(8, 1fr);
      gap: 5px;
      width: 100%;
      max-width: 460px;
      padding-left: 26px;
      margin-top: 5px;
      font-family: var(--mono);
      font-size: 10.5px;
      color: var(--dim);
      text-align: center;
    }
    .board {
      display: grid;
      grid-template-columns: repeat(8, minmax(0, 1fr));
      gap: 5px;
      width: 100%;
    }
    .cell {
      aspect-ratio: 1;
      border-radius: var(--rs);
      border: 1px solid var(--border);
      background: var(--card-2);
      display: flex;
      align-items: center;
      justify-content: center;
      font-family: var(--mono);
      font-size: 12px;
      font-weight: 600;
      position: relative;
      user-select: none;
      transition: border-color 0.12s, background 0.12s, transform 0.1s;
    }
    .cell.safe {
      background: rgba(34, 197, 94, 0.10);
      border-color: rgba(34, 197, 94, 0.32);
      color: var(--safe);
    }
    .cell.visited {
      background: rgba(56, 189, 248, 0.13);
      border-color: rgba(56, 189, 248, 0.40);
      color: var(--info);
    }
    .cell.mine {
      background: rgba(239, 68, 68, 0.18);
      border-color: rgba(239, 68, 68, 0.55);
      color: var(--danger);
    }
    .cell.filecell {
      background: rgba(229, 184, 75, 0.18);
      border-color: rgba(229, 184, 75, 0.65);
      color: var(--gold);
    }
    .cell.mp {
      border-style: dashed;
      border-color: rgba(229, 184, 75, 0.45);
    }
    .cell.agent {
      outline: 2px solid var(--gold);
      outline-offset: -1px;
      background: rgba(229, 184, 75, 0.20);
      color: var(--gold);
      z-index: 2;
    }
    .cell .pct {
      font-size: 10.5px;
      font-weight: 600;
      letter-spacing: -0.3px;
    }
    .cell .icon {
      font-size: 15px;
      line-height: 1;
    }
    .cell.builder { cursor: pointer; }
    .cell.builder:hover { border-color: var(--gold); transform: scale(1.03); }
    .cell.builder.blocked { opacity: 0.35; cursor: not-allowed; }
    .cell.builder.blocked:hover { border-color: var(--border); transform: none; }

    .legend {
      margin-top: 10px;
      font-size: 11.5px;
      color: var(--muted);
      display: flex;
      gap: 14px;
      flex-wrap: wrap;
      justify-content: center;
      font-family: var(--mono);
    }
    .legend span { display: inline-flex; align-items: center; gap: 5px; }
    .dot { width: 8px; height: 8px; border-radius: 2px; display: inline-block; }

    /* ── Replay Scrubber ── */
    .scrubber {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }
    .scrubber input[type="range"] {
      width: 170px;
      accent-color: var(--gold);
      cursor: pointer;
    }

    /* ── Assessment Panel ── */
    .section-row {
      padding: 10px 0;
      border-bottom: 1px solid var(--border);
    }
    .section-row:last-child { border-bottom: none; padding-bottom: 0; }
    .section-lbl {
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.6px;
      color: var(--muted);
      margin-bottom: 6px;
    }
    .chips { display: flex; flex-wrap: wrap; gap: 6px; }
    .chip {
      font-family: var(--mono);
      font-size: 11px;
      font-weight: 600;
      padding: 3px 8px;
      border-radius: 5px;
      border: 1px solid var(--border);
      background: var(--card-2);
      color: var(--text);
    }
    .chip.danger { border-color: rgba(239,68,68,.45); color: var(--danger); background: rgba(239,68,68,.08); }
    .chip.gold { border-color: rgba(229,184,75,.45); color: var(--gold); background: rgba(229,184,75,.08); }
    .chip.info { border-color: rgba(56,189,248,.45); color: var(--info); background: rgba(56,189,248,.08); }
    .chip.safe { border-color: rgba(34,197,94,.45); color: var(--safe); background: rgba(34,197,94,.08); }

    .bar-meter {
      height: 6px;
      background: var(--card-2);
      border: 1px solid var(--border);
      border-radius: 999px;
      overflow: hidden;
      margin-top: 4px;
    }
    .bar-fill { height: 100%; transition: width 0.2s; }

    /* ── Expanders (Clean st.expander equivalent) ── */
    details.expander {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--r);
      margin-bottom: 12px;
      overflow: hidden;
    }
    details.expander > summary {
      padding: 12px 16px;
      cursor: pointer;
      font-size: 12.5px;
      font-weight: 600;
      color: var(--text);
      list-style: none;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    details.expander > summary::-webkit-details-marker { display: none; }
    details.expander > summary::after {
      content: "▸";
      color: var(--muted);
      font-family: var(--mono);
    }
    details.expander[open] > summary {
      border-bottom: 1px solid var(--border);
      color: var(--gold);
    }
    details.expander[open] > summary::after { content: "▾"; color: var(--gold); }
    .exp-body { padding: 14px 16px; }

    /* ── Tables & Trace ── */
    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th, td {
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }
    th {
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.6px;
      color: var(--muted);
    }
    td.num { font-family: var(--mono); }
    pre.trace {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: var(--rs);
      padding: 12px;
      font-family: var(--mono);
      font-size: 11px;
      line-height: 1.5;
      color: #CBD5E1;
      max-height: 360px;
      overflow: auto;
    }

    /* ── Charts ── */
    .chart-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--r);
      padding: 12px;
    }
    .chart-card img {
      width: 100%;
      display: block;
      border-radius: var(--rs);
    }

    /* ── Saved Maps Gallery ── */
    .map-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
      gap: 10px;
    }
    .map-item {
      background: var(--card-2);
      border: 1px solid var(--border);
      border-radius: var(--rs);
      padding: 10px;
      text-align: center;
    }
    .map-item-name {
      font-weight: 600;
      font-size: 12px;
      margin-bottom: 6px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .mini-grid {
      display: grid;
      grid-template-columns: repeat(8, 1fr);
      gap: 1px;
      width: 64px;
      height: 64px;
      margin: 0 auto 6px;
    }
    .mini-c { background: #1B2332; border-radius: 1px; }
    .mini-c.m { background: var(--danger); }
    .mini-c.f { background: var(--gold); }

    /* ── Upload boxes & JSON editor ── */
    .upload-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }
    .upload-box {
      background: var(--card-2);
      border: 1px dashed var(--border);
      border-radius: var(--rs);
      padding: 10px 12px;
    }
    .upload-box label {
      display: block;
      font-size: 11.5px;
      font-weight: 600;
      color: var(--info);
      margin-bottom: 6px;
      font-family: var(--mono);
    }
    .upload-box input { width: 100%; font-size: 11px; color: var(--muted); }
    textarea.json-edit {
      width: 100%;
      min-height: 110px;
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: var(--rs);
      padding: 10px;
      font-family: var(--mono);
      font-size: 11.5px;
      resize: vertical;
    }

    /* ── Modal & Utilities ── */
    .modal-backdrop {
      position: fixed;
      inset: 0;
      background: rgba(11, 14, 20, 0.78);
      display: flex;
      align-items: center;
      justify-content: center;
      z-index: 100;
    }
    .modal-box {
      width: 360px;
      max-width: 92vw;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--r);
      padding: 18px;
    }
    .hidden { display: none !important; }
    .err { color: var(--danger); font-size: 12px; margin-top: 6px; }
    .muted-note { color: var(--muted); font-size: 12px; }
  </style>
</head>
<body>
<div class="shell">

  <!-- Compact Top Header -->
  <header class="topbar">
    <div class="brand">
      <span class="brand-mark"></span>
      <h1>Operation DEAD DROP</h1>
    </div>
    <div class="header-pills">
      <span class="pill gold">MAP <b id="hdrMap">map_A</b></span>
      <span class="pill info">INTEL <b id="hdrDataset">practice</b></span>
      <span class="pill" id="hdrOutcome">STATUS <b>READY</b></span>
    </div>
  </header>

  <!-- Clean Top-Level Tabs -->
  <nav class="nav-tabs">
    <button class="nav-tab active" id="tabBtnMission" onclick="switchTab('mission')">Mission Control</button>
    <button class="nav-tab" id="tabBtnMl" onclick="switchTab('ml')">ML &amp; Intel</button>
    <button class="nav-tab" id="tabBtnData" onclick="switchTab('data')">Data &amp; Maps</button>
  </nav>

  <!-- ═══════════════ TAB 1: MISSION CONTROL ═══════════════ -->
  <section id="tabMission">
    <!-- Scenario & Replay Toolbar -->
    <div class="toolbar">
      <div class="btn-group">
        <button class="btn active" id="btnMapA" onclick="runPractice('map_A')">Map A</button>
        <button class="btn" id="btnMapB" onclick="runPractice('map_B')">Map B</button>
        <button class="btn" id="btnRandom" onclick="runRandom()">Random Map</button>
        <button class="btn" onclick="switchTab('data')">Custom Builder →</button>
      </div>
      <div class="scrubber">
        <button class="btn" onclick="goStep(0)" title="First">|◀</button>
        <button class="btn" onclick="prevStep()" title="Prev">◀</button>
        <button class="btn btn-primary" id="playBtn" onclick="togglePlay()">▶ Play</button>
        <button class="btn" onclick="nextStep()" title="Next">▶</button>
        <button class="btn" onclick="goStep(9999)" title="Last">▶|</button>
        <input type="range" id="stepSlider" min="0" max="0" value="0" oninput="goStep(+this.value)" />
        <span class="mono muted-note" id="stepReadout">0 / 0</span>
      </div>
    </div>

    <!-- 4 Compact KPI Cards -->
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Position &amp; Payload</div>
        <div class="kpi-val" id="kpiPos">(1, 1)</div>
        <div class="kpi-sub" id="kpiFileState">Searching for file</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Action Budget</div>
        <div class="kpi-val" id="kpiActions">100 left</div>
        <div class="kpi-sub" id="kpiLastAction">START → INIT</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Local Sensors</div>
        <div class="kpi-val" id="kpiSensors">CLEAR</div>
        <div class="kpi-sub" id="kpiSignalSub">Signal: NONE</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">KB Knowledge</div>
        <div class="kpi-val" id="kpiKb">0 mines</div>
        <div class="kpi-sub" id="kpiKbSub">0 safe · 63 file cands</div>
      </div>
    </div>

    <!-- Main 2-Col Board + Tactical Assessment -->
    <div class="grid-2">
      <!-- Left: 8x8 Tactical Grid -->
      <div class="card">
        <div class="card-hd">
          <span class="card-title">8×8 Tactical Grid (North ↑)</span>
          <div class="btn-group">
            <div class="seg" id="overlaySeg">
              <button class="active" data-mode="logic" onclick="setOverlay('logic')">Logic State</button>
              <button data-mode="mine" onclick="setOverlay('mine')">Mine Risk %</button>
              <button data-mode="file" onclick="setOverlay('file')">File Belief %</button>
            </div>
            <button class="btn active" id="truthToggle" onclick="toggleTruth()">Truth: ON</button>
          </div>
        </div>

        <div class="board-outer">
          <div class="board-with-rows">
            <div class="row-axis" id="simRowAxis"></div>
            <div class="board" id="simBoard"></div>
          </div>
          <div class="col-axis" id="simColAxis"></div>
          <div class="legend">
            <span><i class="dot" style="background:var(--gold)"></i>Agent / File</span>
            <span><i class="dot" style="background:var(--info)"></i>Visited</span>
            <span><i class="dot" style="background:var(--safe)"></i>Safe</span>
            <span><i class="dot" style="background:var(--danger)"></i>Mine</span>
            <span>🏠 MP (1,1)</span>
          </div>
        </div>
      </div>

      <!-- Right: Tactical Assessment -->
      <div class="card">
        <div class="card-hd">
          <span class="card-title">Agent Intelligence &amp; Spatial Fusion</span>
          <span class="pill" id="phasePill">EXPLORING</span>
        </div>

        <div class="section-row">
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
            <div>
              <div class="section-lbl">Mines Localized (<span class="mono" id="mineFrac">0/0</span>)</div>
              <div class="bar-meter"><div class="bar-fill" id="mineBar" style="width:0%;background:var(--danger)"></div></div>
            </div>
            <div>
              <div class="section-lbl">Sector Explored (<span class="mono" id="expFrac">0%</span>)</div>
              <div class="bar-meter"><div class="bar-fill" id="expBar" style="width:0%;background:var(--info)"></div></div>
            </div>
          </div>
        </div>

        <div class="section-row">
          <div class="section-lbl">Proven Mines</div>
          <div class="chips" id="chipMines"><span class="muted-note">None proven yet</span></div>
        </div>

        <div class="section-row">
          <div class="section-lbl">High-Risk Frontier (P ≥ 25%)</div>
          <div class="chips" id="chipDanger"><span class="muted-note">No elevated risk cells</span></div>
        </div>

        <div class="section-row">
          <div class="section-lbl">Top File Candidates (Belief ≥ 8%)</div>
          <div class="chips" id="chipFile"><span class="muted-note">Evaluating…</span></div>
        </div>

        <div class="section-row">
          <div class="section-lbl">Pre-Mission Spatial ML (DBSCAN + Trilateration)</div>
          <div class="mono muted-note" id="spatialSummary" style="font-size:11.5px;">—</div>
        </div>
      </div>
    </div>

    <!-- Collapsible Expanders for Heavy Logs & Tables -->
    <details class="expander">
      <summary>Pre-Mission Intel Reports &amp; Rule 1 Overrides (<span class="mono" id="intelCount">0</span>)</summary>
      <div class="exp-body" style="overflow-x:auto;">
        <table>
          <thead><tr><th>ID</th><th>Cell</th><th>Claim</th><th>Source</th><th>P(Acc)</th><th>Status</th></tr></thead>
          <tbody id="intelTableBody"></tbody>
        </table>
      </div>
    </details>

    <details class="expander">
      <summary>Logic KB Trace, Resolution Refutations &amp; FOL Proofs</summary>
      <div class="exp-body">
        <pre class="trace" id="traceBox">Loading trace…</pre>
      </div>
    </details>
  </section>

  <!-- ═══════════════ TAB 2: ML & INTEL ═══════════════ -->
  <section id="tabMl" class="hidden">
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Best Classifier</div>
        <div class="kpi-val" id="mlBestClf">—</div>
        <div class="kpi-sub" id="mlBestAuc">ROC-AUC —</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Cost-Optimal τ*</div>
        <div class="kpi-val" id="mlTau">—</div>
        <div class="kpi-sub" id="mlCostSave">vs 0.50 baseline</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Calibration Regressor</div>
        <div class="kpi-val" id="mlBestReg">—</div>
        <div class="kpi-sub" id="mlRegMetrics">RMSE —</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">CV Protocol</div>
        <div class="kpi-val">5-Fold CV</div>
        <div class="kpi-sub">intel_history.csv (N=600)</div>
      </div>
    </div>

    <!-- 2-Column Dark-Themed Chart Grid -->
    <div class="grid-charts" style="margin-bottom:14px;">
      <div class="chart-card"><img src="/api/dark_plot/roc" alt="ROC Curves" /></div>
      <div class="chart-card"><img src="/api/dark_plot/cost_cm" alt="Confusion Matrix and Cost Sweep" /></div>
      <div class="chart-card"><img src="/api/dark_plot/regression" alt="Calibration Regression" /></div>
      <div class="chart-card"><img src="/api/dark_plot/spatial" alt="Spatial Fusion" /></div>
    </div>

    <details class="expander">
      <summary>5-Fold Stratified CV Classifier Comparison &amp; Source Slices</summary>
      <div class="exp-body" id="mlClfTable" style="overflow-x:auto;">Loading…</div>
    </details>

    <details class="expander">
      <summary>Asymmetric Cost Thresholds &amp; Calibration Regressors</summary>
      <div class="exp-body" id="mlRegTable" style="overflow-x:auto;">Loading…</div>
    </details>
  </section>

  <!-- ═══════════════ TAB 3: DATA & MAPS ═══════════════ -->
  <section id="tabData" class="hidden">
    <div class="grid-2">
      <!-- Left: Manual 8x8 Map Builder -->
      <div class="card">
        <div class="card-hd">
          <span class="card-title">Manual 8×8 Map Builder</span>
          <div class="seg" id="toolSeg">
            <button class="active" data-tool="mine" onclick="setTool('mine')">💣 Mine</button>
            <button data-tool="file" onclick="setTool('file')">📄 File</button>
            <button data-tool="erase" onclick="setTool('erase')">Eraser</button>
          </div>
        </div>

        <div class="board-outer">
          <div class="board-with-rows">
            <div class="row-axis" id="bldRowAxis"></div>
            <div class="board" id="bldBoard"></div>
          </div>
          <div class="col-axis" id="bldColAxis"></div>
        </div>

        <div style="display:flex;justify-content:center;gap:8px;flex-wrap:wrap;margin-top:12px;" id="bldStatusPills"></div>

        <div style="display:flex;justify-content:center;gap:8px;flex-wrap:wrap;margin-top:12px;">
          <select id="intelModeSelect" title="Pre-mission intel behavior for custom map">
            <option value="matched">Intel: Matched Synthetic</option>
            <option value="noisy">Intel: Blind Fallback (Map A)</option>
          </select>
          <button class="btn btn-primary" id="btnRunBuilder" onclick="runManualMap()">▶ Run in Mission Control</button>
          <button class="btn" onclick="randomizeBuilder()">Randomize</button>
          <button class="btn btn-danger" onclick="clearBuilder()">Clear</button>
          <button class="btn btn-safe" onclick="openSaveModal()">Save Map</button>
        </div>
        <div id="builderErr" class="err" style="text-align:center;"></div>
      </div>

      <!-- Right: Saved Custom Maps Library -->
      <div class="card">
        <div class="card-hd">
          <span class="card-title">My Saved Maps Library</span>
          <button class="btn" onclick="refreshMapLibrary()">Refresh</button>
        </div>
        <div class="map-grid" id="mapLibrary">
          <div class="muted-note">Loading saved maps…</div>
        </div>
      </div>
    </div>

    <!-- Collapsible Expanders for JSON & File Uploads -->
    <details class="expander">
      <summary>Import / Export Map JSON</summary>
      <div class="exp-body">
        <textarea class="json-edit" id="jsonEditor" placeholder='{"mines": [[3,3], [5,5], [7,7]], "file": [4,6]}'></textarea>
        <div class="btn-group" style="margin-top:10px;">
          <button class="btn" onclick="importJsonToBuilder()">Import into Builder</button>
          <button class="btn" onclick="exportBuilderToJson()">Export from Builder</button>
          <button class="btn" onclick="copyJsonEditor()">Copy JSON</button>
        </div>
        <div id="jsonErr" class="err"></div>
      </div>
    </details>

    <details class="expander">
      <summary>Upload Custom Map JSON &amp; Dataset CSVs (intel_live, sigint_pings, listening_posts)</summary>
      <div class="exp-body">
        <div class="upload-grid">
          <div class="upload-box">
            <label>map.json</label>
            <input type="file" id="upMapJson" accept=".json" />
          </div>
          <div class="upload-box">
            <label>intel_live.csv</label>
            <input type="file" id="upIntelLive" accept=".csv" />
          </div>
          <div class="upload-box">
            <label>sigint_pings.csv</label>
            <input type="file" id="upSigint" accept=".csv" />
          </div>
          <div class="upload-box">
            <label>listening_posts.csv</label>
            <input type="file" id="upPosts" accept=".csv" />
          </div>
        </div>
        <div class="btn-group">
          <label class="muted-note">Fallback defaults:
            <select id="uploadBaseMap">
              <option value="map_A">map_A</option>
              <option value="map_B">map_B</option>
            </select>
          </label>
          <button class="btn btn-primary" onclick="submitUpload()">▶ Run Uploaded Dataset</button>
        </div>
        <div id="uploadErr" class="err"></div>
      </div>
    </details>
  </section>

</div>

<!-- Save Map Modal -->
<div id="saveModal" class="modal-backdrop hidden">
  <div class="modal-box">
    <div class="card-title" style="margin-bottom:10px;">Save Custom Map</div>
    <input id="saveMapName" type="text" placeholder="Enter map name…" style="width:100%;margin-bottom:12px;" />
    <div style="display:flex;justify-content:flex-end;gap:8px;">
      <button class="btn" onclick="closeSaveModal()">Cancel</button>
      <button class="btn btn-primary" onclick="confirmSaveMap()">Save</button>
    </div>
    <div id="saveModalErr" class="err"></div>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);

let DATA = null;
let CUR = 0;
let PLAY_TIMER = null;
let OVERLAY = 'logic';      // 'logic' | 'mine' | 'file'
let SHOW_TRUTH = true;

let BUILD_MINES = new Set();
let BUILD_FILE = null;
let TOOL = 'mine';
let SAVED_MAPS = [];
const BLOCKED = new Set(['1,1', '1,2', '2,1']);

/* ── Axis Initialization ── */
function initAxes(rowId, colId) {
  let rHtml = '', cHtml = '';
  for (let r = 8; r >= 1; r--) rHtml += `<span>${r}</span>`;
  for (let c = 1; c <= 8; c++) cHtml += `<span>${c}</span>`;
  $(rowId).innerHTML = rHtml;
  $(colId).innerHTML = cHtml;
}

/* ── Tabs ── */
function switchTab(tab) {
  $('tabMission').classList.toggle('hidden', tab !== 'mission');
  $('tabMl').classList.toggle('hidden', tab !== 'ml');
  $('tabData').classList.toggle('hidden', tab !== 'data');
  $('tabBtnMission').classList.toggle('active', tab === 'mission');
  $('tabBtnMl').classList.toggle('active', tab === 'ml');
  $('tabBtnData').classList.toggle('active', tab === 'data');
  if (tab === 'ml') loadMlSummary();
  if (tab === 'data') { initBuilder(); refreshMapLibrary(); }
}

/* ── Practice / Random Runners ── */
async function runPractice(name) {
  $('btnMapA').classList.toggle('active', name === 'map_A');
  $('btnMapB').classList.toggle('active', name === 'map_B');
  $('btnRandom').classList.remove('active');
  const res = await fetch('/api/run/' + name);
  applyMissionData(await res.json(), 'practice (' + name + ')');
}

async function runRandom() {
  $('btnMapA').classList.remove('active');
  $('btnMapB').classList.remove('active');
  $('btnRandom').classList.add('active');
  const res = await fetch('/api/random');
  applyMissionData(await res.json(), 'synthetic matched');
}

/* ── Apply Mission Telemetry ── */
function applyMissionData(data, datasetLabel) {
  if (PLAY_TIMER) { clearInterval(PLAY_TIMER); PLAY_TIMER = null; $('playBtn').textContent = '▶ Play'; }
  DATA = data;
  CUR = 0;
  $('stepSlider').max = Math.max(0, DATA.steps.length - 1);
  $('stepSlider').value = 0;

  const s = DATA.summary;
  const ok = s.file_extracted && s.agent_alive;
  $('hdrMap').textContent = s.map || 'unknown';
  $('hdrDataset').textContent = datasetLabel || 'live';
  const outPill = $('hdrOutcome');
  outPill.className = 'pill ' + (ok ? 'safe' : 'danger');
  outPill.innerHTML = (ok ? 'EXTRACTED' : 'FAILED') + ` <b>${s.actions_used} steps (${DATA.elapsed_s}s)</b>`;

  $('traceBox').textContent = DATA.trace || '';
  $('intelCount').textContent = DATA.reports.length;
  $('intelTableBody').innerHTML = DATA.reports.map(r => {
    const cls = r.status === 'CONSISTENT' ? 'safe' : (r.status === 'CONTRADICTED' ? 'danger' : '');
    return `<tr>
      <td class="mono">${r.report_id}</td>
      <td class="mono">(${r.cell[0]},${r.cell[1]})</td>
      <td>${r.claim}</td>
      <td>${r.source}</td>
      <td class="num">${r.p_accurate.toFixed(3)}</td>
      <td><span class="pill ${cls}">${r.status}</span></td>
    </tr>`;
  }).join('');

  const topT = DATA.top_trilat.slice(0, 3).map(t => `(${t.cell[0]},${t.cell[1]}) ${(t.prob*100).toFixed(1)}%`).join(' · ');
  $('spatialSummary').textContent = `DBSCAN eps=${DATA.sigint.best_eps}, clusters=${DATA.sigint.n_clusters}, noise=${DATA.sigint.n_noise} | Trilat Top-3: ${topT}`;

  renderStep();
}

/* ── Replay Scrubber ── */
function goStep(idx) {
  if (!DATA) return;
  CUR = Math.max(0, Math.min(DATA.steps.length - 1, idx));
  $('stepSlider').value = CUR;
  renderStep();
}
function prevStep() { goStep(CUR - 1); }
function nextStep() { goStep(CUR + 1); }
function togglePlay() {
  if (PLAY_TIMER) {
    clearInterval(PLAY_TIMER); PLAY_TIMER = null; $('playBtn').textContent = '▶ Play';
  } else {
    if (CUR >= DATA.steps.length - 1) CUR = 0;
    $('playBtn').textContent = '⏸ Pause';
    PLAY_TIMER = setInterval(() => {
      if (CUR >= DATA.steps.length - 1) { togglePlay(); return; }
      goStep(CUR + 1);
    }, 300);
  }
}

/* ── Overlay & Truth Toggles ── */
function setOverlay(mode) {
  OVERLAY = mode;
  for (const btn of $('overlaySeg').children) {
    btn.classList.toggle('active', btn.dataset.mode === mode);
  }
  renderStep();
}
function toggleTruth() {
  SHOW_TRUTH = !SHOW_TRUTH;
  const btn = $('truthToggle');
  btn.classList.toggle('active', SHOW_TRUTH);
  btn.textContent = SHOW_TRUTH ? 'Truth: ON' : 'Truth: OFF';
  renderStep();
}

/* ── Render Current Step ── */
function renderStep() {
  if (!DATA) return;
  const st = DATA.steps[CUR];
  $('stepReadout').textContent = `${CUR} / ${DATA.steps.length - 1}`;

  const visited = new Set(st.visited.map(p => p[0] + ',' + p[1]));
  const safe = new Set(st.proven_safe.map(p => p[0] + ',' + p[1]));
  const mines = new Set(st.proven_mines.map(p => p[0] + ',' + p[1]));
  const trueMines = new Set(DATA.mines.map(p => p[0] + ',' + p[1]));
  const fileKey = DATA.file[0] + ',' + DATA.file[1];
  const agentKey = st.pos[0] + ',' + st.pos[1];

  // KPIs (4 cards)
  $('kpiPos').textContent = `(${st.pos[0]}, ${st.pos[1]})`;
  $('kpiFileState').textContent = st.has_file ? 'Payload secured (returning to MP)' : 'Locating classified file';
  $('kpiActions').textContent = `${st.actions_left} left`;
  $('kpiLastAction').textContent = `${st.action} → ${st.last_result}`;
  $('kpiSensors').textContent = st.tremor ? 'TREMOR' : 'CLEAR';
  $('kpiSensors').style.color = st.tremor ? 'var(--danger)' : 'var(--safe)';
  $('kpiSignalSub').textContent = `Signal: ${st.signal}`;
  $('kpiKb').textContent = `${mines.size} / ${trueMines.size} mines`;
  $('kpiKbSub').textContent = `${safe.size} safe · ${st.file_candidates.length} file cands`;

  // Board
  const board = $('simBoard');
  board.innerHTML = '';
  for (let r = 8; r >= 1; r--) {
    for (let c = 1; c <= 8; c++) {
      const k = r + ',' + c;
      const pm = st.mine_belief[k] || 0;
      const pf = st.file_belief[k] || 0;
      const div = document.createElement('div');
      div.className = 'cell';
      if (r === 1 && c === 1) div.classList.add('mp');

      const isAgent = k === agentKey;
      const isProvenMine = mines.has(k);
      const isTrueMine = SHOW_TRUTH && trueMines.has(k);
      const isTrueFile = SHOW_TRUTH && k === fileKey;

      if (OVERLAY === 'logic') {
        if (safe.has(k)) div.classList.add('safe');
        if (visited.has(k)) div.classList.add('visited');
        if (isProvenMine || isTrueMine) div.classList.add('mine');
        if (isTrueFile) div.classList.add('filecell');
      } else if (OVERLAY === 'mine') {
        if (safe.has(k)) {
          div.classList.add('safe');
        } else {
          const alpha = Math.min(0.65, 0.08 + pm * 0.75);
          div.style.background = `rgba(239, 68, 68, ${alpha.toFixed(2)})`;
          div.style.borderColor = pm >= 0.3 ? 'rgba(239,68,68,0.6)' : 'var(--border)';
        }
      } else if (OVERLAY === 'file') {
        const alpha = Math.min(0.65, 0.06 + pf * 1.4);
        div.style.background = `rgba(229, 184, 75, ${alpha.toFixed(2)})`;
        div.style.borderColor = pf >= 0.1 ? 'rgba(229,184,75,0.65)' : 'var(--border)';
      }
      if (isAgent) div.classList.add('agent');

      // Single crisp cell label (zero overlap)
      let content = '';
      if (isAgent) {
        content = '<span class="icon">🤖</span>';
      } else if (OVERLAY === 'mine') {
        content = isTrueMine && SHOW_TRUTH && !isProvenMine
          ? `<span class="pct" style="color:var(--danger)">💣${(pm*100).toFixed(0)}%</span>`
          : `<span class="pct">${safe.has(k) ? '0%' : (pm*100).toFixed(0) + '%'}</span>`;
      } else if (OVERLAY === 'file') {
        content = pf >= 0.01 ? `<span class="pct">${(pf*100).toFixed(0)}%</span>` : (isTrueFile ? '<span class="icon">📄</span>' : '');
      } else {
        if (isTrueFile) content = '<span class="icon">📄</span>';
        else if (isProvenMine || isTrueMine) content = '<span class="icon">💣</span>';
        else if (r === 1 && c === 1) content = '<span class="pct" style="color:var(--gold)">MP</span>';
        else if (visited.has(k)) content = '·';
      }
      div.innerHTML = content;
      div.title = `(${r},${c}) | P(Mine)=${(pm*100).toFixed(1)}% | P(File)=${(pf*100).toFixed(1)}%`;
      board.appendChild(div);
    }
  }

  // Assessment Panel
  const phase = $('phasePill');
  if (st.last_result === 'EXTRACTED') {
    phase.className = 'pill safe'; phase.textContent = 'MISSION COMPLETE';
  } else if (st.has_file) {
    phase.className = 'pill gold'; phase.textContent = 'EXTRACTING TO MP';
  } else if (st.file_candidates.length <= 3) {
    phase.className = 'pill info'; phase.textContent = 'LOCALIZING FILE';
  } else {
    phase.className = 'pill'; phase.textContent = 'EXPLORING';
  }

  const mPct = trueMines.size ? Math.round((mines.size / trueMines.size) * 100) : 0;
  const ePct = Math.round((visited.size / 64) * 100);
  $('mineFrac').textContent = `${mines.size}/${trueMines.size}`;
  $('mineBar').style.width = mPct + '%';
  $('expFrac').textContent = `${ePct}%`;
  $('expBar').style.width = ePct + '%';

  $('chipMines').innerHTML = mines.size
    ? [...mines].map(k => `<span class="chip danger">(${k})</span>`).join('')
    : '<span class="muted-note">None proven yet</span>';

  const dangerList = [];
  const fileList = [];
  for (let r = 1; r <= 8; r++) {
    for (let c = 1; c <= 8; c++) {
      const k = r + ',' + c;
      const pm = st.mine_belief[k] || 0;
      const pf = st.file_belief[k] || 0;
      if (pm >= 0.25 && !safe.has(k) && !mines.has(k)) dangerList.push({ k, p: pm });
      if (pf >= 0.08 && !st.has_file) fileList.push({ k, p: pf });
    }
  }
  dangerList.sort((a, b) => b.p - a.p);
  fileList.sort((a, b) => b.p - a.p);

  $('chipDanger').innerHTML = dangerList.length
    ? dangerList.slice(0, 6).map(x => `<span class="chip danger">(${x.k}) ${(x.p*100).toFixed(0)}%</span>`).join('')
    : '<span class="muted-note">No elevated risk cells</span>';

  $('chipFile').innerHTML = st.has_file
    ? '<span class="chip safe">Secured by agent</span>'
    : (fileList.length
        ? fileList.slice(0, 6).map(x => `<span class="chip gold">(${x.k}) ${(x.p*100).toFixed(0)}%</span>`).join('')
        : '<span class="muted-note">Broad search</span>');
}

/* ── ML & Intel Tab ── */
let ML_LOADED = false;
async function loadMlSummary() {
  if (ML_LOADED) return;
  const m = await (await fetch('/api/ml_summary')).json();
  ML_LOADED = true;

  const best = m.clf_results[m.best_clf_name];
  const t = m.thresh_info;
  const reg = m.reg_results[m.best_reg_name];

  $('mlBestClf').textContent = m.best_clf_name;
  $('mlBestAuc').textContent = `ROC-AUC ${best.roc_auc.toFixed(4)} [${best.roc_auc_ci95[0].toFixed(3)}, ${best.roc_auc_ci95[1].toFixed(3)}]`;
  $('mlTau').textContent = `τ* = ${t.empirical_tau.toFixed(2)}`;
  $('mlCostSave').textContent = `Cost ${t.min_expected_cost.toFixed(3)} vs ${t.cost_at_05.toFixed(3)} @0.50`;
  $('mlBestReg').textContent = m.best_reg_name;
  $('mlRegMetrics').textContent = `RMSE ${reg.rmse.toFixed(4)} · R² ${reg.r2.toFixed(4)}`;

  let clfRows = '';
  for (const [name, v] of Object.entries(m.clf_results)) {
    const tag = name === m.best_clf_name ? ' <span class="pill gold">SELECTED</span>' : '';
    clfRows += `<tr>
      <td><b>${name}</b>${tag}</td>
      <td class="num">${v.roc_auc.toFixed(4)} [${v.roc_auc_ci95[0].toFixed(3)}, ${v.roc_auc_ci95[1].toFixed(3)}]</td>
      <td class="num">${v.pr_auc.toFixed(4)}</td>
      <td class="num">${v.brier.toFixed(4)}</td>
      <td class="num">${v.f1_at_05.toFixed(4)}</td>
      <td class="num">${v.acc_at_05.toFixed(4)}</td>
    </tr>`;
  }
  let sliceRows = '';
  for (const [src, s] of Object.entries(m.slice_metrics || {})) {
    sliceRows += `<tr><td>${src}</td><td class="num">${s.count}</td><td class="num">${s.true_rate.toFixed(3)}</td><td class="num">${s.mean_pred.toFixed(3)}</td><td class="num">${s.roc_auc.toFixed(4)}</td><td class="num">${s.brier.toFixed(4)}</td></tr>`;
  }
  $('mlClfTable').innerHTML = `
    <table><thead><tr><th>Model</th><th>ROC-AUC (95% CI)</th><th>PR-AUC</th><th>Brier</th><th>F1 (@0.5)</th><th>Acc (@0.5)</th></tr></thead><tbody>${clfRows}</tbody></table>
    <div class="section-lbl" style="margin-top:16px;">Source Slice Metrics</div>
    <table><thead><tr><th>Source</th><th>Count</th><th>True Rate</th><th>Mean Pred</th><th>ROC-AUC</th><th>Brier</th></tr></thead><tbody>${sliceRows}</tbody></table>
  `;

  let regRows = '';
  for (const [name, v] of Object.entries(m.reg_results)) {
    const tag = name === m.best_reg_name ? ' <span class="pill gold">SELECTED</span>' : '';
    regRows += `<tr><td><b>${name}</b>${tag}</td><td class="num">${v.rmse.toFixed(4)}</td><td class="num">${v.mae.toFixed(4)}</td><td class="num">${v.r2.toFixed(4)}</td></tr>`;
  }
  $('mlRegTable').innerHTML = `
    <p class="mono muted-note" style="margin-bottom:10px;">Analytical τ*=${t.analytical_tau.toFixed(3)} | Empirical τ*=${t.empirical_tau.toFixed(2)} | CLEAR=${t.tau_clear.toFixed(3)}, MINE=${t.tau_mine.toFixed(3)}, FILE=${t.tau_file.toFixed(3)}</p>
    <table><thead><tr><th>Regressor</th><th>CV RMSE (cells)</th><th>CV MAE</th><th>CV R²</th></tr></thead><tbody>${regRows}</tbody></table>
  `;
}

/* ── Data & Maps: Manual Builder ── */
function setTool(tool) {
  TOOL = tool;
  for (const btn of $('toolSeg').children) {
    btn.classList.toggle('active', btn.dataset.tool === tool);
  }
}

function initBuilder() {
  if ($('bldBoard').children.length === 64) return;
  if (BUILD_MINES.size === 0 && !BUILD_FILE) randomizeBuilder(false);
  const board = $('bldBoard');
  board.innerHTML = '';
  for (let r = 8; r >= 1; r--) {
    for (let c = 1; c <= 8; c++) {
      const k = r + ',' + c;
      const div = document.createElement('div');
      div.className = 'cell builder';
      if (BLOCKED.has(k)) div.classList.add('blocked');
      if (k === '1,1') div.classList.add('mp');
      div.dataset.key = k;
      div.onclick = () => onBuilderClick(k);
      board.appendChild(div);
    }
  }
  refreshBuilder();
}

function onBuilderClick(k) {
  if (BLOCKED.has(k) && TOOL === 'mine') return;
  if (TOOL === 'mine') {
    if (BUILD_MINES.has(k)) BUILD_MINES.delete(k);
    else {
      if (BUILD_FILE === k) BUILD_FILE = null;
      if (BUILD_MINES.size >= 5) return;
      BUILD_MINES.add(k);
    }
  } else if (TOOL === 'file') {
    if (BUILD_FILE === k) BUILD_FILE = null;
    else {
      if (BUILD_MINES.has(k)) BUILD_MINES.delete(k);
      BUILD_FILE = k;
    }
  } else {
    BUILD_MINES.delete(k);
    if (BUILD_FILE === k) BUILD_FILE = null;
  }
  refreshBuilder();
}

function refreshBuilder() {
  const board = $('bldBoard');
  for (const div of board.children) {
    const k = div.dataset.key;
    div.classList.remove('mine', 'filecell');
    let txt = '';
    if (k === '1,1') txt = '<span class="pct" style="color:var(--gold)">MP</span>';
    if (BUILD_MINES.has(k)) { div.classList.add('mine'); txt = '<span class="icon">💣</span>'; }
    if (BUILD_FILE === k) { div.classList.add('filecell'); txt = '<span class="icon">📄</span>'; }
    div.innerHTML = txt;
    div.title = `(${k})`;
  }
  const n = BUILD_MINES.size;
  const minesOk = n >= 3 && n <= 5;
  const fileOk = BUILD_FILE !== null;
  const ready = minesOk && fileOk;
  $('bldStatusPills').innerHTML = `
    <span class="pill ${minesOk ? 'safe' : 'danger'}">Mines <b>${n}/3-5</b></span>
    <span class="pill ${fileOk ? 'gold' : 'danger'}">File <b>${fileOk ? '(' + BUILD_FILE + ')' : 'unset'}</b></span>
  `;
  $('btnRunBuilder').disabled = !ready;
}

function clearBuilder() {
  BUILD_MINES.clear();
  BUILD_FILE = null;
  if ($('bldBoard').children.length) refreshBuilder();
}

function randomizeBuilder(doRefresh = true) {
  BUILD_MINES.clear();
  BUILD_FILE = null;
  const cells = [];
  for (let r = 1; r <= 8; r++)
    for (let c = 1; c <= 8; c++)
      if (!BLOCKED.has(r + ',' + c)) cells.push(r + ',' + c);
  for (let i = cells.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [cells[i], cells[j]] = [cells[j], cells[i]];
  }
  const nm = 3 + Math.floor(Math.random() * 3);
  for (let i = 0; i < nm; i++) BUILD_MINES.add(cells[i]);
  BUILD_FILE = cells[nm];
  if (doRefresh && $('bldBoard').children.length) refreshBuilder();
}

async function runManualMap() {
  $('builderErr').textContent = '';
  const mines = [...BUILD_MINES].map(k => k.split(',').map(Number));
  const file = BUILD_FILE ? BUILD_FILE.split(',').map(Number) : null;
  const intel_mode = $('intelModeSelect').value;
  const res = await fetch('/api/manual_run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mines, file, intel_mode }),
  });
  const json = await res.json();
  if (!res.ok || json.error) { $('builderErr').textContent = json.error || 'Run failed'; return; }
  $('btnMapA').classList.remove('active');
  $('btnMapB').classList.remove('active');
  $('btnRandom').classList.remove('active');
  applyMissionData(json, intel_mode === 'matched' ? 'synthetic matched' : 'map_A fallback');
  switchTab('mission');
}

/* ── Saved Map Library ── */
function openSaveModal() {
  if (BUILD_MINES.size < 3 || BUILD_MINES.size > 5 || !BUILD_FILE) {
    $('builderErr').textContent = 'Place 3–5 mines and 1 file before saving.';
    return;
  }
  $('builderErr').textContent = '';
  $('saveModalErr').textContent = '';
  $('saveModal').classList.remove('hidden');
  $('saveMapName').focus();
}
function closeSaveModal() { $('saveModal').classList.add('hidden'); }
async function confirmSaveMap() {
  const name = $('saveMapName').value.trim();
  if (!name) { $('saveModalErr').textContent = 'Enter a map name.'; return; }
  const res = await fetch('/api/save_map', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      name,
      mines: [...BUILD_MINES].map(k => k.split(',').map(Number)),
      file: BUILD_FILE.split(',').map(Number),
    }),
  });
  const json = await res.json();
  if (!res.ok || json.error) { $('saveModalErr').textContent = json.error || 'Save failed'; return; }
  $('saveMapName').value = '';
  closeSaveModal();
  refreshMapLibrary();
}

async function refreshMapLibrary() {
  SAVED_MAPS = await (await fetch('/api/list_maps')).json();
  const box = $('mapLibrary');
  if (!SAVED_MAPS.length) {
    box.innerHTML = '<div class="muted-note">No saved maps yet. Build a map on the left and click Save Map.</div>';
    return;
  }
  box.innerHTML = SAVED_MAPS.map((m, idx) => {
    const ms = new Set(m.mines.map(x => x[0] + ',' + x[1]));
    const fk = m.file[0] + ',' + m.file[1];
    let cells = '';
    for (let r = 8; r >= 1; r--)
      for (let c = 1; c <= 8; c++) {
        const k = r + ',' + c;
        cells += `<div class="mini-c ${ms.has(k) ? 'm' : (k === fk ? 'f' : '')}"></div>`;
      }
    const safeName = String(m.name).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    return `<div class="map-item">
      <div class="map-item-name">${safeName}</div>
      <div class="mini-grid">${cells}</div>
      <div class="mono muted-note" style="font-size:10.5px;margin-bottom:8px;">${m.mines.length}M · F(${fk})</div>
      <div class="btn-group" style="justify-content:center;">
        <button class="btn" onclick="loadSaved(${idx})">Load</button>
        <button class="btn btn-primary" onclick="runSaved(${idx})">Run</button>
        <button class="btn btn-danger" onclick="deleteSaved(${idx})">×</button>
      </div>
    </div>`;
  }).join('');
}

function loadSaved(idx) {
  const m = SAVED_MAPS[idx]; if (!m) return;
  BUILD_MINES.clear();
  for (const p of m.mines) BUILD_MINES.add(p[0] + ',' + p[1]);
  BUILD_FILE = m.file[0] + ',' + m.file[1];
  refreshBuilder();
}

async function runSaved(idx) {
  const m = SAVED_MAPS[idx]; if (!m) return;
  loadSaved(idx);
  await runManualMap();
}

async function deleteSaved(idx) {
  const m = SAVED_MAPS[idx]; if (!m) return;
  await fetch('/api/delete_map', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name: m.name }),
  });
  refreshMapLibrary();
}

/* ── JSON Import/Export & Uploads ── */
function exportBuilderToJson() {
  $('jsonErr').textContent = '';
  $('jsonEditor').value = JSON.stringify({
    mines: [...BUILD_MINES].map(k => k.split(',').map(Number)),
    file: BUILD_FILE ? BUILD_FILE.split(',').map(Number) : null,
  }, null, 2);
}
function importJsonToBuilder() {
  $('jsonErr').textContent = '';
  try {
    const obj = JSON.parse($('jsonEditor').value);
    if (!Array.isArray(obj.mines) || !Array.isArray(obj.file)) throw new Error("Requires 'mines' and 'file'");
    BUILD_MINES.clear();
    for (const m of obj.mines) {
      const k = m[0] + ',' + m[1];
      if (!BLOCKED.has(k)) BUILD_MINES.add(k);
    }
    BUILD_FILE = obj.file[0] + ',' + obj.file[1];
    initBuilder();
    refreshBuilder();
  } catch (e) { $('jsonErr').textContent = 'Invalid JSON: ' + e.message; }
}
function copyJsonEditor() {
  exportBuilderToJson();
  $('jsonEditor').select();
  document.execCommand('copy');
}

async function submitUpload() {
  $('uploadErr').textContent = '';
  const fd = new FormData();
  fd.append('base_map', $('uploadBaseMap').value);
  [['map_json','upMapJson'],['intel_live','upIntelLive'],['sigint_pings','upSigint'],['listening_posts','upPosts']].forEach(([k, id]) => {
    const f = $(id).files[0];
    if (f) fd.append(k, f);
  });
  const res = await fetch('/api/upload_run', { method: 'POST', body: fd });
  const json = await res.json();
  if (!res.ok || json.error) { $('uploadErr').textContent = json.error || 'Upload failed'; return; }
  $('btnMapA').classList.remove('active');
  $('btnMapB').classList.remove('active');
  $('btnRandom').classList.remove('active');
  applyMissionData(json, 'uploaded CSVs');
  switchTab('mission');
}

/* ── Boot ── */
initAxes('simRowAxis', 'simColAxis');
initAxes('bldRowAxis', 'bldColAxis');
runPractice('map_A');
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
    mines_list = [list(x) for x in picked[:n_mines]]
    file_list = list(picked[-1])
    payload = {
        "size": 8,
        "mp": [1, 1],
        "mines": mines_list,
        "file": file_list,
        "actions": 100,
    }
    intel_b, sig_b, lp_b = generate_synthetic_intel_for_map(mines_list, file_list)
    out = run_uploaded_mission(
        base_map="map_A",
        map_json_bytes=json.dumps(payload).encode("utf-8"),
        intel_live_bytes=intel_b,
        sigint_pings_bytes=sig_b,
        listening_posts_bytes=lp_b,
    )
    out["summary"]["map"] = "random_custom"
    return jsonify(out)


@app.route("/api/manual_run", methods=["POST"])
def api_manual_run():
    """Run agent on a user-designed manual grid configuration."""
    try:
        body = request.get_json(force=True)
        mines = body.get("mines", [])
        file_pos = body.get("file")
        intel_mode = body.get("intel_mode", "matched")
        if not mines or not file_pos:
            return jsonify({"error": "Must provide 'mines' and 'file'."}), 400
        if len(mines) < 3 or len(mines) > 5:
            return jsonify({"error": f"Need 3–5 mines, got {len(mines)}."}), 400
        file_tuple = tuple(file_pos)
        for m in mines:
            if tuple(m) == file_tuple:
                return jsonify({"error": "Mine and file cannot share a cell."}), 400
            if tuple(m) in ((1, 1), (1, 2), (2, 1)):
                return jsonify({"error": f"Cell {m} is always mine-free."}), 400
        payload = {
            "size": 8,
            "mp": [1, 1],
            "mines": [list(m) for m in mines],
            "file": list(file_pos),
            "actions": 100,
        }
        if intel_mode == "noisy":
            result = run_uploaded_mission(
                base_map="map_A",
                map_json_bytes=json.dumps(payload).encode("utf-8"),
            )
        else:
            intel_b, sig_b, lp_b = generate_synthetic_intel_for_map(mines, file_pos)
            result = run_uploaded_mission(
                base_map="map_A",
                map_json_bytes=json.dumps(payload).encode("utf-8"),
                intel_live_bytes=intel_b,
                sigint_pings_bytes=sig_b,
                listening_posts_bytes=lp_b,
            )
        result["summary"]["map"] = "manual_custom"
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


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


@app.route("/api/save_map", methods=["POST"])
def api_save_map():
    """Save a custom map configuration to disk."""
    try:
        body = request.get_json(force=True)
        name = body.get("name", "").strip()
        mines = body.get("mines", [])
        file_pos = body.get("file")
        if not name:
            return jsonify({"error": "Map name is required."}), 400
        if not mines or not file_pos:
            return jsonify({"error": "mines and file are required."}), 400

        os.makedirs(CUSTOM_MAPS_DIR, exist_ok=True)
        safe_name = "".join(c if c.isalnum() or c in (" ", "-", "_") else "_" for c in name)[:60]
        fname = safe_name.replace(" ", "_") + ".json"
        path = os.path.join(CUSTOM_MAPS_DIR, fname)

        with open(path, "w", encoding="utf-8") as f:
            json.dump({"name": name, "mines": mines, "file": file_pos}, f, indent=2)
        return jsonify({"ok": True, "saved_as": fname})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/list_maps")
def api_list_maps():
    """List all saved custom maps."""
    if not os.path.isdir(CUSTOM_MAPS_DIR):
        return jsonify([])
    maps = []
    for fname in sorted(os.listdir(CUSTOM_MAPS_DIR)):
        if fname.endswith(".json"):
            try:
                with open(os.path.join(CUSTOM_MAPS_DIR, fname), encoding="utf-8") as f:
                    maps.append(json.load(f))
            except Exception:
                pass
    return jsonify(maps)


@app.route("/api/delete_map", methods=["POST"])
def api_delete_map():
    """Delete a saved custom map by name."""
    try:
        body = request.get_json(force=True)
        name = body.get("name", "").strip()
        if not name or not os.path.isdir(CUSTOM_MAPS_DIR):
            return jsonify({"error": "Map not found."}), 404
        for fname in os.listdir(CUSTOM_MAPS_DIR):
            if fname.endswith(".json"):
                path = os.path.join(CUSTOM_MAPS_DIR, fname)
                try:
                    with open(path, encoding="utf-8") as f:
                        data = json.load(f)
                    if data.get("name") == name:
                        os.remove(path)
                        return jsonify({"ok": True})
                except Exception:
                    pass
        return jsonify({"error": "Map not found."}), 404
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/ml_summary")
def api_ml_summary():
    return jsonify(get_ml_summary())


@app.route("/api/dark_plot/<plot_name>")
def serve_dark_plot(plot_name: str):
    try:
        png_bytes = render_dark_ml_plot(plot_name)
        return Response(png_bytes, mimetype="image/png")
    except Exception as exc:
        return jsonify({"error": str(exc)}), 404


@app.route("/plots/<path:filename>")
def serve_plot(filename: str):
    return send_from_directory(os.path.join(ROOT_DIR, "ml", "plots"), filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8765, debug=False, use_reloader=False)
