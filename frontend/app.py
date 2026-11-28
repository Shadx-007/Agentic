"""
Real-Time Dark Tactical Verification UI for Operation DEAD DROP (`frontend/app.py`).

Every KPI card, ROC curve, confusion matrix, threshold sweep, regression scatter,
spatial fusion map, and intel report badge computes dynamically from the active
datasets and current mission step with zero static PNGs or hardcoded metrics.

Run: .venv\\Scripts\\python.exe -m frontend.app
URL: http://127.0.0.1:8765
"""

from __future__ import annotations

import json
import os
import random
import sys
from flask import Flask, jsonify, request

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

CUSTOM_MAPS_DIR = os.path.join(ROOT_DIR, "custom_maps")

from frontend.components import (
    generate_synthetic_intel_for_map,
    get_ml_summary,
    run_practice_map,
    run_uploaded_mission,
    set_active_datasets,
)

app = Flask(__name__)


HTML_UI = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Operation DEAD DROP — Real-Time Tactical Command</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    :root {
      --bg: #000000;
      --bg-elevated: #050608;
      --card: rgba(12, 14, 19, 0.66);
      --card-2: rgba(18, 21, 28, 0.56);
      --card-solid: #0A0C10;
      --border: rgba(255, 255, 255, 0.085);
      --border-hi: rgba(255, 255, 255, 0.16);
      --rim: inset 0 1px 0 rgba(255, 255, 255, 0.07);
      --shadow: 0 14px 40px rgba(0, 0, 0, 0.72);
      --blur: blur(22px) saturate(165%);
      --gold: #E5B84B;
      --safe: #22C55E;
      --danger: #EF4444;
      --info: #38BDF8;
      --purple: #A78BFA;
      --text: #F8FAFC;
      --muted: #94A3B8;
      --dim: #64748B;
      --r: 14px;
      --rs: 9px;
      --sans: 'Inter', system-ui, -apple-system, sans-serif;
      --mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Consolas, monospace;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    html { color-scheme: dark; }
    body {
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      font-size: 13.5px;
      line-height: 1.5;
      min-height: 100vh;
      position: relative;
      overflow-x: hidden;
      -webkit-font-smoothing: antialiased;
    }
    /* Subtle ambient depth behind frosted black glass */
    body::before {
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      z-index: -2;
      background:
        radial-gradient(900px 520px at 12% -6%, rgba(229, 184, 75, 0.08), transparent 60%),
        radial-gradient(780px 520px at 88% 8%, rgba(56, 189, 248, 0.07), transparent 62%),
        radial-gradient(640px 440px at 50% 96%, rgba(34, 197, 94, 0.045), transparent 65%);
    }
    /* Micro tactical dot matrix */
    body::after {
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      z-index: -1;
      background-image: radial-gradient(rgba(255, 255, 255, 0.045) 1px, transparent 1px);
      background-size: 24px 24px;
      mask-image: radial-gradient(ellipse at 50% 35%, black 35%, transparent 90%);
    }
    .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }

    /* Global subtle scrollbar */
    ::-webkit-scrollbar { width: 7px; height: 7px; }
    ::-webkit-scrollbar-track { background: #040507; }
    ::-webkit-scrollbar-thumb { background: rgba(255, 255, 255, 0.12); border-radius: 999px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(255, 255, 255, 0.24); }

    .shell {
      max-width: 1400px;
      margin: 0 auto;
      padding: 20px 24px 48px;
      position: relative;
      z-index: 1;
    }

    /* ── Glass Surface Mixin Pattern ── */
    .topbar, .card, .toolbar, .kpi, .chart-card, details.expander, .modal-box {
      background: linear-gradient(165deg, rgba(20, 23, 31, 0.68), rgba(7, 8, 12, 0.78));
      backdrop-filter: var(--blur);
      -webkit-backdrop-filter: var(--blur);
      border: 1px solid var(--border);
      box-shadow: var(--rim), var(--shadow);
    }

    /* ── Header ── */
    .topbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      padding: 14px 20px;
      border-radius: var(--r);
      margin-bottom: 16px;
      position: sticky;
      top: 12px;
      z-index: 40;
    }
    .brand { display: flex; align-items: center; gap: 11px; }
    .brand-mark {
      width: 10px; height: 10px; border-radius: 3px;
      background: var(--gold);
      box-shadow: 0 0 14px rgba(229, 184, 75, 0.75), 0 0 0 3px rgba(229, 184, 75, 0.14);
    }
    .brand h1 {
      font-size: 15px; font-weight: 700; letter-spacing: 1.1px;
      text-transform: uppercase;
      background: linear-gradient(90deg, #FFFFFF 0%, #CBD5E1 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }
    .header-pills { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }

    .pill {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 4px 11px; border-radius: 999px;
      font-size: 11px; font-weight: 600; letter-spacing: 0.2px;
      border: 1px solid var(--border);
      background: rgba(255, 255, 255, 0.035);
      backdrop-filter: blur(10px);
      color: var(--muted);
    }
    .pill b { color: var(--text); font-family: var(--mono); font-weight: 600; }
    .pill.gold { border-color: rgba(229,184,75,.38); color: var(--gold); background: rgba(229,184,75,.10); }
    .pill.safe { border-color: rgba(34,197,94,.38); color: var(--safe); background: rgba(34,197,94,.10); }
    .pill.danger { border-color: rgba(239,68,68,.40); color: var(--danger); background: rgba(239,68,68,.10); }
    .pill.info { border-color: rgba(56,189,248,.38); color: var(--info); background: rgba(56,189,248,.10); }

    /* ── Glass Pill Navigation Tabs ── */
    .nav-tabs {
      display: inline-flex;
      gap: 4px;
      padding: 4px;
      background: rgba(12, 14, 19, 0.72);
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      border: 1px solid var(--border);
      border-radius: 12px;
      box-shadow: var(--rim);
      margin-bottom: 18px;
    }
    .nav-tab {
      background: transparent;
      border: 1px solid transparent;
      color: var(--muted);
      padding: 8px 18px;
      border-radius: 8px;
      font-size: 12.5px;
      font-weight: 600;
      letter-spacing: 0.2px;
      cursor: pointer;
      transition: all 0.16s ease;
    }
    .nav-tab:hover { color: var(--text); background: rgba(255, 255, 255, 0.04); }
    .nav-tab.active {
      color: var(--gold);
      background: linear-gradient(180deg, rgba(229, 184, 75, 0.16), rgba(229, 184, 75, 0.06));
      border-color: rgba(229, 184, 75, 0.35);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08), 0 4px 14px rgba(0, 0, 0, 0.45);
    }

    /* ── Cards & Toolbars ── */
    .card {
      border-radius: var(--r);
      padding: 18px;
      margin-bottom: 14px;
      transition: border-color .18s ease;
    }
    .card:hover { border-color: rgba(255, 255, 255, 0.12); }
    .card-hd {
      display: flex; align-items: center; justify-content: space-between;
      gap: 10px; margin-bottom: 14px; flex-wrap: wrap;
    }
    .card-title {
      font-size: 11.5px; font-weight: 700; text-transform: uppercase;
      letter-spacing: 0.9px; color: var(--muted);
    }

    .toolbar {
      display: flex; align-items: center; justify-content: space-between;
      gap: 12px; flex-wrap: wrap;
      padding: 11px 16px;
      border-radius: var(--r); margin-bottom: 14px;
    }
    .btn-group { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
    .btn {
      background: rgba(255, 255, 255, 0.04);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: var(--rs);
      padding: 6px 13px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      font-family: var(--sans);
      display: inline-flex; align-items: center; gap: 5px;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
      transition: all 0.15s ease;
    }
    .btn:hover:not(:disabled) {
      border-color: var(--border-hi);
      background: rgba(255, 255, 255, 0.08);
      transform: translateY(-0.5px);
    }
    .btn:active:not(:disabled) { transform: translateY(0); }
    .btn.active {
      border-color: rgba(229, 184, 75, 0.5);
      color: var(--gold);
      background: rgba(229, 184, 75, 0.12);
      box-shadow: 0 0 16px rgba(229, 184, 75, 0.12), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }
    .btn-primary {
      background: linear-gradient(180deg, #F0C65B 0%, #D9A736 100%);
      color: #040507;
      border-color: rgba(255, 224, 130, 0.65);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.4), 0 4px 16px rgba(229, 184, 75, 0.22);
    }
    .btn-primary:hover:not(:disabled) {
      filter: brightness(1.07);
      background: linear-gradient(180deg, #F4CE6A 0%, #E2B03E 100%);
      border-color: var(--gold);
    }
    .btn-safe { border-color: rgba(34,197,94,.42); color: var(--safe); background: rgba(34,197,94,.10); }
    .btn-safe:hover:not(:disabled) { background: rgba(34,197,94,.18); border-color: rgba(34,197,94,.65); }
    .btn-danger { border-color: rgba(239,68,68,.42); color: var(--danger); background: rgba(239,68,68,.10); }
    .btn-danger:hover:not(:disabled) { background: rgba(239,68,68,.18); border-color: rgba(239,68,68,.65); }
    .btn:disabled { opacity: 0.35; cursor: not-allowed; }

    select, input[type="text"] {
      background: rgba(4, 5, 8, 0.72);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: var(--rs);
      padding: 6px 10px;
      font-size: 12px;
      font-family: var(--sans);
      transition: border-color .15s, box-shadow .15s;
    }
    select:focus, input[type="text"]:focus, textarea:focus {
      outline: none;
      border-color: rgba(229, 184, 75, 0.65);
      box-shadow: 0 0 0 3px rgba(229, 184, 75, 0.12);
    }

    .seg {
      display: inline-flex;
      background: rgba(4, 5, 8, 0.75);
      border: 1px solid var(--border);
      border-radius: var(--rs);
      padding: 3px;
      gap: 2px;
    }
    .seg button {
      background: transparent; border: 1px solid transparent; color: var(--muted);
      padding: 5px 11px; border-radius: 6px; font-size: 11.5px; font-weight: 600; cursor: pointer;
      transition: all 0.14s ease;
    }
    .seg button:hover { color: var(--text); }
    .seg button.active {
      background: rgba(255, 255, 255, 0.08);
      color: var(--gold);
      border-color: rgba(255, 255, 255, 0.12);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }

    /* ── KPI Grid (Max 4 per row) ── */
    .kpi-grid {
      display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px; margin-bottom: 14px;
    }
    @media (max-width: 820px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
    .kpi {
      border-radius: var(--r);
      padding: 14px 16px;
      position: relative;
      overflow: hidden;
      transition: border-color .18s ease, transform .15s ease;
    }
    .kpi::before {
      content: "";
      position: absolute;
      top: 0; left: 14px; right: 14px; height: 1px;
      background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.16), transparent);
    }
    .kpi:hover { border-color: var(--border-hi); transform: translateY(-1px); }
    .kpi-label { font-size: 10.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.85px; color: var(--muted); }
    .kpi-val { font-family: var(--mono); font-size: 19px; font-weight: 700; margin-top: 5px; color: var(--text); font-variant-numeric: tabular-nums; }
    .kpi-sub { font-size: 11px; color: var(--dim); margin-top: 3px; font-family: var(--mono); }

    /* ── 2-Col Grids ── */
    .grid-2 { display: grid; grid-template-columns: 1.05fr 1fr; gap: 14px; align-items: start; }
    .grid-charts { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; margin-bottom: 14px; }
    @media (max-width: 980px) { .grid-2, .grid-charts { grid-template-columns: 1fr; } }

    /* ── 8x8 Tactical Grid ── */
    .board-outer { display: flex; flex-direction: column; align-items: center; }
    .board-with-rows {
      display: grid; grid-template-columns: 20px 1fr; gap: 6px;
      align-items: center; width: 100%; max-width: 460px;
    }
    .row-axis {
      display: grid; grid-template-rows: repeat(8, 1fr); gap: 5px; height: 100%;
      font-family: var(--mono); font-size: 10.5px; color: var(--dim); text-align: right;
    }
    .row-axis span { display: flex; align-items: center; justify-content: flex-end; }
    .col-axis {
      display: grid; grid-template-columns: repeat(8, 1fr); gap: 5px;
      width: 100%; max-width: 460px; padding-left: 26px; margin-top: 6px;
      font-family: var(--mono); font-size: 10.5px; color: var(--dim); text-align: center;
    }
    .board { display: grid; grid-template-columns: repeat(8, minmax(0, 1fr)); gap: 5px; width: 100%; }
    .cell {
      aspect-ratio: 1;
      border-radius: var(--rs);
      border: 1px solid rgba(255, 255, 255, 0.07);
      background: rgba(255, 255, 255, 0.025);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
      display: flex; align-items: center; justify-content: center;
      font-family: var(--mono); font-size: 12px; font-weight: 600;
      user-select: none; transition: border-color .14s, background .14s, transform .12s, box-shadow .14s;
    }
    .cell.safe {
      background: rgba(34,197,94,.11);
      border-color: rgba(34,197,94,.34);
      color: var(--safe);
    }
    .cell.visited {
      background: rgba(56,189,248,.14);
      border-color: rgba(56,189,248,.42);
      color: var(--info);
      box-shadow: inset 0 0 12px rgba(56,189,248,.08);
    }
    .cell.mine {
      background: rgba(239,68,68,.18);
      border-color: rgba(239,68,68,.55);
      color: var(--danger);
      box-shadow: inset 0 0 14px rgba(239,68,68,.12);
    }
    .cell.filecell {
      background: rgba(229,184,75,.18);
      border-color: rgba(229,184,75,.65);
      color: var(--gold);
      box-shadow: inset 0 0 14px rgba(229,184,75,.14);
    }
    .cell.mp { border-style: dashed; border-color: rgba(229,184,75,.48); }
    .cell.agent {
      outline: 2px solid var(--gold);
      outline-offset: -1px;
      background: rgba(229,184,75,.24);
      color: var(--gold);
      box-shadow: 0 0 16px rgba(229,184,75,.35);
      z-index: 2;
    }
    .cell .pct { font-size: 10.5px; font-weight: 600; letter-spacing: -0.3px; }
    .cell .icon { font-size: 15px; line-height: 1; }
    .cell.builder { cursor: pointer; }
    .cell.builder:hover {
      border-color: var(--gold);
      background: rgba(229, 184, 75, 0.08);
      transform: scale(1.04);
    }
    .cell.builder.blocked { opacity: 0.30; cursor: not-allowed; }
    .cell.builder.blocked:hover { border-color: rgba(255, 255, 255, 0.07); background: rgba(255, 255, 255, 0.025); transform: none; }

    .legend {
      margin-top: 12px; font-size: 11px; color: var(--muted);
      display: flex; gap: 14px; flex-wrap: wrap; justify-content: center; font-family: var(--mono);
      padding: 6px 14px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.025);
      border: 1px solid rgba(255, 255, 255, 0.06);
    }
    .legend span { display: inline-flex; align-items: center; gap: 5px; }
    .dot { width: 8px; height: 8px; border-radius: 2px; display: inline-block; }

    .scrubber { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
    .scrubber input[type="range"] { width: 155px; accent-color: var(--gold); cursor: pointer; }

    /* ── Assessment Panel ── */
    .section-row { padding: 11px 0; border-bottom: 1px solid rgba(255, 255, 255, 0.06); }
    .section-row:last-child { border-bottom: none; padding-bottom: 0; }
    .section-lbl { font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.75px; color: var(--muted); margin-bottom: 7px; }
    .chips { display: flex; flex-wrap: wrap; gap: 6px; }
    .chip {
      font-family: var(--mono); font-size: 11px; font-weight: 600; padding: 3px 9px;
      border-radius: 6px; border: 1px solid var(--border);
      background: rgba(255, 255, 255, 0.03); color: var(--text);
    }
    .chip.danger { border-color: rgba(239,68,68,.42); color: var(--danger); background: rgba(239,68,68,.10); }
    .chip.gold { border-color: rgba(229,184,75,.42); color: var(--gold); background: rgba(229,184,75,.10); }
    .chip.info { border-color: rgba(56,189,248,.42); color: var(--info); background: rgba(56,189,248,.10); }
    .chip.safe { border-color: rgba(34,197,94,.42); color: var(--safe); background: rgba(34,197,94,.10); }

    .bar-meter {
      height: 7px;
      background: rgba(0, 0, 0, 0.55);
      border: 1px solid rgba(255, 255, 255, 0.07);
      border-radius: 999px;
      overflow: hidden;
      margin-top: 5px;
    }
    .bar-fill { height: 100%; transition: width .25s ease; box-shadow: 0 0 10px currentColor; }

    /* ── Interactive SVG Chart Cards ── */
    .chart-card {
      border-radius: var(--r); padding: 16px; position: relative;
    }
    .chart-svg { width: 100%; height: auto; display: block; border-radius: 8px; }
    .cm-grid {
      display: grid; grid-template-columns: 70px 1fr 1fr; gap: 7px;
      align-items: center; margin: 10px 0;
    }
    .cm-cell {
      border-radius: var(--rs); border: 1px solid var(--border);
      padding: 15px 8px; text-align: center; font-family: var(--mono);
      backdrop-filter: blur(8px);
    }
    .cm-num { font-size: 20px; font-weight: 700; }
    .cm-lbl { font-size: 10px; color: var(--muted); text-transform: uppercase; margin-top: 2px; }
    .tau-slider-row {
      display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
      padding: 9px 13px;
      background: rgba(0, 0, 0, 0.45);
      border: 1px solid var(--border);
      border-radius: var(--rs); margin-bottom: 10px;
    }
    .tau-slider-row input[type="range"] { flex: 1; min-width: 140px; accent-color: var(--gold); cursor: pointer; }

    /* ── Expanders ── */
    details.expander {
      border-radius: var(--r); margin-bottom: 12px; overflow: hidden;
    }
    details.expander > summary {
      padding: 13px 18px; cursor: pointer; font-size: 12.5px; font-weight: 600;
      color: var(--text); list-style: none; display: flex; align-items: center; justify-content: space-between;
      transition: background .15s;
    }
    details.expander > summary:hover { background: rgba(255, 255, 255, 0.025); }
    details.expander > summary::-webkit-details-marker { display: none; }
    details.expander > summary::after { content: "▸"; color: var(--muted); font-family: var(--mono); }
    details.expander[open] > summary { border-bottom: 1px solid rgba(255, 255, 255, 0.07); color: var(--gold); }
    details.expander[open] > summary::after { content: "▾"; color: var(--gold); }
    .exp-body { padding: 14px 18px; }

    /* ── Tables & Logs ── */
    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th, td { padding: 9px 10px; border-bottom: 1px solid rgba(255, 255, 255, 0.06); text-align: left; }
    th { font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.7px; color: var(--muted); }
    tbody tr { transition: background .12s; }
    tbody tr:hover { background: rgba(255, 255, 255, 0.025); }
    td.num { font-family: var(--mono); }
    pre.trace {
      background: rgba(0, 0, 0, 0.68);
      border: 1px solid rgba(255, 255, 255, 0.07);
      border-radius: var(--rs);
      padding: 13px; font-family: var(--mono); font-size: 11px; line-height: 1.55;
      color: #CBD5E1; max-height: 360px; overflow: auto;
    }

    /* ── Saved Maps Library (Infinite) ── */
    .lib-header { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .lib-search {
      flex: 1; min-width: 140px;
      background: rgba(0, 0, 0, 0.55); color: var(--text); border: 1px solid var(--border);
      border-radius: var(--rs); padding: 7px 11px; font-size: 12px; font-family: var(--sans);
    }
    .lib-search:focus { outline: none; border-color: var(--gold); box-shadow: 0 0 0 3px rgba(229, 184, 75, 0.12); }
    .lib-search::placeholder { color: var(--dim); }
    .lib-sort {
      background: rgba(0, 0, 0, 0.55); color: var(--text); border: 1px solid var(--border);
      border-radius: var(--rs); padding: 7px 10px; font-size: 11.5px; font-family: var(--sans);
    }
    .lib-count {
      display: inline-flex; align-items: center; justify-content: center;
      min-width: 24px; height: 22px; border-radius: 999px;
      background: rgba(229,184,75,.14); border: 1px solid rgba(229,184,75,.4);
      font-family: var(--mono); font-size: 11px; font-weight: 700; color: var(--gold); padding: 0 8px;
    }
    .lib-scroll {
      max-height: 520px; overflow-y: auto; overflow-x: hidden;
      padding-right: 4px; margin-top: 12px;
    }
    .map-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(158px, 1fr)); gap: 10px; }
    .map-item {
      background: rgba(255, 255, 255, 0.03);
      backdrop-filter: blur(10px);
      border: 1px solid var(--border);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
      border-radius: var(--rs);
      padding: 11px; text-align: center;
      transition: border-color .16s, transform .14s, background .16s;
    }
    .map-item:hover {
      border-color: rgba(229,184,75,.48);
      background: rgba(255, 255, 255, 0.05);
      transform: translateY(-2px);
    }
    .map-item-name {
      font-weight: 600; font-size: 12px; margin-bottom: 7px;
      white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
      cursor: pointer;
    }
    .map-item-name:hover { color: var(--gold); text-decoration: underline; }
    .mini-grid { display: grid; grid-template-columns: repeat(8, 1fr); gap: 1.5px; width: 64px; height: 64px; margin: 0 auto 7px; }
    .mini-c { background: rgba(255, 255, 255, 0.05); border-radius: 1px; }
    .mini-c.m { background: var(--danger); box-shadow: 0 0 4px rgba(239,68,68,0.4); }
    .mini-c.f { background: var(--gold); box-shadow: 0 0 4px rgba(229,184,75,0.4); }
    .map-actions { display: flex; gap: 4px; justify-content: center; flex-wrap: wrap; }
    .map-actions .btn { padding: 4px 8px; font-size: 11px; }
    .lib-empty {
      display: flex; flex-direction: column; align-items: center; justify-content: center;
      padding: 36px 16px; color: var(--dim); text-align: center; gap: 8px;
      grid-column: 1 / -1;
    }
    .lib-empty-icon { font-size: 32px; opacity: 0.55; }

    /* ── Upload & JSON ── */
    .upload-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; margin-bottom: 12px; }
    .upload-box {
      background: rgba(0, 0, 0, 0.48);
      border: 1px dashed rgba(255, 255, 255, 0.14);
      border-radius: var(--rs); padding: 11px 13px;
      transition: border-color .15s;
    }
    .upload-box:hover { border-color: rgba(56, 189, 248, 0.45); }
    .upload-box label { display: block; font-size: 11.5px; font-weight: 600; color: var(--info); margin-bottom: 6px; font-family: var(--mono); }
    .upload-box input { width: 100%; font-size: 11px; color: var(--muted); }
    textarea.json-edit {
      width: 100%; min-height: 110px;
      background: rgba(0, 0, 0, 0.65); color: var(--text);
      border: 1px solid var(--border); border-radius: var(--rs); padding: 11px;
      font-family: var(--mono); font-size: 11.5px; resize: vertical;
    }

    /* ── Modal & Helpers ── */
    .modal-backdrop {
      position: fixed; inset: 0;
      background: rgba(0, 0, 0, 0.76);
      backdrop-filter: blur(8px);
      -webkit-backdrop-filter: blur(8px);
      display: flex; align-items: center; justify-content: center; z-index: 100;
    }
    .modal-box {
      width: 370px; max-width: 92vw;
      border-radius: var(--r); padding: 20px;
      border-color: rgba(255, 255, 255, 0.14);
    }
    .hidden { display: none !important; }
    .err { color: var(--danger); font-size: 12px; margin-top: 6px; }
    .ok-msg { color: var(--safe); font-size: 12px; margin-top: 6px; }
    .muted-note { color: var(--muted); font-size: 12px; }
    .tooltip-box {
      position: fixed; pointer-events: none; z-index: 200;
      background: rgba(6, 7, 10, 0.90);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(229, 184, 75, 0.65); border-radius: 8px;
      padding: 6px 10px; font-family: var(--mono); font-size: 11px; color: var(--text);
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.7);
    }
  </style>
</head>
<body>
<div class="shell">

  <!-- Compact Header -->
  <header class="topbar">
    <div class="brand">
      <span class="brand-mark"></span>
      <h1>Operation DEAD DROP</h1>
    </div>
    <div class="header-pills">
      <span class="pill gold">MAP <b id="hdrMap">map_A</b></span>
      <span class="pill info">DATA <b id="hdrDataset">default</b></span>
      <span class="pill">HASH <b id="hdrHash">—</b></span>
      <span class="pill" id="hdrOutcome">STATUS <b>READY</b></span>
    </div>
  </header>

  <!-- Tabs -->
  <nav class="nav-tabs">
    <button class="nav-tab active" id="tabBtnMission" onclick="switchTab('mission')">Mission Control</button>
    <button class="nav-tab" id="tabBtnMl" onclick="switchTab('ml')">ML &amp; Intel</button>
    <button class="nav-tab" id="tabBtnData" onclick="switchTab('data')">Data &amp; Maps</button>
  </nav>

  <!-- ═══════════════ TAB 1: MISSION CONTROL ═══════════════ -->
  <section id="tabMission">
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
        <select id="playSpeed" onchange="updatePlaySpeed()" title="Playback speed">
          <option value="600">0.5x</option>
          <option value="300" selected>1x</option>
          <option value="150">2x</option>
          <option value="75">4x</option>
        </select>
        <input type="range" id="stepSlider" min="0" max="0" value="0" oninput="goStep(+this.value)" />
        <span class="mono muted-note" id="stepReadout">0 / 0</span>
      </div>
    </div>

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

    <div class="grid-2">
      <!-- 8x8 Tactical Grid -->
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

      <!-- Tactical Assessment -->
      <div class="card">
        <div class="card-hd">
          <span class="card-title">Real-Time Agent Assessment</span>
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
          <div class="section-lbl">Active Spatial ML Summary</div>
          <div class="mono muted-note" id="spatialSummary" style="font-size:11.5px;">—</div>
        </div>
      </div>
    </div>

    <details class="expander" open>
      <summary>Live Pre-Mission Intel Reports (<span class="mono" id="intelCountsSummary">0</span>)</summary>
      <div class="exp-body" style="overflow-x:auto;">
        <table>
          <thead><tr><th>ID</th><th>Cell</th><th>Claim</th><th>Source</th><th>P(Acc)</th><th>Live Sensor Status</th></tr></thead>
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
        <div class="kpi-label">Winning Classifier</div>
        <div class="kpi-val" id="mlBestClf">—</div>
        <div class="kpi-sub" id="mlBestAuc">ROC-AUC —</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Cost-Optimal τ*</div>
        <div class="kpi-val" id="mlTau">—</div>
        <div class="kpi-sub" id="mlCostSave">Cost —</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Calibration Regressor</div>
        <div class="kpi-val" id="mlBestReg">—</div>
        <div class="kpi-sub" id="mlRegMetrics">RMSE —</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Active Dataset Size</div>
        <div class="kpi-val" id="mlRowCount">N = —</div>
        <div class="kpi-sub" id="mlDatasetNames">—</div>
      </div>
    </div>

    <!-- Interactive Row 1: ROC Curves + Live Threshold Confusion Matrix -->
    <div class="grid-charts">
      <div class="chart-card">
        <div class="card-hd">
          <span class="card-title">Live 5-Fold OOF ROC Curves</span>
          <span class="pill gold" id="rocWinnerPill">—</span>
        </div>
        <svg id="svgRoc" class="chart-svg" viewBox="0 0 520 300"></svg>
      </div>

      <div class="chart-card">
        <div class="card-hd">
          <span class="card-title">Live Confusion Matrix &amp; Threshold (τ)</span>
          <span class="pill info" id="cmCostPill">Cost —</span>
        </div>
        <div class="tau-slider-row">
          <span class="mono" style="font-size:11.5px;color:var(--gold);">τ = <b id="tauValLabel">0.50</b></span>
          <input type="range" id="tauSlider" min="0.05" max="0.95" step="0.01" value="0.50" oninput="onTauChange(+this.value)" />
          <button class="btn" onclick="resetTauToOptimal()">Reset to τ*</button>
        </div>
        <div id="liveCmBox"></div>
        <div class="mono muted-note" id="liveCmStats" style="font-size:11.5px;text-align:center;margin-top:6px;">—</div>
      </div>
    </div>

    <!-- Interactive Row 2: Cost Sweep + Calibration Regression -->
    <div class="grid-charts">
      <div class="chart-card">
        <div class="card-hd">
          <span class="card-title">Live Asymmetric Cost Sweep (-50 / -30 / -1)</span>
          <span class="mono muted-note" style="font-size:11px;" id="costSweepNote">C_FP=25 · C_FN=10</span>
        </div>
        <svg id="svgCost" class="chart-svg" viewBox="0 0 520 280"></svg>
      </div>

      <div class="chart-card">
        <div class="card-hd">
          <span class="card-title">Live Calibration Regression (OOF vs True Distance)</span>
          <span class="pill info" id="regCalCount">N = —</span>
        </div>
        <svg id="svgReg" class="chart-svg" viewBox="0 0 520 280"></svg>
      </div>
    </div>

    <!-- Live Active-Map Spatial Fusion (Synced with Mission Control Step) -->
    <div class="card">
      <div class="card-hd">
        <span class="card-title">Live Spatial Fusion — Active Map: <span class="mono" style="color:var(--gold);" id="sfMapName">—</span> (Step <span class="mono" id="sfStepNum">0</span>)</span>
        <div class="seg" id="sfLayerSeg">
          <button class="active" data-layer="file" onclick="setSfLayer('file')">Post-Sensor File Belief</button>
          <button data-layer="mine" onclick="setSfLayer('mine')">Post-Sensor Mine Belief</button>
          <button data-layer="trilat" onclick="setSfLayer('trilat')">Raw Trilateration</button>
        </div>
      </div>
      <div class="grid-2">
        <div class="board-outer">
          <svg id="svgSpatial" class="chart-svg" viewBox="0 0 400 400" style="max-width:410px;"></svg>
          <div class="legend">
            <span><i class="dot" style="background:var(--info)"></i>SIGINT Cluster</span>
            <span><i class="dot" style="background:var(--dim)"></i>Noise</span>
            <span><i class="dot" style="background:var(--safe)"></i>▲ Listening Post</span>
            <span><i class="dot" style="background:var(--gold)"></i>Agent</span>
          </div>
        </div>
        <div>
          <div class="section-row">
            <div class="section-lbl">Active Map Spatial Metrics</div>
            <div class="mono" id="sfDetails" style="font-size:12px;">—</div>
          </div>
          <div class="section-row">
            <div class="section-lbl">Post-Sensor Belief Sync</div>
            <div class="muted-note" id="sfSyncNote">Synced live with Mission Control step slider. Safe cells forced to 0.0; proven mines locked to 1.0.</div>
          </div>
          <div class="section-row">
            <div class="section-lbl">Top-5 Listening-Post Trilateration Cells</div>
            <div class="chips" id="sfTopTrilat"></div>
          </div>
        </div>
      </div>
    </div>

    <details class="expander">
      <summary>5-Fold Stratified CV Classifier Comparison &amp; Source Slices</summary>
      <div class="exp-body" id="mlClfTable" style="overflow-x:auto;">Loading…</div>
    </details>

    <details class="expander">
      <summary>Asymmetric Thresholds &amp; Calibration Regressors</summary>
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
          <select id="intelModeSelect">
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

      <!-- Right: Saved Custom Maps Library (Infinite) -->
      <div class="card">
        <div class="card-hd">
          <span class="card-title">My Saved Maps Library <span class="lib-count" id="mapCount">0</span></span>
        </div>
        <div class="lib-header">
          <input class="lib-search" id="mapSearch" type="text" placeholder="🔍 Search maps…" oninput="filterMapLibrary()" />
          <select class="lib-sort" id="mapSort" onchange="refreshMapLibrary()">
            <option value="name-asc">Name A→Z</option>
            <option value="name-desc">Name Z→A</option>
            <option value="mines-asc">Mines ↑</option>
            <option value="mines-desc">Mines ↓</option>
            <option value="newest" selected>Newest First</option>
          </select>
          <button class="btn" onclick="refreshMapLibrary()" title="Refresh">↻</button>
        </div>
        <div class="lib-scroll">
          <div class="map-grid" id="mapLibrary">
            <div class="lib-empty"><span class="lib-empty-icon">🗺️</span>No saved maps yet.<br>Build a map and hit <b>Save Map</b>.</div>
          </div>
        </div>
      </div>
    </div>

    <!-- Training & Calibration Datasets Override -->
    <details class="expander" open>
      <summary>Training &amp; Calibration Datasets (Live ML Re-Training)</summary>
      <div class="exp-body">
        <div class="upload-grid">
          <div class="upload-box">
            <label>intel_history.csv (Training + CV)</label>
            <input type="file" id="upIntelHistory" accept=".csv" />
          </div>
          <div class="upload-box">
            <label>ping_calibration.csv (Signal Regression)</label>
            <input type="file" id="upPingCal" accept=".csv" />
          </div>
        </div>
        <div class="btn-group">
          <button class="btn btn-primary" onclick="uploadTrainingDatasets()">Apply &amp; Retrain Live ML</button>
          <button class="btn" onclick="resetTrainingDatasets()">Reset Defaults (data/)</button>
        </div>
        <div id="dsStatusMsg" class="ok-msg"></div>
        <div id="dsErrMsg" class="err"></div>
      </div>
    </details>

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
      <summary>Upload Per-Map Files (map.json, intel_live.csv, sigint_pings.csv, listening_posts.csv)</summary>
      <div class="exp-body">
        <div class="upload-grid">
          <div class="upload-box"><label>map.json</label><input type="file" id="upMapJson" accept=".json" /></div>
          <div class="upload-box"><label>intel_live.csv</label><input type="file" id="upIntelLive" accept=".csv" /></div>
          <div class="upload-box"><label>sigint_pings.csv</label><input type="file" id="upSigint" accept=".csv" /></div>
          <div class="upload-box"><label>listening_posts.csv</label><input type="file" id="upPosts" accept=".csv" /></div>
        </div>
        <div class="btn-group">
          <label class="muted-note">Fallback defaults:
            <select id="uploadBaseMap">
              <option value="map_A">map_A</option>
              <option value="map_B">map_B</option>
            </select>
          </label>
          <button class="btn btn-primary" onclick="submitUpload()">▶ Run Uploaded Map</button>
        </div>
        <div id="uploadErr" class="err"></div>
      </div>
    </details>
  </section>

</div>

<!-- Save Map Modal -->
<div id="saveModal" class="modal-backdrop hidden">
  <div class="modal-box">
    <div class="card-title" id="saveModalTitle" style="margin-bottom:10px;">Save Custom Map</div>
    <input id="saveMapName" type="text" placeholder="Enter map name…" style="width:100%;margin-bottom:12px;" />
    <div style="display:flex;justify-content:flex-end;gap:8px;">
      <button class="btn" onclick="closeSaveModal()">Cancel</button>
      <button class="btn btn-primary" id="saveModalOk" onclick="confirmSaveMap()">Save</button>
    </div>
    <div id="saveModalErr" class="err"></div>
  </div>
</div>

<!-- Rename Map Modal -->
<div id="renameModal" class="modal-backdrop hidden">
  <div class="modal-box">
    <div class="card-title" style="margin-bottom:10px;">Rename Map</div>
    <input id="renameMapInput" type="text" placeholder="New map name…" style="width:100%;margin-bottom:12px;" />
    <div style="display:flex;justify-content:flex-end;gap:8px;">
      <button class="btn" onclick="closeRenameModal()">Cancel</button>
      <button class="btn btn-primary" onclick="confirmRename()">Rename</button>
    </div>
    <div id="renameErr" class="err"></div>
  </div>
</div>

<div id="chartTip" class="tooltip-box hidden"></div>

<script>
const $ = id => document.getElementById(id);

let DATA = null;           // Active mission telemetry
let ML = null;             // Live ML evaluation payload
let LAST_ML_HASH = null;
let CUR = 0;               // Current mission step
let PLAY_TIMER = null;
let PLAY_MS = 300;
let OVERLAY = 'logic';     // 'logic' | 'mine' | 'file'
let SHOW_TRUTH = true;
let SF_LAYER = 'file';     // 'file' | 'mine' | 'trilat'
let LIVE_TAU = 0.50;
let LAST_SOURCE = { type: 'practice', arg: 'map_A' };

let BUILD_MINES = new Set();
let BUILD_FILE = null;
let TOOL = 'mine';
let SAVED_MAPS = [];
let RENAME_IDX = -1;
const BLOCKED = new Set(['1,1', '1,2', '2,1']);

function initAxes(rowId, colId) {
  let rHtml = '', cHtml = '';
  for (let r = 8; r >= 1; r--) rHtml += `<span>${r}</span>`;
  for (let c = 1; c <= 8; c++) cHtml += `<span>${c}</span>`;
  $(rowId).innerHTML = rHtml;
  $(colId).innerHTML = cHtml;
}

function switchTab(tab) {
  $('tabMission').classList.toggle('hidden', tab !== 'mission');
  $('tabMl').classList.toggle('hidden', tab !== 'ml');
  $('tabData').classList.toggle('hidden', tab !== 'data');
  $('tabBtnMission').classList.toggle('active', tab === 'mission');
  $('tabBtnMl').classList.toggle('active', tab === 'ml');
  $('tabBtnData').classList.toggle('active', tab === 'data');
  if (tab === 'ml') loadMlSummary(false);
  if (tab === 'data') { initBuilder(); refreshMapLibrary(); }
}

/* ═══════════ MISSION RUNNERS ═══════════ */
function setLoadingStatus(busy, label = 'RUNNING...') {
  const outPill = $('hdrOutcome');
  if (busy) {
    outPill.className = 'pill gold';
    outPill.innerHTML = `⏳ <b>${label}</b>`;
  }
  const rb = $('btnRunBuilder');
  if (rb) rb.textContent = busy ? '⏳ Running...' : '▶ Run in Mission Control';
}

async function runPractice(name) {
  LAST_SOURCE = { type: 'practice', arg: name };
  $('btnMapA').classList.toggle('active', name === 'map_A');
  $('btnMapB').classList.toggle('active', name === 'map_B');
  $('btnRandom').classList.remove('active');
  setLoadingStatus(true, `Running ${name}`);
  try {
    const res = await fetch('/api/run/' + name);
    const json = await res.json();
    if (!res.ok || json.error) throw new Error(json.error || 'Run failed');
    applyMissionData(json, 'practice (' + name + ')');
  } catch (e) {
    $('hdrOutcome').className = 'pill danger';
    $('hdrOutcome').innerHTML = `ERROR <b>${e.message}</b>`;
  }
}

async function runRandom() {
  LAST_SOURCE = { type: 'random' };
  $('btnMapA').classList.remove('active');
  $('btnMapB').classList.remove('active');
  $('btnRandom').classList.add('active');
  setLoadingStatus(true, 'Running random');
  try {
    const res = await fetch('/api/random');
    const json = await res.json();
    if (!res.ok || json.error) throw new Error(json.error || 'Random run failed');
    applyMissionData(json, 'synthetic matched');
  } catch (e) {
    $('hdrOutcome').className = 'pill danger';
    $('hdrOutcome').innerHTML = `ERROR <b>${e.message}</b>`;
  }
}

function applyMissionData(data, datasetLabel) {
  stopPlay();
  DATA = data;
  CUR = 0;
  $('stepSlider').max = Math.max(0, DATA.steps.length - 1);
  $('stepSlider').value = 0;

  const s = DATA.summary;
  const ok = s.file_extracted && s.agent_alive;
  $('hdrMap').textContent = s.map || 'unknown';
  $('hdrDataset').textContent = DATA.dataset_info ? `${DATA.dataset_info.intel_history_label}` : (datasetLabel || 'live');
  $('hdrHash').textContent = DATA.data_hash || '—';
  const outPill = $('hdrOutcome');
  outPill.className = 'pill ' + (ok ? 'safe' : 'danger');
  outPill.innerHTML = (ok ? 'EXTRACTED' : 'FAILED') + ` <b>${s.actions_used} steps (${DATA.elapsed_s}s)</b>`;

  $('traceBox').textContent = DATA.trace || '';
  const topT = DATA.top_trilat.slice(0, 3).map(t => `(${t.cell[0]},${t.cell[1]}) ${(t.prob*100).toFixed(1)}%`).join(' · ');
  $('spatialSummary').textContent = `DBSCAN eps=${DATA.sigint.best_eps}, clusters=${DATA.sigint.n_clusters}, noise=${DATA.sigint.n_noise} | Trilat Top-3: ${topT}`;

  renderStep();
  if (!$('tabMl').classList.contains('hidden')) renderSpatialFusion();
}

/* ═══════════ REPLAY & SPEED ═══════════ */
function stopPlay() {
  if (PLAY_TIMER) { clearInterval(PLAY_TIMER); PLAY_TIMER = null; }
  $('playBtn').textContent = '▶ Play';
}
function goStep(idx) {
  if (!DATA) return;
  CUR = Math.max(0, Math.min(DATA.steps.length - 1, idx));
  $('stepSlider').value = CUR;
  renderStep();
  if (!$('tabMl').classList.contains('hidden')) renderSpatialFusion();
}
function prevStep() { goStep(CUR - 1); }
function nextStep() { goStep(CUR + 1); }
function togglePlay() {
  if (PLAY_TIMER) {
    stopPlay();
  } else {
    if (CUR >= DATA.steps.length - 1) CUR = 0;
    $('playBtn').textContent = '⏸ Pause';
    PLAY_TIMER = setInterval(() => {
      if (CUR >= DATA.steps.length - 1) { stopPlay(); return; }
      goStep(CUR + 1);
    }, PLAY_MS);
  }
}
function updatePlaySpeed() {
  PLAY_MS = +$('playSpeed').value;
  if (PLAY_TIMER) {
    stopPlay();
    togglePlay();
  }
}

/* ═══════════ OVERLAY & TRUTH ═══════════ */
function setOverlay(mode) {
  OVERLAY = mode;
  for (const btn of $('overlaySeg').children) btn.classList.toggle('active', btn.dataset.mode === mode);
  renderStep();
}
function toggleTruth() {
  SHOW_TRUTH = !SHOW_TRUTH;
  const btn = $('truthToggle');
  btn.classList.toggle('active', SHOW_TRUTH);
  btn.textContent = SHOW_TRUTH ? 'Truth: ON' : 'Truth: OFF';
  renderStep();
}

/* ═══════════ LIVE MISSION RENDER ═══════════ */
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

  $('kpiPos').textContent = `(${st.pos[0]}, ${st.pos[1]})`;
  $('kpiFileState').textContent = st.has_file ? 'Payload secured (returning to MP)' : 'Locating classified file';
  $('kpiActions').textContent = `${st.actions_left} left`;
  $('kpiLastAction').textContent = `${st.action} → ${st.last_result}`;
  $('kpiSensors').textContent = st.tremor ? 'TREMOR' : 'CLEAR';
  $('kpiSensors').style.color = st.tremor ? 'var(--danger)' : 'var(--safe)';
  $('kpiSignalSub').textContent = `Signal: ${st.signal}`;
  $('kpiKb').textContent = `${mines.size} / ${trueMines.size} mines`;
  $('kpiKbSub').textContent = `${safe.size} safe · ${st.file_candidates.length} file cands`;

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
        if (safe.has(k)) div.classList.add('safe');
        else {
          const alpha = Math.min(0.65, 0.08 + pm * 0.75);
          div.style.background = `rgba(239,68,68,${alpha.toFixed(2)})`;
          div.style.borderColor = pm >= 0.3 ? 'rgba(239,68,68,.6)' : 'var(--border)';
        }
      } else if (OVERLAY === 'file') {
        const alpha = Math.min(0.65, 0.06 + pf * 1.4);
        div.style.background = `rgba(229,184,75,${alpha.toFixed(2)})`;
        div.style.borderColor = pf >= 0.1 ? 'rgba(229,184,75,.65)' : 'var(--border)';
      }
      if (isAgent) div.classList.add('agent');

      let content = '';
      if (isAgent) content = '<span class="icon">🤖</span>';
      else if (OVERLAY === 'mine') {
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

  // Real-time Intel Reports Table for current step CUR
  const stepReports = st.reports || DATA.reports || [];
  let droppedCount = 0, activeCount = 0;
  $('intelTableBody').innerHTML = stepReports.map(r => {
    const b = r.badge || 'ACTIVE';
    if (b === 'DROPPED BY SENSOR') droppedCount++;
    if (b === 'ACTIVE') activeCount++;
    const cls = b === 'DROPPED BY SENSOR' ? 'danger' : (b === 'ACTIVE' ? (r.raw_status === 'CONSISTENT' ? 'safe' : 'gold') : '');
    const extra = r.raw_status === 'CONSISTENT' && b === 'ACTIVE' ? ' ✓' : '';
    return `<tr>
      <td class="mono">${r.report_id}</td>
      <td class="mono">(${r.cell[0]},${r.cell[1]})</td>
      <td>${r.claim}</td>
      <td>${r.source}</td>
      <td class="num">${r.p_accurate.toFixed(3)}</td>
      <td><span class="pill ${cls}">${b}${extra}</span></td>
    </tr>`;
  }).join('');
  $('intelCountsSummary').textContent = `${stepReports.length} total · ${activeCount} ACTIVE · ${droppedCount} DROPPED BY SENSOR`;

  // Assessment Panel
  const phase = $('phasePill');
  if (st.last_result === 'EXTRACTED') { phase.className = 'pill safe'; phase.textContent = 'MISSION COMPLETE'; }
  else if (st.has_file) { phase.className = 'pill gold'; phase.textContent = 'EXTRACTING TO MP'; }
  else if (st.file_candidates.length <= 3) { phase.className = 'pill info'; phase.textContent = 'LOCALIZING FILE'; }
  else { phase.className = 'pill'; phase.textContent = 'EXPLORING'; }

  const mPct = trueMines.size ? Math.round((mines.size / trueMines.size) * 100) : 0;
  const ePct = Math.round((visited.size / 64) * 100);
  $('mineFrac').textContent = `${mines.size}/${trueMines.size}`;
  $('mineBar').style.width = mPct + '%';
  $('expFrac').textContent = `${ePct}%`;
  $('expBar').style.width = ePct + '%';

  $('chipMines').innerHTML = mines.size
    ? [...mines].map(k => `<span class="chip danger">(${k})</span>`).join('')
    : '<span class="muted-note">None proven yet</span>';

  const dangerList = [], fileList = [];
  for (let r = 1; r <= 8; r++) {
    for (let c = 1; c <= 8; c++) {
      const k = r + ',' + c, pm = st.mine_belief[k] || 0, pf = st.file_belief[k] || 0;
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

/* ═══════════ REAL-TIME ML & INTERACTIVE SVG CHARTS ═══════════ */
async function loadMlSummary(force = false) {
  const m = await (await fetch('/api/ml_summary')).json();
  const changed = m.data_hash !== LAST_ML_HASH;
  ML = m;
  LAST_ML_HASH = m.data_hash;
  $('hdrHash').textContent = m.data_hash;
  $('hdrDataset').textContent = m.intel_history_label;

  const best = m.clf_results[m.best_clf_name];
  const t = m.thresh_info;
  const reg = m.reg_results[m.best_reg_name];

  $('mlBestClf').textContent = m.best_clf_name;
  $('mlBestAuc').textContent = `ROC-AUC ${best.roc_auc.toFixed(4)} [${best.roc_auc_ci95[0].toFixed(3)}, ${best.roc_auc_ci95[1].toFixed(3)}]`;
  $('mlTau').textContent = `τ* = ${t.empirical_tau.toFixed(2)}`;
  $('mlCostSave').textContent = `Cost ${t.min_expected_cost.toFixed(3)} vs ${t.cost_at_05.toFixed(3)} @0.50`;
  $('mlBestReg').textContent = m.best_reg_name;
  $('mlRegMetrics').textContent = `RMSE ${reg.rmse.toFixed(4)} · R² ${reg.r2.toFixed(4)}`;
  $('mlRowCount').textContent = `N = ${m.n_history}`;
  $('mlDatasetNames').textContent = `${m.intel_history_label} · cal N=${m.n_calibration}`;
  $('rocWinnerPill').textContent = `${m.best_clf_name} (${best.roc_auc.toFixed(3)})`;
  $('regCalCount').textContent = `N = ${m.n_calibration}`;

  if (changed || force) {
    LIVE_TAU = +t.empirical_tau.toFixed(2);
    $('tauSlider').value = LIVE_TAU;
  }

  renderRocSvg();
  onTauChange(+$('tauSlider').value);
  renderRegressionSvg();
  renderSpatialFusion();
  renderMlTables();
}

function showTip(evt, text) {
  const tip = $('chartTip');
  tip.textContent = text;
  tip.style.left = (evt.clientX + 12) + 'px';
  tip.style.top = (evt.clientY - 26) + 'px';
  tip.classList.remove('hidden');
}
function hideTip() { $('chartTip').classList.add('hidden'); }

function renderRocSvg() {
  if (!ML) return;
  const svg = $('svgRoc');
  const W = 520, H = 300, P = { l: 48, r: 16, t: 18, b: 36 };
  const iw = W - P.l - P.r, ih = H - P.t - P.b;
  const colors = ['#E5B84B', '#38BDF8', '#22C55E', '#A78BFA', '#EF4444'];

  let out = `<rect x="0" y="0" width="${W}" height="${H}" fill="#020305" stroke="rgba(255,255,255,0.06)" rx="8"/>`;
  for (let i = 0; i <= 4; i++) {
    const x = P.l + (iw * i / 4), y = P.t + (ih * i / 4);
    const val = (i * 0.25).toFixed(2), yval = (1 - i * 0.25).toFixed(2);
    out += `<line x1="${x}" y1="${P.t}" x2="${x}" y2="${P.t+ih}" stroke="rgba(255,255,255,0.06)" stroke-width="1"/>`;
    out += `<line x1="${P.l}" y1="${y}" x2="${P.l+iw}" y2="${y}" stroke="rgba(255,255,255,0.06)" stroke-width="1"/>`;
    out += `<text x="${x}" y="${P.t+ih+15}" fill="#94A3B8" font-size="10" font-family="JetBrains Mono" text-anchor="middle">${val}</text>`;
    out += `<text x="${P.l-7}" y="${y+3}" fill="#94A3B8" font-size="10" font-family="JetBrains Mono" text-anchor="end">${yval}</text>`;
  }
  out += `<line x1="${P.l}" y1="${P.t+ih}" x2="${P.l+iw}" y2="${P.t}" stroke="#475569" stroke-dasharray="4 4" stroke-width="1.2"/>`;
  out += `<text x="${P.l+iw/2}" y="${H-5}" fill="#94A3B8" font-size="10.5" text-anchor="middle">False Positive Rate</text>`;
  out += `<text x="14" y="${P.t+ih/2}" fill="#94A3B8" font-size="10.5" text-anchor="middle" transform="rotate(-90 14 ${P.t+ih/2})">True Positive Rate</text>`;

  const entries = Object.entries(ML.roc_curves);
  entries.forEach(([name, rc], idx) => {
    const col = colors[idx % colors.length];
    const isBest = name === ML.best_clf_name;
    const pts = rc.fpr.map((f, i) => `${(P.l + f * iw).toFixed(1)},${(P.t + (1 - rc.tpr[i]) * ih).toFixed(1)}`).join(' ');
    out += `<polyline fill="none" stroke="${col}" stroke-width="${isBest ? 2.8 : 1.5}" ${isBest ? '' : 'stroke-dasharray="5 3" opacity="0.85"'} points="${pts}"/>`;
  });

  // Compact Legend inside bottom-right
  const lx = P.l + iw - 190, ly = P.t + ih - (entries.length * 16 + 10);
  out += `<rect x="${lx}" y="${ly}" width="184" height="${entries.length * 16 + 8}" fill="rgba(6,8,12,0.88)" stroke="rgba(255,255,255,0.12)" rx="6"/>`;
  entries.forEach(([name, rc], idx) => {
    const col = colors[idx % colors.length];
    const yy = ly + 15 + idx * 16;
    out += `<line x1="${lx+8}" y1="${yy-3}" x2="${lx+22}" y2="${yy-3}" stroke="${col}" stroke-width="2.4"/>`;
    out += `<text x="${lx+28}" y="${yy}" fill="#F1F5F9" font-size="10" font-family="JetBrains Mono">${name.slice(0,15)} (${rc.auc.toFixed(3)})</text>`;
  });
  svg.innerHTML = out;
}

function resetTauToOptimal() {
  if (!ML) return;
  const opt = +ML.thresh_info.empirical_tau.toFixed(2);
  $('tauSlider').value = opt;
  onTauChange(opt);
}

function onTauChange(tau) {
  if (!ML) return;
  LIVE_TAU = tau;
  $('tauValLabel').textContent = tau.toFixed(2);

  const y = ML.y_true;
  const probs = ML.oof_probs_by_model[ML.best_clf_name];
  let tp = 0, fp = 0, tn = 0, fn = 0;
  for (let i = 0; i < y.length; i++) {
    const pred = probs[i] >= tau ? 1 : 0;
    if (pred === 1 && y[i] === 1) tp++;
    else if (pred === 1 && y[i] === 0) fp++;
    else if (pred === 0 && y[i] === 0) tn++;
    else fn++;
  }
  const n = y.length || 1;
  const c_fp = ML.thresh_info.c_fp || 25, c_fn = ML.thresh_info.c_fn || 10;
  const expCost = (fp * c_fp + fn * c_fn) / n;
  const acc = (tp + tn) / n;
  const f1 = (2 * tp) / ((2 * tp + fp + fn) || 1);

  $('cmCostPill').textContent = `Cost ${expCost.toFixed(3)} / report`;
  $('liveCmStats').textContent = `Acc=${(acc*100).toFixed(1)}% · F1=${f1.toFixed(3)} · N=${n}`;

  const maxV = Math.max(tp, fp, tn, fn, 1);
  const bg = (v, isDiag) => isDiag
    ? `rgba(34,197,94,${(0.10 + 0.35 * v / maxV).toFixed(2)})`
    : `rgba(239,68,68,${(0.08 + 0.35 * v / maxV).toFixed(2)})`;

  $('liveCmBox').innerHTML = `
    <div class="cm-grid">
      <div></div>
      <div class="mono muted-note" style="text-align:center;font-size:10.5px;">Pred 0</div>
      <div class="mono muted-note" style="text-align:center;font-size:10.5px;">Pred 1</div>

      <div class="mono muted-note" style="text-align:right;font-size:10.5px;">True 0</div>
      <div class="cm-cell" style="background:${bg(tn,true)};border-color:rgba(34,197,94,.4)">
        <div class="cm-num" style="color:var(--safe)">${tn}</div><div class="cm-lbl">TN</div>
      </div>
      <div class="cm-cell" style="background:${bg(fp,false)};border-color:rgba(239,68,68,.4)">
        <div class="cm-num" style="color:var(--danger)">${fp}</div><div class="cm-lbl">FP (-25)</div>
      </div>

      <div class="mono muted-note" style="text-align:right;font-size:10.5px;">True 1</div>
      <div class="cm-cell" style="background:${bg(fn,false)};border-color:rgba(239,68,68,.4)">
        <div class="cm-num" style="color:var(--danger)">${fn}</div><div class="cm-lbl">FN (-10)</div>
      </div>
      <div class="cm-cell" style="background:${bg(tp,true)};border-color:rgba(34,197,94,.4)">
        <div class="cm-num" style="color:var(--safe)">${tp}</div><div class="cm-lbl">TP</div>
      </div>
    </div>`;

  renderCostSweepSvg(tau);
}

function renderCostSweepSvg(liveTau) {
  if (!ML) return;
  const svg = $('svgCost');
  const taus = ML.thresh_info.sweep_taus || [];
  const costs = ML.thresh_info.sweep_costs || [];
  if (!taus.length) return;

  const W = 520, H = 280, P = { l: 50, r: 18, t: 18, b: 36 };
  const iw = W - P.l - P.r, ih = H - P.t - P.b;
  const minC = Math.min(...costs) * 0.92, maxC = Math.max(...costs) * 1.05;
  const xMap = t => P.l + ((t - 0.05) / 0.90) * iw;
  const yMap = c => P.t + (1 - (c - minC) / ((maxC - minC) || 1)) * ih;

  let out = `<rect x="0" y="0" width="${W}" height="${H}" fill="#020305" stroke="rgba(255,255,255,0.06)" rx="8"/>`;
  for (let i = 0; i <= 4; i++) {
    const yy = P.t + ih * i / 4;
    const cv = (maxC - (maxC - minC) * i / 4).toFixed(1);
    out += `<line x1="${P.l}" y1="${yy}" x2="${P.l+iw}" y2="${yy}" stroke="rgba(255,255,255,0.06)" stroke-width="1"/>`;
    out += `<text x="${P.l-6}" y="${yy+3}" fill="#94A3B8" font-size="10" font-family="JetBrains Mono" text-anchor="end">${cv}</text>`;
  }
  [0.1, 0.3, 0.5, 0.7, 0.9].forEach(tv => {
    const xx = xMap(tv);
    out += `<line x1="${xx}" y1="${P.t}" x2="${xx}" y2="${P.t+ih}" stroke="rgba(255,255,255,0.06)" stroke-width="1"/>`;
    out += `<text x="${xx}" y="${P.t+ih+15}" fill="#94A3B8" font-size="10" font-family="JetBrains Mono" text-anchor="middle">${tv.toFixed(1)}</text>`;
  });

  const pts = taus.map((t, i) => `${xMap(t).toFixed(1)},${yMap(costs[i]).toFixed(1)}`).join(' ');
  out += `<polyline fill="none" stroke="#38BDF8" stroke-width="2.4" points="${pts}"/>`;

  const empX = xMap(ML.thresh_info.empirical_tau);
  const anaX = xMap(ML.thresh_info.analytical_tau);
  const liveX = xMap(liveTau);
  out += `<line x1="${anaX}" y1="${P.t}" x2="${anaX}" y2="${P.t+ih}" stroke="#22C55E" stroke-dasharray="3 3" stroke-width="1.4"/>`;
  out += `<line x1="${empX}" y1="${P.t}" x2="${empX}" y2="${P.t+ih}" stroke="#EF4444" stroke-dasharray="5 3" stroke-width="1.6"/>`;
  out += `<line x1="${liveX}" y1="${P.t}" x2="${liveX}" y2="${P.t+ih}" stroke="#E5B84B" stroke-width="2.4"/>`;
  out += `<text x="${P.l+iw-6}" y="${P.t+16}" fill="#E5B84B" font-size="10" font-family="JetBrains Mono" text-anchor="end">Live τ=${liveTau.toFixed(2)} | Opt τ*=${ML.thresh_info.empirical_tau.toFixed(2)}</text>`;
  out += `<text x="${P.l+iw/2}" y="${H-5}" fill="#94A3B8" font-size="10.5" text-anchor="middle">Decision Threshold (τ)</text>`;
  svg.innerHTML = out;
}

function renderRegressionSvg() {
  if (!ML || !ML.reg_points) return;
  const svg = $('svgReg');
  const tr = ML.reg_points.true, pr = ML.reg_points.pred;
  const W = 520, H = 280, P = { l: 48, r: 18, t: 18, b: 36 };
  const iw = W - P.l - P.r, ih = H - P.t - P.b;
  const maxD = Math.max(...tr, ...pr, 1) * 1.06;
  const xM = v => P.l + (v / maxD) * iw;
  const yM = v => P.t + (1 - v / maxD) * ih;

  let out = `<rect x="0" y="0" width="${W}" height="${H}" fill="#020305" stroke="rgba(255,255,255,0.06)" rx="8"/>`;
  for (let i = 0; i <= 4; i++) {
    const val = (maxD * i / 4).toFixed(1);
    const xx = xM(maxD * i / 4), yy = yM(maxD * i / 4);
    out += `<line x1="${xx}" y1="${P.t}" x2="${xx}" y2="${P.t+ih}" stroke="rgba(255,255,255,0.06)" stroke-width="1"/>`;
    out += `<line x1="${P.l}" y1="${yy}" x2="${P.l+iw}" y2="${yy}" stroke="rgba(255,255,255,0.06)" stroke-width="1"/>`;
    out += `<text x="${xx}" y="${P.t+ih+15}" fill="#94A3B8" font-size="10" font-family="JetBrains Mono" text-anchor="middle">${val}</text>`;
    out += `<text x="${P.l-6}" y="${yy+3}" fill="#94A3B8" font-size="10" font-family="JetBrains Mono" text-anchor="end">${val}</text>`;
  }
  out += `<line x1="${xM(0)}" y1="${yM(0)}" x2="${xM(maxD)}" y2="${yM(maxD)}" stroke="#E5B84B" stroke-dasharray="5 4" stroke-width="1.6"/>`;
  tr.forEach((tv, i) => {
    out += `<circle cx="${xM(tv).toFixed(1)}" cy="${yM(pr[i]).toFixed(1)}" r="3.2" fill="#38BDF8" fill-opacity="0.72" onmousemove="showTip(event,'True=${tv.toFixed(2)} Pred=${pr[i].toFixed(2)}')" onmouseout="hideTip()"/>`;
  });
  out += `<text x="${P.l+iw/2}" y="${H-5}" fill="#94A3B8" font-size="10.5" text-anchor="middle">True Distance (cells)</text>`;
  out += `<text x="14" y="${P.t+ih/2}" fill="#94A3B8" font-size="10.5" text-anchor="middle" transform="rotate(-90 14 ${P.t+ih/2})">Predicted Distance</text>`;
  svg.innerHTML = out;
}

function setSfLayer(layer) {
  SF_LAYER = layer;
  for (const b of $('sfLayerSeg').children) b.classList.toggle('active', b.dataset.layer === layer);
  renderSpatialFusion();
}

function renderSpatialFusion() {
  if (!DATA) return;
  const st = DATA.steps[CUR];
  $('sfMapName').textContent = DATA.summary.map || 'active';
  $('sfStepNum').textContent = CUR;

  const svg = $('svgSpatial');
  const W = 400, H = 400, PAD = 28;
  const cellW = (W - 2 * PAD) / 8;

  const safeSet = new Set(st.proven_safe.map(p => p[0] + ',' + p[1]));
  const mineSet = new Set(st.proven_mines.map(p => p[0] + ',' + p[1]));

  let out = `<rect x="0" y="0" width="${W}" height="${H}" fill="#020305" stroke="rgba(255,255,255,0.06)" rx="8"/>`;

  // Draw 8x8 heatmap cells (row 8 at top -> row 1 at bottom)
  for (let r = 1; r <= 8; r++) {
    for (let c = 1; c <= 8; c++) {
      const k = r + ',' + c;
      const x = PAD + (c - 1) * cellW;
      const y = PAD + (8 - r) * cellW;
      let fill = 'rgba(255,255,255,0.03)', stroke = 'rgba(255,255,255,0.07)';

      if (SF_LAYER === 'mine') {
        if (safeSet.has(k)) { fill = 'rgba(34,197,94,0.14)'; stroke = 'rgba(34,197,94,0.35)'; }
        else if (mineSet.has(k)) { fill = 'rgba(239,68,68,0.55)'; stroke = '#EF4444'; }
        else {
          const pm = st.mine_belief[k] || 0;
          fill = `rgba(239,68,68,${Math.min(0.6, 0.05 + pm * 0.8).toFixed(2)})`;
        }
      } else if (SF_LAYER === 'file') {
        const pf = st.file_belief[k] || 0;
        fill = `rgba(229,184,75,${Math.min(0.7, 0.04 + pf * 1.8).toFixed(2)})`;
        if (pf >= 0.12) stroke = 'rgba(229,184,75,0.6)';
      } else {
        const pt = (DATA.trilat_grid && DATA.trilat_grid[k]) || 0;
        fill = `rgba(56,189,248,${Math.min(0.7, 0.04 + pt * 2.4).toFixed(2)})`;
      }
      out += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${(cellW-2).toFixed(1)}" height="${(cellW-2).toFixed(1)}" rx="4" fill="${fill}" stroke="${stroke}" stroke-width="1"/>`;
    }
  }

  // Axis numbers (1..8)
  for (let i = 1; i <= 8; i++) {
    const cx = PAD + (i - 0.5) * cellW;
    const cy = PAD + (8 - i + 0.5) * cellW + 3;
    out += `<text x="${cx}" y="${H-8}" fill="#64748B" font-size="10" font-family="JetBrains Mono" text-anchor="middle">${i}</text>`;
    out += `<text x="14" y="${cy}" fill="#64748B" font-size="10" font-family="JetBrains Mono" text-anchor="middle">${i}</text>`;
  }

  // Map continuous (x=col, y=row) in [0.5, 8.5] to SVG coordinates
  const px = x => PAD + ((x - 0.5) / 8.0) * (8 * cellW);
  const py = y => PAD + ((8.5 - y) / 8.0) * (8 * cellW);

  // SIGINT Pings
  (DATA.sigint.points || []).forEach(p => {
    const isNoise = p.cluster === -1;
    out += `<circle cx="${px(p.x).toFixed(1)}" cy="${py(p.y).toFixed(1)}" r="${isNoise ? 2.6 : 3.4}" fill="${isNoise ? '#64748B' : '#38BDF8'}" fill-opacity="${isNoise ? 0.65 : 0.9}" stroke="#0B0E14" stroke-width="0.6" onmousemove="showTip(event,'SIGINT (${p.x},${p.y}) ${isNoise ? 'noise' : 'cluster '+p.cluster}')" onmouseout="hideTip()"/>`;
  });

  // Listening Posts (green triangles)
  (DATA.listening_posts || []).forEach(lp => {
    const cx = px(lp.col), cy = py(lp.row);
    const pts = `${cx},${cy-6} ${cx-5.5},${cy+4.5} ${cx+5.5},${cy+4.5}`;
    out += `<polygon points="${pts}" fill="#22C55E" stroke="#0B0E14" stroke-width="1" onmousemove="showTip(event,'${lp.post_id} (${lp.row},${lp.col}) ${lp.strength_dbm} dBm, fol=${lp.foliage}')" onmouseout="hideTip()"/>`;
  });

  // Current Agent Position
  const ax = px(st.pos[1]), ay = py(st.pos[0]);
  out += `<circle cx="${ax.toFixed(1)}" cy="${ay.toFixed(1)}" r="7" fill="none" stroke="#E5B84B" stroke-width="2.4"/>`;
  out += `<circle cx="${ax.toFixed(1)}" cy="${ay.toFixed(1)}" r="3" fill="#E5B84B"/>`;

  svg.innerHTML = out;

  $('sfDetails').innerHTML = `DBSCAN eps=${DATA.sigint.best_eps}, clusters=${DATA.sigint.n_clusters}, noise=${DATA.sigint.n_noise}, total pings=${(DATA.sigint.points||[]).length} · Listening Posts=${(DATA.listening_posts||[]).length}`;
  $('sfTopTrilat').innerHTML = (DATA.top_trilat || []).map(t => `<span class="chip info">(${t.cell[0]},${t.cell[1]}) ${(t.prob*100).toFixed(1)}%</span>`).join('');
}

function renderMlTables() {
  if (!ML) return;
  let clfRows = '';
  for (const [name, v] of Object.entries(ML.clf_results)) {
    const tag = name === ML.best_clf_name ? ' <span class="pill gold">SELECTED</span>' : '';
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
  for (const [src, s] of Object.entries(ML.slice_metrics || {})) {
    sliceRows += `<tr><td>${src}</td><td class="num">${s.count}</td><td class="num">${s.true_rate.toFixed(3)}</td><td class="num">${s.mean_pred.toFixed(3)}</td><td class="num">${s.roc_auc.toFixed(4)}</td><td class="num">${s.brier.toFixed(4)}</td></tr>`;
  }
  $('mlClfTable').innerHTML = `
    <table><thead><tr><th>Model</th><th>ROC-AUC (95% CI)</th><th>PR-AUC</th><th>Brier</th><th>F1 (@0.5)</th><th>Acc (@0.5)</th></tr></thead><tbody>${clfRows}</tbody></table>
    <div class="section-lbl" style="margin-top:16px;">Source Slice Metrics</div>
    <table><thead><tr><th>Source</th><th>Count</th><th>True Rate</th><th>Mean Pred</th><th>ROC-AUC</th><th>Brier</th></tr></thead><tbody>${sliceRows}</tbody></table>
  `;

  const t = ML.thresh_info;
  let regRows = '';
  for (const [name, v] of Object.entries(ML.reg_results)) {
    const tag = name === ML.best_reg_name ? ' <span class="pill gold">SELECTED</span>' : '';
    regRows += `<tr><td><b>${name}</b>${tag}</td><td class="num">${v.rmse.toFixed(4)}</td><td class="num">${v.mae.toFixed(4)}</td><td class="num">${v.r2.toFixed(4)}</td></tr>`;
  }
  $('mlRegTable').innerHTML = `
    <p class="mono muted-note" style="margin-bottom:10px;">Analytical τ*=${t.analytical_tau.toFixed(3)} | Empirical τ*=${t.empirical_tau.toFixed(2)} | CLEAR=${t.tau_clear.toFixed(3)}, MINE=${t.tau_mine.toFixed(3)}, FILE=${t.tau_file.toFixed(3)}</p>
    <table><thead><tr><th>Regressor</th><th>CV RMSE (cells)</th><th>CV MAE</th><th>CV R²</th></tr></thead><tbody>${regRows}</tbody></table>
  `;
}

/* ═══════════ TRAINING DATASET UPLOAD & RESET ═══════════ */
async function uploadTrainingDatasets() {
  $('dsStatusMsg').textContent = '';
  $('dsErrMsg').textContent = '';
  const fd = new FormData();
  const fHist = $('upIntelHistory').files[0];
  const fCal = $('upPingCal').files[0];
  if (!fHist && !fCal) { $('dsErrMsg').textContent = 'Select intel_history.csv or ping_calibration.csv first.'; return; }
  if (fHist) fd.append('intel_history', fHist);
  if (fCal) fd.append('ping_calibration', fCal);

  const res = await fetch('/api/update_datasets', { method: 'POST', body: fd });
  const json = await res.json();
  if (!res.ok || json.error) { $('dsErrMsg').textContent = json.error || 'Failed to apply datasets'; return; }

  $('dsStatusMsg').textContent = `Retrained! Active N=${json.n_history}, cal N=${json.n_calibration}, hash=${json.data_hash}, τ*=${json.thresh_info.empirical_tau.toFixed(2)}`;
  await rerunCurrentMapAfterDatasetChange();
  await loadMlSummary(true);
}

async function resetTrainingDatasets() {
  $('dsStatusMsg').textContent = '';
  $('dsErrMsg').textContent = '';
  $('upIntelHistory').value = '';
  $('upPingCal').value = '';
  const fd = new FormData();
  fd.append('reset', '1');
  const res = await fetch('/api/update_datasets', { method: 'POST', body: fd });
  const json = await res.json();
  $('dsStatusMsg').textContent = `Reset to default data/ (N=${json.n_history}, cal N=${json.n_calibration}, hash=${json.data_hash})`;
  await rerunCurrentMapAfterDatasetChange();
  await loadMlSummary(true);
}

async function rerunCurrentMapAfterDatasetChange() {
  if (LAST_SOURCE.type === 'practice') await runPractice(LAST_SOURCE.arg);
  else if (LAST_SOURCE.type === 'random') await runRandom();
  else if (LAST_SOURCE.type === 'manual' && BUILD_FILE) await runManualMap(false);
}

/* ═══════════ MANUAL BUILDER & SAVED MAPS ═══════════ */
function setTool(tool) {
  TOOL = tool;
  for (const btn of $('toolSeg').children) btn.classList.toggle('active', btn.dataset.tool === tool);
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
    else { if (BUILD_FILE === k) BUILD_FILE = null; BUILD_MINES.add(k); }
  } else if (TOOL === 'file') {
    if (BUILD_FILE === k) BUILD_FILE = null;
    else { if (BUILD_MINES.has(k)) BUILD_MINES.delete(k); BUILD_FILE = k; }
  } else {
    BUILD_MINES.delete(k);
    if (BUILD_FILE === k) BUILD_FILE = null;
  }
  refreshBuilder();
}
function isFileWalledOff() {
  if (!BUILD_FILE) return false;
  const [fr, fc] = BUILD_FILE.split(',').map(Number);
  const dirs = [[1,0],[-1,0],[0,1],[0,-1]];
  const validNbrs = dirs.map(([dr,dc]) => [fr+dr, fc+dc]).filter(([r,c]) => r>=1 && r<=8 && c>=1 && c<=8);
  return validNbrs.length > 0 && validNbrs.every(([r,c]) => BUILD_MINES.has(r+','+c));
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
  const n = BUILD_MINES.size, fileOk = BUILD_FILE !== null, walled = isFileWalledOff();
  $('bldStatusPills').innerHTML = `
    <span class="pill safe">Mines <b>${n} (no limit)</b></span>
    <span class="pill ${fileOk ? 'gold' : 'danger'}">File <b>${fileOk ? '(' + BUILD_FILE + ')' : 'unset'}</b></span>
    ${walled ? '<span class="pill danger">⚠ File walled off by mines</span>' : ''}
  `;
  $('btnRunBuilder').disabled = !fileOk;
}
function clearBuilder() { BUILD_MINES.clear(); BUILD_FILE = null; if ($('bldBoard').children.length) refreshBuilder(); }
function randomizeBuilder(doRefresh = true) {
  BUILD_MINES.clear(); BUILD_FILE = null;
  const cells = [];
  for (let r = 1; r <= 8; r++) for (let c = 1; c <= 8; c++) if (!BLOCKED.has(r + ',' + c)) cells.push(r + ',' + c);
  for (let i = cells.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [cells[i], cells[j]] = [cells[j], cells[i]]; }
  const nm = 3 + Math.floor(Math.random() * 5);
  for (let i = 0; i < nm; i++) BUILD_MINES.add(cells[i]);
  BUILD_FILE = cells[nm];
  if (doRefresh && $('bldBoard').children.length) refreshBuilder();
}
async function runManualMap(switchToMission = true) {
  $('builderErr').textContent = '';
  if (!BUILD_FILE) { $('builderErr').textContent = 'Place the 📄 File before running.'; return; }
  const mines = [...BUILD_MINES].map(k => k.split(',').map(Number));
  const file = BUILD_FILE.split(',').map(Number);
  const intel_mode = $('intelModeSelect').value;
  LAST_SOURCE = { type: 'manual' };
  setLoadingStatus(true, 'Running custom map');
  try {
    const res = await fetch('/api/manual_run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mines, file, intel_mode }),
    });
    const json = await res.json();
    if (!res.ok || json.error) { $('builderErr').textContent = json.error || 'Run failed'; setLoadingStatus(false); return; }
    $('btnMapA').classList.remove('active'); $('btnMapB').classList.remove('active'); $('btnRandom').classList.remove('active');
    applyMissionData(json, intel_mode === 'matched' ? 'synthetic matched' : 'map_A fallback');
    setLoadingStatus(false);
    if (switchToMission) switchTab('mission');
  } catch (e) {
    $('builderErr').textContent = 'Error: ' + e.message;
    setLoadingStatus(false);
  }
}

function openSaveModal() {
  if (!BUILD_FILE) { $('builderErr').textContent = 'Place the 📄 File before saving.'; return; }
  $('builderErr').textContent = ''; $('saveModalErr').textContent = ''; $('saveModal').classList.remove('hidden'); $('saveMapName').focus();
}
function closeSaveModal() { $('saveModal').classList.add('hidden'); }
async function confirmSaveMap() {
  const name = $('saveMapName').value.trim();
  if (!name) { $('saveModalErr').textContent = 'Enter a map name.'; return; }
  const res = await fetch('/api/save_map', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, mines: [...BUILD_MINES].map(k => k.split(',').map(Number)), file: BUILD_FILE.split(',').map(Number) }),
  });
  const json = await res.json();
  if (!res.ok || json.error) { $('saveModalErr').textContent = json.error || 'Save failed'; return; }
  $('saveMapName').value = ''; closeSaveModal(); refreshMapLibrary();
}

async function refreshMapLibrary() {
  SAVED_MAPS = await (await fetch('/api/list_maps')).json();
  const sort = $('mapSort') ? $('mapSort').value : 'newest';
  SAVED_MAPS = sortMaps(SAVED_MAPS, sort);
  $('mapCount').textContent = SAVED_MAPS.length;
  renderMapLibrary();
}
function sortMaps(maps, mode) {
  const sorted = [...maps];
  switch (mode) {
    case 'name-asc': sorted.sort((a,b) => a.name.localeCompare(b.name)); break;
    case 'name-desc': sorted.sort((a,b) => b.name.localeCompare(a.name)); break;
    case 'mines-asc': sorted.sort((a,b) => a.mines.length - b.mines.length); break;
    case 'mines-desc': sorted.sort((a,b) => b.mines.length - a.mines.length); break;
    case 'newest': sorted.reverse(); break;
  }
  return sorted;
}
function filterMapLibrary() {
  renderMapLibrary();
}
function renderMapLibrary() {
  const box = $('mapLibrary');
  const q = ($('mapSearch') ? $('mapSearch').value : '').toLowerCase().trim();
  const filtered = q ? SAVED_MAPS.filter(m => m.name.toLowerCase().includes(q) || `${m.mines.length}`.includes(q)) : SAVED_MAPS;
  if (!filtered.length) {
    box.innerHTML = q
      ? '<div class="lib-empty"><span class="lib-empty-icon">🔍</span>No maps match your search.</div>'
      : '<div class="lib-empty"><span class="lib-empty-icon">🗺️</span>No saved maps yet.<br>Build a map and hit <b>Save Map</b>.</div>';
    return;
  }
  box.innerHTML = filtered.map((m) => {
    const origIdx = SAVED_MAPS.indexOf(m);
    const ms = new Set(m.mines.map(x => x[0] + ',' + x[1])), fk = m.file[0] + ',' + m.file[1];
    let cells = '';
    for (let r = 8; r >= 1; r--) for (let c = 1; c <= 8; c++) {
      const k = r + ',' + c;
      cells += `<div class="mini-c ${ms.has(k) ? 'm' : (k === fk ? 'f' : '')}"></div>`;
    }
    const safeName = String(m.name).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    return `<div class="map-item">
      <div class="map-item-name" title="Click to rename" onclick="openRenameModal(${origIdx})">${safeName}</div>
      <div class="mini-grid">${cells}</div>
      <div class="mono muted-note" style="font-size:10.5px;margin-bottom:8px;">${m.mines.length}M · F(${fk})</div>
      <div class="map-actions">
        <button class="btn" onclick="loadSaved(${origIdx})" title="Load into builder">Load</button>
        <button class="btn btn-primary" onclick="runSaved(${origIdx})" title="Run mission">Run</button>
        <button class="btn" onclick="duplicateSaved(${origIdx})" title="Duplicate map">⧉</button>
        <button class="btn btn-danger" onclick="deleteSaved(${origIdx})" title="Delete map">×</button>
      </div>
    </div>`;
  }).join('');
}
function loadSaved(idx) {
  const m = SAVED_MAPS[idx]; if (!m) return;
  BUILD_MINES.clear(); for (const p of m.mines) BUILD_MINES.add(p[0] + ',' + p[1]);
  BUILD_FILE = m.file[0] + ',' + m.file[1];
  refreshBuilder();
  $('builderErr').style.color = 'var(--safe)';
  $('builderErr').textContent = `Loaded "${m.name}" (${m.mines.length} mines, file at (${BUILD_FILE}))`;
  setTimeout(() => { $('builderErr').style.color = ''; }, 2500);
}
async function runSaved(idx) {
  loadSaved(idx);
  await runManualMap(true);
}
async function deleteSaved(idx) {
  const m = SAVED_MAPS[idx]; if (!m) return;
  if (!confirm(`Delete "${m.name}"?`)) return;
  await fetch('/api/delete_map', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: m.name }) });
  refreshMapLibrary();
}

async function duplicateSaved(idx) {
  const m = SAVED_MAPS[idx]; if (!m) return;
  const newName = m.name + ' (copy)';
  const res = await fetch('/api/save_map', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name: newName, mines: m.mines, file: m.file }),
  });
  const json = await res.json();
  if (json.error) { alert(json.error); return; }
  refreshMapLibrary();
}

function openRenameModal(idx) {
  RENAME_IDX = idx;
  const m = SAVED_MAPS[idx]; if (!m) return;
  $('renameMapInput').value = m.name;
  $('renameErr').textContent = '';
  $('renameModal').classList.remove('hidden');
  $('renameMapInput').focus();
  $('renameMapInput').select();
}
function closeRenameModal() { $('renameModal').classList.add('hidden'); RENAME_IDX = -1; }
async function confirmRename() {
  if (RENAME_IDX < 0) return;
  const m = SAVED_MAPS[RENAME_IDX];
  const newName = $('renameMapInput').value.trim();
  if (!newName) { $('renameErr').textContent = 'Name cannot be empty.'; return; }
  if (newName === m.name) { closeRenameModal(); return; }
  const res = await fetch('/api/rename_map', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ old_name: m.name, new_name: newName }),
  });
  const json = await res.json();
  if (!res.ok || json.error) { $('renameErr').textContent = json.error || 'Rename failed'; return; }
  closeRenameModal();
  refreshMapLibrary();
}

function exportBuilderToJson() {
  $('jsonErr').textContent = '';
  $('jsonEditor').value = JSON.stringify({ mines: [...BUILD_MINES].map(k => k.split(',').map(Number)), file: BUILD_FILE ? BUILD_FILE.split(',').map(Number) : null }, null, 2);
}
function importJsonToBuilder() {
  $('jsonErr').textContent = '';
  try {
    const obj = JSON.parse($('jsonEditor').value);
    if (!Array.isArray(obj.mines) || !Array.isArray(obj.file)) throw new Error("Requires 'mines' and 'file'");
    BUILD_MINES.clear();
    for (const m of obj.mines) { const k = m[0] + ',' + m[1]; if (!BLOCKED.has(k)) BUILD_MINES.add(k); }
    BUILD_FILE = obj.file[0] + ',' + obj.file[1]; initBuilder(); refreshBuilder();
  } catch (e) { $('jsonErr').textContent = 'Invalid JSON: ' + e.message; }
}
function copyJsonEditor() { exportBuilderToJson(); $('jsonEditor').select(); document.execCommand('copy'); }

async function submitUpload() {
  $('uploadErr').textContent = '';
  const fd = new FormData();
  fd.append('base_map', $('uploadBaseMap').value);
  [['map_json','upMapJson'],['intel_live','upIntelLive'],['sigint_pings','upSigint'],['listening_posts','upPosts']].forEach(([k, id]) => {
    const f = $(id).files[0]; if (f) fd.append(k, f);
  });
  const res = await fetch('/api/upload_run', { method: 'POST', body: fd });
  const json = await res.json();
  if (!res.ok || json.error) { $('uploadErr').textContent = json.error || 'Upload failed'; return; }
  $('btnMapA').classList.remove('active'); $('btnMapB').classList.remove('active'); $('btnRandom').classList.remove('active');
  applyMissionData(json, 'uploaded CSVs');
  switchTab('mission');
}

/* ── Keyboard shortcuts for Modals ── */
$('saveMapName').addEventListener('keydown', e => { if (e.key === 'Enter') confirmSaveMap(); });
$('renameMapInput').addEventListener('keydown', e => { if (e.key === 'Enter') confirmRename(); });
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') { closeSaveModal(); closeRenameModal(); }
});

/* ── Boot ── */
initAxes('simRowAxis', 'simColAxis');
initAxes('bldRowAxis', 'bldColAxis');
runPractice('map_A');
loadMlSummary(true);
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
    n_mines = rng.choice([3, 4, 5, 6, 7, 8])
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
    try:
        body = request.get_json(force=True)
        mines = body.get("mines")
        file_pos = body.get("file")
        intel_mode = body.get("intel_mode", "matched")
        if mines is None or not file_pos:
            return jsonify({"error": "Must provide 'mines' (list) and 'file' ([row,col])."}), 400
        file_tuple = tuple(file_pos)
        if file_tuple == (1, 1):
            return jsonify({"error": "File cannot be placed on Mission Point (1,1)."}), 400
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


@app.route("/api/update_datasets", methods=["POST"])
def api_update_datasets():
    """Upload custom intel_history.csv / ping_calibration.csv or reset to defaults."""
    reset = request.form.get("reset") == "1"
    f_hist = request.files.get("intel_history")
    f_cal = request.files.get("ping_calibration")
    try:
        summary = set_active_datasets(
            intel_history_bytes=f_hist.read() if f_hist and f_hist.filename else None,
            intel_history_name=f_hist.filename if f_hist and f_hist.filename else None,
            ping_calibration_bytes=f_cal.read() if f_cal and f_cal.filename else None,
            ping_calibration_name=f_cal.filename if f_cal and f_cal.filename else None,
            reset=reset,
        )
        return jsonify(summary)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/save_map", methods=["POST"])
def api_save_map():
    try:
        body = request.get_json(force=True)
        name = body.get("name", "").strip()
        mines = body.get("mines")
        file_pos = body.get("file")
        if not name:
            return jsonify({"error": "Map name is required."}), 400
        if mines is None or not file_pos:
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


@app.route("/api/rename_map", methods=["POST"])
def api_rename_map():
    try:
        body = request.get_json(force=True)
        old_name = body.get("old_name", "").strip()
        new_name = body.get("new_name", "").strip()
        if not old_name or not new_name:
            return jsonify({"error": "Both old_name and new_name are required."}), 400
        if not os.path.isdir(CUSTOM_MAPS_DIR):
            return jsonify({"error": "Map not found."}), 404
        for fname in os.listdir(CUSTOM_MAPS_DIR):
            if fname.endswith(".json"):
                path = os.path.join(CUSTOM_MAPS_DIR, fname)
                try:
                    with open(path, encoding="utf-8") as f:
                        data = json.load(f)
                    if data.get("name") == old_name:
                        data["name"] = new_name
                        safe_name = "".join(
                            c if c.isalnum() or c in (" ", "-", "_") else "_"
                            for c in new_name
                        )[:60]
                        new_fname = safe_name.replace(" ", "_") + ".json"
                        new_path = os.path.join(CUSTOM_MAPS_DIR, new_fname)
                        with open(new_path, "w", encoding="utf-8") as f:
                            json.dump(data, f, indent=2)
                        if os.path.abspath(path) != os.path.abspath(new_path):
                            os.remove(path)
                        return jsonify({"ok": True, "new_name": new_name})
                except Exception:
                    pass
        return jsonify({"error": "Map not found."}), 404
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/ml_summary")
def api_ml_summary():
    return jsonify(get_ml_summary())


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8765, debug=False, use_reloader=False)
