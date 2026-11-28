"""
Interactive Web Frontend for Operation DEAD DROP (`frontend/app.py`).

Features:
  - Manual Grid Builder: click cells to place mines & file, run the agent
  - My Maps Library: save, load, delete named custom maps (server-side JSON)
  - JSON Import / Export: paste or download map definitions
  - Automatic Mode: practice Maps A/B, random gen, file upload
  - Agent Intelligence Panel: real-time mine detection & file tracking during replay
  - ML Benchmarks tab with plots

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

CUSTOM_MAPS_DIR = os.path.join(ROOT_DIR, "custom_maps")

from frontend.components import (
    generate_synthetic_intel_for_map,
    get_ml_summary,
    run_practice_map,
    run_uploaded_mission,
)

app = Flask(__name__)


# ═══════════════════════════════════════════════════════════════
#  HTML / CSS / JS — Full Glassmorphic UI
# ═══════════════════════════════════════════════════════════════

HTML_UI = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Operation DEAD DROP — Tactical Command Center</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    :root {
      --bg: #0a0e1a; --glass: rgba(15,23,42,0.55); --glass-h: rgba(15,23,42,0.72);
      --border: rgba(148,163,184,0.12); --border-h: rgba(56,189,248,0.3);
      --blur: 16px; --r: 16px; --rs: 10px;
      --accent: #38bdf8; --accent-g: rgba(56,189,248,0.25);
      --ok: #34d399; --ok-g: rgba(52,211,153,0.2);
      --warn: #fbbf24; --bad: #f87171; --bad-g: rgba(248,113,113,0.2);
      --txt: #f1f5f9; --muted: #94a3b8; --dim: #64748b;
      --file: #c084fc; --file-g: rgba(192,132,252,0.3);
    }
    *{box-sizing:border-box;margin:0;padding:0}
    html{scroll-behavior:smooth}
    body{font-family:'Inter',system-ui,sans-serif;background:var(--bg);color:var(--txt);min-height:100vh;overflow-x:hidden}
    body::before{content:'';position:fixed;inset:0;
      background:radial-gradient(600px 400px at 20% 20%,rgba(56,189,248,.07),transparent),
                 radial-gradient(500px 500px at 80% 80%,rgba(192,132,252,.05),transparent),
                 radial-gradient(400px 300px at 50% 50%,rgba(52,211,153,.04),transparent);
      pointer-events:none;z-index:0;animation:bgP 12s ease-in-out infinite alternate}
    @keyframes bgP{0%{opacity:.6}100%{opacity:1}}

    .wrap{position:relative;z-index:1;max-width:1460px;margin:0 auto;padding:20px 24px 40px}

    /* Header */
    .hdr{text-align:center;margin-bottom:22px;padding:24px 20px;
      background:var(--glass);backdrop-filter:blur(var(--blur));border:1px solid var(--border);border-radius:var(--r)}
    .hdr h1{font-size:24px;font-weight:800;letter-spacing:-.5px;
      background:linear-gradient(135deg,var(--accent),var(--file),var(--ok));
      -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
    .hdr .sub{font-size:12.5px;color:var(--muted);margin-top:5px}
    .hdr code{background:rgba(56,189,248,.1);padding:2px 6px;border-radius:4px;font-size:11px;color:var(--accent);font-weight:500}

    /* Glass card */
    .g{background:var(--glass);backdrop-filter:blur(var(--blur));-webkit-backdrop-filter:blur(var(--blur));
      border:1px solid var(--border);border-radius:var(--r);padding:18px;transition:border-color .25s,box-shadow .25s;margin-bottom:14px}
    .g:hover{border-color:var(--border-h);box-shadow:0 0 25px rgba(56,189,248,.05)}
    .gt{font-size:13.5px;font-weight:700;display:flex;align-items:center;gap:7px;margin-bottom:12px}

    /* Tabs & mode row */
    .tabs,.modes{display:flex;gap:5px;margin-bottom:16px;background:var(--glass);backdrop-filter:blur(12px);border:1px solid var(--border);border-radius:12px;padding:4px}
    .tb,.mb{flex:1;padding:9px 14px;border:none;border-radius:8px;font-size:12.5px;font-weight:600;cursor:pointer;background:transparent;color:var(--muted);transition:all .2s}
    .tb:hover,.mb:hover{color:var(--txt);background:rgba(255,255,255,.04)}
    .tb.on{background:rgba(56,189,248,.12);color:var(--accent);box-shadow:0 0 16px rgba(56,189,248,.07)}
    .mb.on-m{background:linear-gradient(135deg,rgba(192,132,252,.16),rgba(56,189,248,.08));color:var(--file)}
    .mb.on-a{background:linear-gradient(135deg,rgba(52,211,153,.16),rgba(56,189,248,.08));color:var(--ok)}

    /* Buttons */
    .btn{padding:7px 16px;border-radius:8px;border:1px solid var(--border);font-size:12px;font-weight:600;cursor:pointer;background:var(--glass);color:var(--txt);backdrop-filter:blur(8px);transition:all .2s}
    .btn:hover{border-color:var(--accent);box-shadow:0 0 10px var(--accent-g)}
    .btn.on{background:rgba(56,189,248,.14);border-color:var(--accent);color:var(--accent)}
    .btn-ok{background:linear-gradient(135deg,rgba(52,211,153,.18),rgba(52,211,153,.06));border-color:rgba(52,211,153,.4);color:var(--ok)}
    .btn-ok:hover{box-shadow:0 0 16px var(--ok-g);border-color:var(--ok)}
    .btn-bad{background:linear-gradient(135deg,rgba(248,113,113,.14),rgba(248,113,113,.04));border-color:rgba(248,113,113,.3);color:var(--bad)}
    .btn-ac{background:linear-gradient(135deg,rgba(56,189,248,.18),rgba(56,189,248,.06));border-color:rgba(56,189,248,.35);color:var(--accent)}
    .btn-fl{background:linear-gradient(135deg,rgba(192,132,252,.18),rgba(192,132,252,.06));border-color:rgba(192,132,252,.3);color:var(--file)}
    .btn-w{background:linear-gradient(135deg,rgba(251,191,36,.18),rgba(251,191,36,.06));border-color:rgba(251,191,36,.3);color:var(--warn)}
    .btn:disabled{opacity:.4;cursor:not-allowed}

    /* Grid */
    .gw{display:flex;flex-direction:column;align-items:center}
    .gc{display:grid;grid-template-columns:repeat(8,1fr);gap:4px;width:100%;max-width:430px}
    .c{aspect-ratio:1;border-radius:var(--rs);border:1px solid var(--border);background:rgba(10,14,26,.6);
      display:flex;flex-direction:column;align-items:center;justify-content:center;position:relative;cursor:default;transition:all .15s;min-height:46px}
    .c .co{font-size:8px;color:var(--dim);position:absolute;top:2px;left:3px;font-weight:500}
    .c .b{font-size:14px;line-height:1}
    .c .p{font-size:8px;color:var(--muted);font-weight:500}
    .c.safe{background:rgba(52,211,153,.1);border-color:rgba(52,211,153,.3)}
    .c.vis{background:rgba(56,189,248,.12);border-color:rgba(56,189,248,.4)}
    .c.mine{background:rgba(248,113,113,.18);border-color:rgba(248,113,113,.5)}
    .c.fc{background:rgba(192,132,252,.18);border-color:rgba(192,132,252,.5)}
    .c.ag{outline:2px solid var(--accent);outline-offset:-1px;z-index:2;box-shadow:0 0 12px var(--accent-g)}
    .c.mp{background:rgba(251,191,36,.08);border-color:rgba(251,191,36,.2)}
    .c.danger-zone{box-shadow:inset 0 0 12px rgba(248,113,113,.25)}
    .c.file-hot{box-shadow:inset 0 0 12px rgba(192,132,252,.3)}
    .c.bld{cursor:pointer}.c.bld:hover{border-color:var(--accent);box-shadow:0 0 10px var(--accent-g);transform:scale(1.04)}
    .c.bld.hm{background:rgba(248,113,113,.22);border-color:rgba(248,113,113,.6)}
    .c.bld.hf{background:rgba(192,132,252,.22);border-color:rgba(192,132,252,.6)}
    .c.bld.blk{opacity:.35;cursor:not-allowed}.c.bld.blk:hover{transform:none;border-color:var(--border);box-shadow:none}

    /* Tool palette */
    .tp{display:flex;gap:5px;justify-content:center;margin:10px 0 6px}
    .tbt{padding:7px 14px;border-radius:8px;border:1px solid var(--border);background:var(--glass);color:var(--muted);font-size:12px;font-weight:600;cursor:pointer;transition:all .2s;display:flex;align-items:center;gap:4px}
    .tbt:hover{border-color:var(--accent)}
    .tbt.am{background:rgba(248,113,113,.14);border-color:var(--bad);color:var(--bad)}
    .tbt.af{background:rgba(192,132,252,.14);border-color:var(--file);color:var(--file)}
    .tbt.ae{background:rgba(148,163,184,.1);border-color:var(--muted);color:var(--txt)}

    /* Builder status */
    .bs{display:flex;gap:8px;justify-content:center;flex-wrap:wrap;margin:8px 0;font-size:11.5px;color:var(--muted)}
    .bs .t{padding:3px 9px;border-radius:6px;font-weight:600;background:rgba(255,255,255,.03);border:1px solid var(--border)}
    .bs .t.ok{border-color:rgba(52,211,153,.3);color:var(--ok)}
    .bs .t.er{border-color:rgba(248,113,113,.3);color:var(--bad)}

    /* Layout */
    .ml{display:grid;grid-template-columns:460px 1fr;gap:14px;align-items:start}
    @media(max-width:1080px){.ml{grid-template-columns:1fr}}

    /* Stats */
    .sr{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-top:10px}
    .sc{background:rgba(10,14,26,.5);padding:7px 9px;border-radius:var(--rs);border:1px solid rgba(255,255,255,.04)}
    .sc .l{font-size:9.5px;color:var(--dim);font-weight:600;text-transform:uppercase;letter-spacing:.4px}
    .sc .v{font-size:13px;font-weight:700;color:var(--accent);margin-top:1px}

    /* Controls */
    .cb{display:flex;gap:7px;align-items:center;flex-wrap:wrap;padding:10px 14px;background:var(--glass);backdrop-filter:blur(12px);border:1px solid var(--border);border-radius:12px;margin-bottom:14px}
    .cb input[type=range]{flex:1;min-width:100px;accent-color:var(--accent)}
    .cb select{background:rgba(10,14,26,.6);border:1px solid var(--border);color:var(--txt);padding:5px 8px;border-radius:6px;font-size:11.5px}
    .cb label{font-size:11.5px;color:var(--muted);display:flex;align-items:center;gap:3px}
    .sl{font-size:11.5px;color:var(--muted);font-weight:600;min-width:76px}

    /* Agent Intelligence Panel */
    .aip{padding:14px;border-radius:var(--rs);margin-top:10px;
      background:linear-gradient(135deg,rgba(10,14,26,.7),rgba(15,23,42,.5));
      border:1px solid rgba(56,189,248,.1)}
    .aip-title{font-size:12px;font-weight:700;color:var(--accent);margin-bottom:8px;display:flex;align-items:center;gap:5px}
    .aip-row{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px}
    .aip-chip{padding:3px 8px;border-radius:6px;font-size:10.5px;font-weight:600;border:1px solid var(--border)}
    .aip-chip.mine-detected{background:rgba(248,113,113,.12);border-color:rgba(248,113,113,.3);color:#fca5a5}
    .aip-chip.safe-proven{background:rgba(52,211,153,.1);border-color:rgba(52,211,153,.25);color:#86efac}
    .aip-chip.file-cand{background:rgba(192,132,252,.1);border-color:rgba(192,132,252,.25);color:#d8b4fe}
    .aip-chip.tremor-on{background:rgba(251,191,36,.1);border-color:rgba(251,191,36,.25);color:#fde68a}
    .aip-chip.signal-info{background:rgba(56,189,248,.1);border-color:rgba(56,189,248,.2);color:#7dd3fc}
    .aip-meter{height:6px;border-radius:3px;background:rgba(255,255,255,.06);margin:4px 0;overflow:hidden}
    .aip-meter-fill{height:100%;border-radius:3px;transition:width .3s}

    /* Saved maps gallery */
    .map-gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:8px;margin-top:10px}
    .map-card{background:rgba(10,14,26,.5);border:1px solid var(--border);border-radius:var(--rs);padding:10px;cursor:pointer;transition:all .2s;text-align:center}
    .map-card:hover{border-color:var(--accent);box-shadow:0 0 12px var(--accent-g)}
    .map-card .mc-name{font-size:12px;font-weight:700;color:var(--txt);margin-bottom:4px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
    .map-card .mc-info{font-size:10px;color:var(--dim)}
    .map-card .mc-mini{display:grid;grid-template-columns:repeat(8,1fr);gap:1px;margin:6px auto 4px;width:56px;height:56px}
    .map-card .mc-mini .mc-cell{border-radius:1px;background:rgba(255,255,255,.06)}
    .map-card .mc-mini .mc-cell.mc-mine{background:rgba(248,113,113,.4)}
    .map-card .mc-mini .mc-cell.mc-file{background:rgba(192,132,252,.5)}
    .map-card .mc-actions{display:flex;gap:4px;justify-content:center;margin-top:6px}
    .map-card .mc-btn{font-size:9.5px;padding:2px 6px;border-radius:4px;border:1px solid var(--border);background:transparent;color:var(--muted);cursor:pointer;font-weight:600}
    .map-card .mc-btn:hover{border-color:var(--accent);color:var(--accent)}
    .map-card .mc-btn.del:hover{border-color:var(--bad);color:var(--bad)}

    /* JSON editor */
    .json-area{width:100%;min-height:100px;max-height:200px;background:rgba(10,14,26,.6);border:1px solid var(--border);border-radius:var(--rs);
      color:#cbd5e1;font-family:'JetBrains Mono','Fira Code',monospace;font-size:11px;padding:10px;resize:vertical}
    .json-area:focus{outline:none;border-color:var(--accent)}

    /* Upload */
    .ug{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:8px;margin:8px 0}
    .fb{background:rgba(10,14,26,.5);border:1px dashed rgba(148,163,184,.2);padding:10px;border-radius:var(--rs);transition:border-color .2s}
    .fb:hover{border-color:var(--accent)}
    .fb label{display:block;font-weight:600;font-size:11.5px;color:var(--accent);margin-bottom:5px}
    .fb input{width:100%;font-size:10.5px;color:var(--muted)}
    .fb .ht{font-size:10px;color:var(--dim);margin-top:3px}

    /* Tables */
    table{width:100%;border-collapse:collapse;font-size:11.5px}
    th,td{padding:6px 9px;border-bottom:1px solid rgba(255,255,255,.05);text-align:left}
    th{color:var(--dim);font-weight:600;font-size:10.5px;text-transform:uppercase;letter-spacing:.4px}
    .pill{display:inline-block;padding:2px 7px;border-radius:99px;font-size:10px;font-weight:700}
    .pill.CONTRADICTED{background:rgba(248,113,113,.14);color:#fca5a5}
    .pill.CONSISTENT{background:rgba(52,211,153,.14);color:#86efac}
    .pill.UNVERIFIED{background:rgba(148,163,184,.1);color:#cbd5e1}

    pre{background:rgba(10,14,26,.6);padding:12px;border-radius:var(--rs);border:1px solid rgba(255,255,255,.04);overflow:auto;max-height:300px;font-size:10.5px;line-height:1.5;color:#cbd5e1;font-family:'JetBrains Mono','Fira Code',monospace}

    .pg{display:grid;grid-template-columns:1fr 1fr;gap:14px}
    @media(max-width:900px){.pg{grid-template-columns:1fr}}
    .pg img{width:100%;border-radius:var(--rs);border:1px solid var(--border);background:white}

    .sb{padding:9px 14px;border-radius:var(--rs);font-size:12.5px;font-weight:600;text-align:center;margin-bottom:14px;border:1px solid var(--border)}
    .sb.ok{background:rgba(52,211,153,.07);border-color:rgba(52,211,153,.3);color:var(--ok)}
    .sb.bad{background:rgba(248,113,113,.07);border-color:rgba(248,113,113,.3);color:var(--bad)}
    .err{color:var(--bad);font-size:11.5px;margin-top:6px}
    .hidden{display:none!important}
    .spinner{display:inline-block;width:14px;height:14px;border:2px solid var(--border);border-top-color:var(--accent);border-radius:50%;animation:sp .7s linear infinite}
    @keyframes sp{to{transform:rotate(360deg)}}
    ::-webkit-scrollbar{width:5px;height:5px}::-webkit-scrollbar-track{background:transparent}
    ::-webkit-scrollbar-thumb{background:rgba(148,163,184,.18);border-radius:3px}
    summary{cursor:pointer;font-size:12.5px;font-weight:600;color:var(--accent);padding:6px 0}
  </style>
</head>
<body>
<div class="wrap">

  <div class="hdr">
    <h1>⚡ Operation DEAD DROP — Tactical Command Center</h1>
    <div class="sub"><code>ai/</code> Propositional DPLL + FOL Chaining &bull; <code>ml/</code> Classifier + DBSCAN + Trilateration &bull; <code>agent.py</code> + unmodified <code>sim.py</code></div>
  </div>

  <div class="tabs">
    <button class="tb on" id="t1b" onclick="stab('sim')">🎯 Tactical Simulator</button>
    <button class="tb" id="t2b" onclick="stab('ml')">📊 ML Benchmarks &amp; Plots</button>
  </div>

  <!-- ════ TAB 1: SIMULATOR ════ -->
  <div id="t1">
    <div class="modes">
      <button class="mb on-m" id="mmb" onclick="smod('m')">🛠️ Manual — Build &amp; Test</button>
      <button class="mb" id="mab" onclick="smod('a')">⚙️ Auto — Maps &amp; Upload</button>
      <button class="mb" id="mlb" onclick="smod('lib')">📚 My Maps Library</button>
    </div>

    <!-- ─── MANUAL MODE ─── -->
    <div id="pm">
      <div class="g">
        <div class="gt">🗺️ Manual Grid Builder — Click to Place Mines &amp; File</div>
        <div class="tp">
          <button class="tbt am" id="tM" onclick="stl('mine')">💣 Mine</button>
          <button class="tbt" id="tF" onclick="stl('file')">📄 File</button>
          <button class="tbt" id="tE" onclick="stl('erase')">🧹 Eraser</button>
        </div>
        <div class="bs" id="bstat"></div>
        <div class="gw"><div class="gc" id="bgrid"></div></div>
        <div style="display:flex;gap:7px;justify-content:center;margin-top:14px;flex-wrap:wrap;align-items:center">
          <select id="intelMode" style="background:rgba(10,14,26,.6);border:1px solid var(--border);color:var(--txt);padding:7px 10px;border-radius:8px;font-size:12px">
            <option value="matched">🧠 Matched ML Intel</option>
            <option value="noisy">🕶️ Blind (Noisy Fallback)</option>
          </select>
          <button class="btn btn-ok" id="brun" onclick="runM()">▶ Run Agent on This Map</button>
          <button class="btn btn-bad" onclick="clrB()">✕ Clear</button>
          <button class="btn btn-ac" onclick="rndB()">🎲 Randomize</button>
          <button class="btn btn-w" onclick="saveMapDialog()">💾 Save Map</button>
        </div>
        <div id="merr" class="err"></div>

        <!-- JSON Import/Export -->
        <details style="margin-top:12px">
          <summary>📋 Import / Export Map as JSON</summary>
          <div style="margin-top:8px">
            <textarea class="json-area" id="jsonArea" placeholder='{"mines":[[3,3],[5,5],[7,7]],"file":[4,6]}'></textarea>
            <div style="display:flex;gap:6px;margin-top:6px">
              <button class="btn btn-ac" onclick="importJSON()">📥 Import JSON</button>
              <button class="btn btn-fl" onclick="exportJSON()">📤 Export JSON</button>
              <button class="btn" onclick="copyJSON()">📋 Copy</button>
            </div>
            <div id="jsonErr" class="err"></div>
          </div>
        </details>
      </div>
    </div>

    <!-- ─── AUTO MODE ─── -->
    <div id="pa" class="hidden">
      <div class="g">
        <div class="gt">⚡ Quick Scenarios</div>
        <div style="display:flex;gap:7px;flex-wrap:wrap;margin-bottom:12px">
          <button class="btn on" id="bA" onclick="ldP('map_A')">Map A</button>
          <button class="btn" id="bB" onclick="ldP('map_B')">Map B</button>
          <button class="btn btn-ac" onclick="rndS()">🎲 Random Map</button>
        </div>
        <details>
          <summary>📁 Upload Custom Map JSON &amp; Intel CSVs</summary>
          <div class="ug">
            <div class="fb"><label>Map JSON</label><input type="file" id="uMJ" accept=".json"/><div class="ht">mines, file, actions</div></div>
            <div class="fb"><label>intel_live.csv</label><input type="file" id="uIL" accept=".csv"/><div class="ht">report_id,row,col,claim,…</div></div>
            <div class="fb"><label>sigint_pings.csv</label><input type="file" id="uSP" accept=".csv"/><div class="ht">ping_id,x,y</div></div>
            <div class="fb"><label>listening_posts.csv</label><input type="file" id="uLP" accept=".csv"/><div class="ht">post_id,row,col,foliage,…</div></div>
          </div>
          <div style="display:flex;gap:8px;align-items:center;margin-top:5px">
            <label style="font-size:11.5px;color:var(--muted)">Fallback:
              <select id="bms" style="margin-left:3px;background:rgba(10,14,26,.6);border:1px solid var(--border);color:var(--txt);padding:3px 7px;border-radius:5px;font-size:11.5px"><option value="map_A">map_A</option><option value="map_B">map_B</option></select>
            </label>
            <button class="btn btn-ok" onclick="subUp()">▶ Run Uploaded</button>
          </div>
          <div id="uErr" class="err"></div>
        </details>
      </div>
    </div>

    <!-- ─── MY MAPS LIBRARY ─── -->
    <div id="plib" class="hidden">
      <div class="g">
        <div class="gt">📚 My Maps Library — Saved Custom Maps</div>
        <div id="mapGallery" class="map-gallery"><div style="color:var(--dim);font-size:12px;grid-column:1/-1;text-align:center;padding:20px">Loading saved maps…</div></div>
      </div>
    </div>

    <!-- Save Map Modal -->
    <div id="saveModal" class="hidden" style="position:fixed;inset:0;z-index:100;display:flex;align-items:center;justify-content:center;background:rgba(0,0,0,.6);backdrop-filter:blur(6px)">
      <div class="g" style="width:360px;max-width:90vw">
        <div class="gt">💾 Save Map</div>
        <label style="font-size:12px;color:var(--muted)">Map Name:</label>
        <input id="saveNameInput" type="text" placeholder="My Custom Map" style="width:100%;padding:8px 10px;border-radius:8px;border:1px solid var(--border);background:rgba(10,14,26,.6);color:var(--txt);font-size:13px;margin:6px 0 12px"/>
        <div style="display:flex;gap:8px;justify-content:flex-end">
          <button class="btn" onclick="closeSaveModal()">Cancel</button>
          <button class="btn btn-ok" onclick="confirmSave()">Save</button>
        </div>
        <div id="saveErr" class="err"></div>
      </div>
    </div>

    <!-- Status Banner -->
    <div id="sBan" class="sb hidden"></div>

    <!-- Replay Section -->
    <div id="rSec" class="hidden">
      <div class="cb">
        <button class="btn" onclick="pSt()">◀</button>
        <button class="btn" id="plB" onclick="tPl()">▶ Play</button>
        <button class="btn" onclick="nSt()">▶</button>
        <input id="sli" type="range" min="0" max="0" value="0" oninput="gSt(+this.value)"/>
        <span class="sl" id="stL">Step 0</span>
        <select id="hM" onchange="ren()"><option value="both">Mine &amp; File</option><option value="mine">P(Mine)</option><option value="file">P(File)</option></select>
        <label><input type="checkbox" id="rM" checked onchange="ren()"/> Reveal</label>
      </div>

      <div class="ml">
        <div>
          <div class="g">
            <div class="gt">🗺️ 8×8 Tactical Grid (North ↑)</div>
            <div class="gw"><div class="gc" id="sG"></div></div>
            <div class="sr" id="sts"></div>
            <!-- Agent Intelligence Panel -->
            <div class="aip" id="aipanel">
              <div class="aip-title">🧠 Agent Intelligence</div>
              <div id="aipContent"></div>
            </div>
          </div>
          <div class="g">
            <div class="gt">📡 Scored Intel (Sensors Beat Intel)</div>
            <div style="max-height:200px;overflow:auto"><table><thead><tr><th>ID</th><th>Cell</th><th>Claim</th><th>Source</th><th>P(acc)</th><th>Status</th></tr></thead><tbody id="iT"></tbody></table></div>
          </div>
        </div>
        <div>
          <div class="g">
            <div class="gt">📍 Spatial ML — DBSCAN + Trilateration</div>
            <div id="spI" style="font-size:12px;color:#cbd5e1"></div>
          </div>
          <div class="g">
            <div class="gt">📜 Logic KB Trace &amp; Proofs</div>
            <pre id="tB">Waiting for mission data…</pre>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- ════ TAB 2: ML ════ -->
  <div id="t2" class="hidden">
    <div class="g"><div class="gt">🧪 5-Fold Stratified CV Results (intel_history.csv, N≈600)</div><div id="mTb">Loading…</div></div>
    <div class="pg">
      <div class="g"><div class="gt">📈 Classifier ROC &amp; Cost Thresholding</div><img src="/plots/ml_classifier_evaluation.png" alt="Classifier"/></div>
      <div class="g"><div class="gt">🌐 Calibration &amp; Spatial Fusion</div><img src="/plots/ml_spatial_fusion.png" alt="Spatial"/></div>
    </div>
  </div>

</div>

<script>
let D=null,CUR=0,TM=null;
let bM=new Set(),bF=null,cT='mine';
const BLK=new Set(['1,1','1,2','2,1']);

/* ═══ TABS ═══ */
function stab(t){
  E('t1').classList.toggle('hidden',t!=='sim');
  E('t2').classList.toggle('hidden',t!=='ml');
  E('t1b').classList.toggle('on',t==='sim');
  E('t2b').classList.toggle('on',t==='ml');
  if(t==='ml')ldML();
}

/* ═══ MODES ═══ */
function smod(m){
  E('pm').classList.toggle('hidden',m!=='m');
  E('pa').classList.toggle('hidden',m!=='a');
  E('plib').classList.toggle('hidden',m!=='lib');
  const mb=E('mmb'),ab=E('mab'),lb=E('mlb');
  mb.className='mb'+(m==='m'?' on-m':'');
  ab.className='mb'+(m==='a'?' on-a':'');
  lb.className='mb'+(m==='lib'?' on-m':'');
  if(m==='m')initB();
  if(m==='lib')ldMaps();
}

function E(id){return document.getElementById(id)}

/* ═══ TOOL ═══ */
function stl(t){
  cT=t;
  E('tM').className='tbt'+(t==='mine'?' am':'');
  E('tF').className='tbt'+(t==='file'?' af':'');
  E('tE').className='tbt'+(t==='erase'?' ae':'');
}

/* ═══ BUILDER ═══ */
function initB(){
  const g=E('bgrid');g.innerHTML='';
  for(let r=8;r>=1;r--)for(let c=1;c<=8;c++){
    const k=r+','+c,d=document.createElement('div');
    d.className='c bld';
    if(BLK.has(k))d.classList.add('blk');
    if(k==='1,1')d.classList.add('mp');
    d.dataset.k=k;
    d.addEventListener('click',()=>bClick(k));
    uBC(d,k);g.appendChild(d);
  }
  uBS();
}

function bClick(k){
  if(BLK.has(k)&&cT==='mine')return;
  if(cT==='mine'){
    if(bM.has(k))bM.delete(k);
    else{if(bF===k)bF=null;if(bM.size>=5)return;bM.add(k);}
  }else if(cT==='file'){
    if(bF===k)bF=null;else{if(bM.has(k))bM.delete(k);bF=k;}
  }else{bM.delete(k);if(bF===k)bF=null;}
  rfB();
}

function rfB(){const g=E('bgrid');for(const d of g.children)uBC(d,d.dataset.k);uBS();}

function uBC(d,k){
  d.classList.remove('hm','hf');let b='';
  if(k==='1,1')b='🏠';
  if(bM.has(k)){d.classList.add('hm');b='💣';}
  if(bF===k){d.classList.add('hf');b='📄';}
  d.innerHTML=`<span class="co">${k}</span><span class="b">${b}</span>`;
}

function uBS(){
  const n=bM.size,hf=bF!==null,mo=n>=3&&n<=5,rdy=mo&&hf;
  E('bstat').innerHTML=`
    <span class="t ${mo?'ok':'er'}">💣 Mines: ${n} ${mo?'✓':'(3–5)'}</span>
    <span class="t ${hf?'ok':'er'}">📄 File: ${hf?bF+' ✓':'not set'}</span>
    <span class="t ${rdy?'ok':'er'}">${rdy?'✅ Ready':'⚠️ Set items'}</span>`;
  const btn=E('brun');btn.disabled=!rdy;btn.style.opacity=rdy?'1':'.4';
}

function clrB(){bM.clear();bF=null;rfB();}

function rndB(){
  clrB();
  const cs=[];for(let r=1;r<=8;r++)for(let c=1;c<=8;c++)if(!BLK.has(r+','+c))cs.push(r+','+c);
  for(let i=cs.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[cs[i],cs[j]]=[cs[j],cs[i]];}
  const nm=3+Math.floor(Math.random()*3);
  for(let i=0;i<nm;i++)bM.add(cs[i]);bF=cs[nm];rfB();
}

/* ═══ JSON IMPORT/EXPORT ═══ */
function exportJSON(){
  if(bM.size===0&&!bF){E('jsonErr').textContent='Nothing to export.';return;}
  const obj={mines:[...bM].map(k=>k.split(',').map(Number)),file:bF?bF.split(',').map(Number):null};
  E('jsonArea').value=JSON.stringify(obj,null,2);E('jsonErr').textContent='';
}
function importJSON(){
  const je=E('jsonErr');je.textContent='';
  try{
    const obj=JSON.parse(E('jsonArea').value);
    if(!obj.mines||!obj.file)throw new Error("Need 'mines' and 'file' keys");
    clrB();
    for(const m of obj.mines){const k=m[0]+','+m[1];if(!BLK.has(k))bM.add(k);}
    bF=obj.file[0]+','+obj.file[1];rfB();
  }catch(e){je.textContent='Invalid JSON: '+e.message;}
}
function copyJSON(){
  exportJSON();
  const ta=E('jsonArea');ta.select();document.execCommand('copy');
  E('jsonErr').textContent='Copied!';setTimeout(()=>E('jsonErr').textContent='',1500);
}

/* ═══ SAVE MAP MODAL ═══ */
function saveMapDialog(){
  if(bM.size<3||bM.size>5||!bF){E('merr').textContent='Place 3–5 mines and 1 file first.';return;}
  E('merr').textContent='';
  E('saveModal').classList.remove('hidden');E('saveNameInput').focus();
}
function closeSaveModal(){E('saveModal').classList.add('hidden');E('saveErr').textContent='';}
async function confirmSave(){
  const name=E('saveNameInput').value.trim();
  if(!name){E('saveErr').textContent='Enter a name.';return;}
  const payload={name,mines:[...bM].map(k=>k.split(',').map(Number)),file:bF.split(',').map(Number)};
  try{
    const r=await fetch('/api/save_map',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const j=await r.json();
    if(!r.ok||j.error){E('saveErr').textContent=j.error||'Failed';return;}
    closeSaveModal();E('merr').textContent='';
    E('saveNameInput').value='';
  }catch(e){E('saveErr').textContent=e.message;}
}

let SAVED_MAPS=[];

/* ═══ MAPS LIBRARY ═══ */
async function ldMaps(){
  const r=await fetch('/api/list_maps');SAVED_MAPS=await r.json();
  const g=E('mapGallery');
  if(!SAVED_MAPS.length){g.innerHTML='<div style="color:var(--dim);font-size:12px;grid-column:1/-1;text-align:center;padding:20px">No saved maps yet. Build one in Manual mode and click 💾 Save Map!</div>';return;}
  g.innerHTML=SAVED_MAPS.map((m,idx)=>{
    let mini='';
    const mineSet=new Set(m.mines.map(x=>x[0]+','+x[1]));
    const fk=m.file[0]+','+m.file[1];
    for(let r=8;r>=1;r--)for(let c=1;c<=8;c++){
      const k=r+','+c;
      let cls='mc-cell';
      if(mineSet.has(k))cls+=' mc-mine';
      if(k===fk)cls+=' mc-file';
      mini+=`<div class="${cls}"></div>`;
    }
    return `<div class="map-card">
      <div class="mc-name">${esc(m.name)}</div>
      <div class="mc-mini">${mini}</div>
      <div class="mc-info">💣${m.mines.length} mines &bull; 📄(${m.file[0]},${m.file[1]})</div>
      <div class="mc-actions">
        <button class="mc-btn" onclick="loadMapIdx(${idx})">📂 Load</button>
        <button class="mc-btn" onclick="runSavedIdx(${idx})">▶ Run</button>
        <button class="mc-btn del" onclick="delMapIdx(${idx})">🗑️</button>
      </div>
    </div>`;
  }).join('');
}
function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');}

function loadMapIdx(idx){
  const m=SAVED_MAPS[idx];if(!m)return;
  clrB();
  for(const p of m.mines)bM.add(p[0]+','+p[1]);
  bF=m.file[0]+','+m.file[1];
  smod('m');rfB();
}

async function runSavedIdx(idx){
  const m=SAVED_MAPS[idx];if(!m)return;
  const payload={mines:m.mines,file:m.file,intel_mode:E('intelMode').value};
  const r=await fetch('/api/manual_run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const j=await r.json();
  if(!r.ok||j.error){alert('Error: '+(j.error||'Unknown'));return;}
  smod('m');clrB();
  for(const p of m.mines)bM.add(p[0]+','+p[1]);
  bF=m.file[0]+','+m.file[1];rfB();
  apD(j);
}

async function delMapIdx(idx){
  const m=SAVED_MAPS[idx];if(!m)return;
  if(!confirm('Delete map "'+m.name+'"?'))return;
  await fetch('/api/delete_map',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:m.name})});
  ldMaps();
}

/* ═══ RUN MANUAL ═══ */
async function runM(){
  const e=E('merr');e.textContent='';
  if(bM.size<3||bM.size>5||!bF){e.textContent='Place 3–5 mines and 1 file.';return;}
  const btn=E('brun');btn.innerHTML='<span class="spinner"></span> Running…';btn.disabled=true;
  try{
    const r=await fetch('/api/manual_run',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({mines:[...bM].map(k=>k.split(',').map(Number)),file:bF.split(',').map(Number),intel_mode:E('intelMode').value})});
    const j=await r.json();
    if(!r.ok||j.error)e.textContent='Error: '+(j.error||'');
    else apD(j);
  }catch(x){e.textContent='Network: '+x.message;}
  btn.innerHTML='▶ Run Agent on This Map';btn.disabled=false;btn.style.opacity='1';
}

/* ═══ AUTO ═══ */
async function ldP(n){
  E('uErr').textContent='';E('bA').classList.toggle('on',n==='map_A');E('bB').classList.toggle('on',n==='map_B');
  apD(await(await fetch('/api/run/'+n)).json());
}
async function rndS(){
  E('uErr').textContent='';E('bA').classList.remove('on');E('bB').classList.remove('on');
  apD(await(await fetch('/api/random')).json());
}
async function subUp(){
  const e=E('uErr');e.textContent='';
  const fd=new FormData();fd.append('base_map',E('bms').value);
  [['map_json','uMJ'],['intel_live','uIL'],['sigint_pings','uSP'],['listening_posts','uLP']].forEach(([f,id])=>{
    const x=E(id).files[0];if(x)fd.append(f,x);});
  const r=await fetch('/api/upload_run',{method:'POST',body:fd});
  const j=await r.json();
  if(!r.ok||j.error){e.textContent='Error: '+(j.error||'');return;}
  E('bA').classList.remove('on');E('bB').classList.remove('on');apD(j);
}

/* ═══ APPLY DATA ═══ */
function apD(d){
  if(TM){clearInterval(TM);TM=null;E('plB').textContent='▶ Play';}
  D=d;CUR=0;
  E('sli').max=D.steps.length-1;E('sli').value=0;
  E('tB').textContent=D.trace;E('rSec').classList.remove('hidden');
  const s=D.summary,ok=s.file_extracted&&s.agent_alive;
  const b=E('sBan');b.classList.remove('hidden','ok','bad');b.classList.add(ok?'ok':'bad');
  b.innerHTML=`${ok?'✅':'❌'} <b>${s.map}:</b> extracted=${s.file_extracted} &bull; alive=${s.agent_alive} &bull; actions=${s.actions_used} &bull; ${D.elapsed_s}s`;
  E('iT').innerHTML=D.reports.map(r=>`<tr><td>${r.report_id}</td><td>(${r.cell[0]},${r.cell[1]})</td><td>${r.claim}</td><td>${r.source}</td><td>${r.p_accurate.toFixed(3)}</td><td><span class="pill ${r.status}">${r.status}</span></td></tr>`).join('');
  const tt=D.top_trilat.map(t=>`(${t.cell[0]},${t.cell[1]}): ${(t.prob*100).toFixed(1)}%`).join(' &bull; ');
  E('spI').innerHTML=`<b>DBSCAN</b> eps=${D.sigint.best_eps}, clusters=${D.sigint.n_clusters}, noise=${D.sigint.n_noise}<br/><b>Trilateration:</b> ${tt}`;
  ren();
}

/* ═══ REPLAY ═══ */
function gSt(i){if(!D)return;CUR=Math.max(0,Math.min(D.steps.length-1,i));E('sli').value=CUR;ren();}
function pSt(){gSt(CUR-1);}
function nSt(){gSt(CUR+1);}
function tPl(){
  if(TM){clearInterval(TM);TM=null;E('plB').textContent='▶ Play';}
  else{E('plB').textContent='⏸';TM=setInterval(()=>{if(CUR>=D.steps.length-1){tPl();return;}gSt(CUR+1);},320);}
}

/* ═══ RENDER ═══ */
function ren(){
  if(!D)return;
  const st=D.steps[CUR];
  E('stL').textContent=`Step ${CUR} / ${D.steps.length-1}`;
  const rv=E('rM').checked,hm=E('hM').value;
  const vis=new Set(st.visited.map(p=>p[0]+','+p[1]));
  const saf=new Set(st.proven_safe.map(p=>p[0]+','+p[1]));
  const mn=new Set(st.proven_mines.map(p=>p[0]+','+p[1]));
  const tM=new Set(D.mines.map(p=>p[0]+','+p[1]));
  const fK=D.file[0]+','+D.file[1],aK=st.pos[0]+','+st.pos[1];

  const g=E('sG');g.innerHTML='';
  for(let r=8;r>=1;r--)for(let c=1;c<=8;c++){
    const k=r+','+c,d=document.createElement('div');
    d.className='c';
    if(saf.has(k))d.classList.add('safe');
    if(vis.has(k))d.classList.add('vis');
    if(mn.has(k)||(rv&&tM.has(k)))d.classList.add('mine');
    if(rv&&k===fK)d.classList.add('fc');
    if(k===aK)d.classList.add('ag');
    if(r===1&&c===1)d.classList.add('mp');
    // danger zone: high mine probability
    const pm=st.mine_belief[k]||0;
    if(pm>=0.3&&!saf.has(k)&&!vis.has(k))d.classList.add('danger-zone');
    // file hotspot
    const pf=st.file_belief[k]||0;
    if(pf>=0.1&&!vis.has(k))d.classList.add('file-hot');

    let b='';
    if(k===aK)b='🤖';
    else if(rv&&k===fK)b='📄';
    else if(mn.has(k)||(rv&&tM.has(k)))b='💣';
    else if(r===1&&c===1)b='🏠';

    let pt='';
    if(hm==='file')pt=pf>=.01?`F:${(pf*100).toFixed(0)}%`:'';
    else if(hm==='mine')pt=!saf.has(k)?`M:${(pm*100).toFixed(0)}%`:'0%';
    else pt=pf>=.05?`F:${(pf*100).toFixed(0)}%`:(pm>=.05&&!saf.has(k)?`M:${(pm*100).toFixed(0)}%`:'');

    d.innerHTML=`<span class="co">${r},${c}</span><span class="b">${b}</span><span class="p">${pt}</span>`;
    g.appendChild(d);
  }

  E('sts').innerHTML=`
    <div class="sc"><div class="l">Position</div><div class="v">(${st.pos[0]},${st.pos[1]})</div></div>
    <div class="sc"><div class="l">Action</div><div class="v">${st.action}</div></div>
    <div class="sc"><div class="l">Result</div><div class="v">${st.last_result}</div></div>
    <div class="sc"><div class="l">Tremor / Signal</div><div class="v">${st.tremor} / ${st.signal}</div></div>
    <div class="sc"><div class="l">Has File / Left</div><div class="v">${st.has_file} / ${st.actions_left}</div></div>
    <div class="sc"><div class="l">File Candidates</div><div class="v">${st.file_candidates.length}</div></div>`;

  // Agent Intelligence Panel
  renderAIP(st,saf,mn,vis);
}

function renderAIP(st,saf,mn,vis){
  const nMines=mn.size, nSafe=saf.size, nVis=vis.size, nFC=st.file_candidates.length;
  const explored=Math.round(nVis/64*100);
  const minesFound=nMines, totalMines=D.mines.length;
  const mineProgress=Math.round(minesFound/totalMines*100);

  // Determine agent state
  let agentState='🔍 Exploring';
  if(st.has_file)agentState='🏃 Returning to MP with file';
  else if(st.last_result==='FOUND_FILE')agentState='📄 FILE FOUND!';
  else if(st.last_result==='EXTRACTED')agentState='🎉 MISSION COMPLETE';
  else if(nFC<=3&&nFC>0)agentState='🎯 Narrowing file location';
  else if(st.tremor)agentState='⚠️ Tremor detected — danger nearby!';

  let dangerCells=[],fileCells=[];
  for(let r=1;r<=8;r++)for(let c=1;c<=8;c++){
    const k=r+','+c,pm=st.mine_belief[k]||0,pf=st.file_belief[k]||0;
    if(pm>=0.3&&!saf.has(k))dangerCells.push({k,p:pm});
    if(pf>=0.08)fileCells.push({k,p:pf});
  }
  dangerCells.sort((a,b)=>b.p-a.p);
  fileCells.sort((a,b)=>b.p-a.p);

  let html=`
    <div style="font-size:13px;font-weight:700;margin-bottom:8px;color:${st.has_file?'var(--ok)':st.tremor?'var(--warn)':'var(--txt)'}">${agentState}</div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:8px">
      <div>
        <div style="font-size:10px;color:var(--dim);font-weight:600;margin-bottom:3px">MINES IDENTIFIED (${minesFound}/${totalMines})</div>
        <div class="aip-meter"><div class="aip-meter-fill" style="width:${mineProgress}%;background:linear-gradient(90deg,var(--bad),#fbbf24)"></div></div>
      </div>
      <div>
        <div style="font-size:10px;color:var(--dim);font-weight:600;margin-bottom:3px">MAP EXPLORED (${explored}%)</div>
        <div class="aip-meter"><div class="aip-meter-fill" style="width:${explored}%;background:linear-gradient(90deg,var(--accent),var(--ok))"></div></div>
      </div>
    </div>`;

  if(mn.size>0){
    html+=`<div style="font-size:10px;color:var(--dim);font-weight:600;margin-bottom:4px">🚨 CONFIRMED MINES</div><div class="aip-row">`;
    for(const k of mn)html+=`<span class="aip-chip mine-detected">💣 (${k})</span>`;
    html+=`</div>`;
  }
  if(dangerCells.length>0){
    html+=`<div style="font-size:10px;color:var(--dim);font-weight:600;margin-bottom:4px;margin-top:4px">⚠️ DANGER ZONES</div><div class="aip-row">`;
    for(const d of dangerCells.slice(0,6))html+=`<span class="aip-chip tremor-on">(${d.k}) ${(d.p*100).toFixed(0)}%</span>`;
    html+=`</div>`;
  }
  if(fileCells.length>0&&!st.has_file){
    html+=`<div style="font-size:10px;color:var(--dim);font-weight:600;margin-bottom:4px;margin-top:4px">📄 FILE HOTSPOTS</div><div class="aip-row">`;
    for(const f of fileCells.slice(0,6))html+=`<span class="aip-chip file-cand">(${f.k}) ${(f.p*100).toFixed(0)}%</span>`;
    html+=`</div>`;
  }
  if(st.tremor)html+=`<div class="aip-row" style="margin-top:4px"><span class="aip-chip tremor-on">🔊 TREMOR at (${st.pos[0]},${st.pos[1]})</span></div>`;
  if(st.signal!=='NONE')html+=`<div class="aip-row"><span class="aip-chip signal-info">📡 Signal: ${st.signal} (file nearby)</span></div>`;

  html+=`<div style="display:flex;gap:12px;margin-top:6px;font-size:10px;color:var(--dim)">
    <span>✅ ${nSafe} safe</span><span>👁️ ${nVis} visited</span><span>🎯 ${nFC} file candidates</span></div>`;
  E('aipContent').innerHTML=html;
}

/* ═══ ML ═══ */
async function ldML(){
  const m=await(await fetch('/api/ml_summary')).json();
  let rows='';
  for(const[n,v]of Object.entries(m.clf_results)){
    const s=n===m.best_clf_name?' ⭐':'';
    rows+=`<tr><td><b>${n}${s}</b></td><td>${v.roc_auc.toFixed(4)} [${v.roc_auc_ci95[0].toFixed(3)},${v.roc_auc_ci95[1].toFixed(3)}]</td><td>${v.pr_auc.toFixed(4)}</td><td>${v.brier.toFixed(4)}</td><td>${v.f1_at_05.toFixed(4)}</td><td>${v.acc_at_05.toFixed(4)}</td></tr>`;
  }
  const t=m.thresh_info;let rr='';
  for(const[n,v]of Object.entries(m.reg_results))rr+=`<tr><td>${n}</td><td>${v.rmse.toFixed(4)}</td><td>${v.mae.toFixed(4)}</td><td>${v.r2.toFixed(4)}</td></tr>`;
  E('mTb').innerHTML=`<table><thead><tr><th>Classifier</th><th>ROC-AUC (95%CI)</th><th>PR-AUC</th><th>Brier</th><th>F1@.5</th><th>Acc@.5</th></tr></thead><tbody>${rows}</tbody></table>
    <p style="font-size:11.5px;color:#cbd5e1;margin:10px 0"><b>Cost Thresholds:</b> τ*=${t.empirical_tau.toFixed(2)} (cost ${t.min_expected_cost.toFixed(3)} vs ${t.cost_at_05.toFixed(3)}@0.50) | Analytical=${t.analytical_tau.toFixed(3)} | CLEAR=${t.tau_clear.toFixed(3)}, MINE=${t.tau_mine.toFixed(3)}, FILE=${t.tau_file.toFixed(3)}</p>
    <table><thead><tr><th>Regressor (${m.best_reg_name})</th><th>RMSE</th><th>MAE</th><th>R²</th></tr></thead><tbody>${rr}</tbody></table>`;
}

/* ═══ INIT ═══ */
initB();rndB();
</script>
</body>
</html>
"""


# ═══════════════════════════════════════════════════════════════
#  Flask Routes
# ═══════════════════════════════════════════════════════════════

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
        (r, c) for r in range(1, 9) for c in range(1, 9)
        if (r, c) not in ((1, 1), (1, 2), (2, 1))
    ]
    n_mines = rng.choice([3, 4, 5])
    picked = rng.sample(candidates, n_mines + 1)
    mines_list = [list(x) for x in picked[:n_mines]]
    file_list = list(picked[-1])
    payload = {
        "size": 8, "mp": [1, 1],
        "mines": mines_list,
        "file": file_list, "actions": 100,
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
            "size": 8, "mp": [1, 1],
            "mines": [list(m) for m in mines],
            "file": list(file_pos), "actions": 100,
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
    def read_opt(field):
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


# ─── Custom Map Persistence ───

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
        safe_name = "".join(c if c.isalnum() or c in (' ', '-', '_') else '_' for c in name)[:60]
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
                    data = json.load(f)
                maps.append(data)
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


@app.route("/plots/<path:filename>")
def serve_plot(filename: str):
    return send_from_directory(os.path.join(ROOT_DIR, "ml", "plots"), filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8765, debug=False, use_reloader=False)
