"""
app.py - Flask Web Interface for PTZ Camera Control + Face Inference + STT
Run: python app.py
Open http://<board-ip>:5000 in your browser.

Layout:
  Top row    : Live camera feed (left) | Detection console (right)
  Bottom row : PTZ controls (left)     | PTZ status + Patrol (right)
"""

import os

# ── Must be set before any ultralytics/YOLO import ───────────────────────────
# Prevents Ultralytics from trying to write config to a read-only directory
os.environ["YOLO_CONFIG_DIR"] = os.path.expanduser("~/camera-project/.yolo_config")
os.makedirs(os.path.expanduser("~/camera-project/.yolo_config"), exist_ok=True)

import json
import re
import threading
import time
from datetime import datetime
from flask import Flask, jsonify, request, make_response, Response

from onvif_controller import ONVIFController, discover_cameras
from patrol import PatrolManager
from inference import InferenceManager
from stt import STTManager

app       = Flask(__name__)
ctrl      = None
patrol    = None
inference = InferenceManager()
stt       = STTManager()
_lock     = threading.Lock()

WEB_HOST = "0.0.0.0"
WEB_PORT = 5000

# MJPEG stream state
_stream_cap  = None
_stream_lock = threading.Lock()
_stream_rtsp = ""


# -----------------------------------------------------------------------------
#  MJPEG helpers
# -----------------------------------------------------------------------------

def _open_stream(rtsp_url):
    """Open the RTSP capture in a background thread."""
    import cv2
    global _stream_cap, _stream_rtsp

    def _open():
        global _stream_cap, _stream_rtsp
        cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        with _stream_lock:
            if _stream_cap is not None:
                _stream_cap.release()
            _stream_cap  = cap
            _stream_rtsp = rtsp_url

    t = threading.Thread(target=_open, daemon=True)
    t.start()


def _mjpeg_frames():
    """Yield MJPEG frames. Waits up to 10s for the capture to become ready."""
    import cv2
    global _stream_cap, _stream_rtsp

    # Wait up to 10s for the background open thread to finish
    for _ in range(100):
        with _stream_lock:
            ready = _stream_cap is not None and _stream_cap.isOpened()
        if ready:
            break
        time.sleep(0.1)

    BOUNDARY = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"

    while True:
        with _stream_lock:
            cap = _stream_cap

        if cap is None or not cap.isOpened():
            if _stream_rtsp:
                _open_stream(_stream_rtsp)
            time.sleep(1)
            continue

        ret, frame = cap.read()

        if not ret:
            if _stream_rtsp:
                _open_stream(_stream_rtsp)
            time.sleep(1)
            continue

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 55])
        if not ok:
            continue

        yield BOUNDARY + buf.tobytes() + b"\r\n"
        time.sleep(0.05)  # ~20fps


# -----------------------------------------------------------------------------
#  HTML
# -----------------------------------------------------------------------------

HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="Cache-Control" content="no-store, no-cache, must-revalidate">
<meta http-equiv="Pragma" content="no-cache">
<meta http-equiv="Expires" content="0">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PTZ Camera Control</title>
<style>
  :root {
    --bg:#0f1117; --surface:#1a1d27; --border:#2a2d3a;
    --accent:#4f8ef7; --accent2:#e05c5c; --text:#e2e4ed;
    --muted:#6b7280; --success:#34d399; --warn:#f59e0b;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:var(--bg);color:var(--text);font-family:'Segoe UI',system-ui,sans-serif;min-height:100vh}

  header{background:var(--surface);border-bottom:1px solid var(--border);padding:.85rem 1.5rem;display:flex;align-items:center;gap:.75rem;flex-wrap:wrap}
  header h1{font-size:1rem;font-weight:600}
  .badge{font-size:.7rem;padding:2px 8px;border-radius:99px;background:var(--border);color:var(--muted)}
  .badge.on{background:#1a3a2a;color:var(--success)}
  .badge.warn{background:#2a1f0a;color:var(--warn)}

  .container{max-width:1300px;margin:0 auto;padding:1.25rem;display:flex;flex-direction:column;gap:1.25rem}
  .row{display:grid;gap:1.25rem}
  .row-top{grid-template-columns:1fr 1fr}
  .row-bottom{grid-template-columns:1fr 1fr}
  @media(max-width:800px){.row-top,.row-bottom{grid-template-columns:1fr}}

  .card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:1.25rem}
  .card h2{font-size:.8rem;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin-bottom:.9rem}

  /* Picker */
  #picker-overlay{position:fixed;inset:0;background:rgba(0,0,0,.88);display:flex;align-items:center;justify-content:center;z-index:1000}
  #picker-overlay.hidden{display:none}
  .picker-box{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:2rem;width:min(480px,92vw)}
  .picker-box h2{font-size:1rem;font-weight:600;margin-bottom:.4rem}
  .picker-box p{font-size:.82rem;color:var(--muted);margin-bottom:1.25rem}
  .cam-list{list-style:none;display:flex;flex-direction:column;gap:8px;margin-bottom:1.25rem;max-height:260px;overflow-y:auto}
  .cam-item{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:.65rem .9rem;cursor:pointer;transition:border-color .15s}
  .cam-item:hover{border-color:var(--accent)}
  .cam-item.selected{border-color:var(--accent);background:#0e1a2e}
  .cam-item .cam-addr{font-size:.82rem;font-weight:500}
  .cam-item .cam-type{font-size:.72rem;color:var(--muted)}
  .picker-creds{display:grid;grid-template-columns:1fr 1fr;gap:.5rem;margin-bottom:1rem}
  .picker-creds input{background:var(--bg);border:1px solid var(--border);color:var(--text);padding:.4rem .6rem;border-radius:6px;font-size:.82rem;width:100%}
  .picker-creds input:focus{outline:none;border-color:var(--accent)}
  .picker-creds label{font-size:.72rem;color:var(--muted);display:block;margin-bottom:3px}
  .scan-status{font-size:.78rem;color:var(--muted);min-height:1.2em;margin-bottom:.75rem}

  /* Live feed */
  .feed-wrap{width:100%;aspect-ratio:16/9;background:#000;border-radius:8px;overflow:hidden;position:relative}
  .feed-wrap img{width:100%;height:100%;object-fit:contain;display:block}
  .feed-label{position:absolute;bottom:.5rem;left:.5rem;background:rgba(0,0,0,.6);color:var(--success);font-size:.7rem;padding:2px 8px;border-radius:99px}

  /* Console */
  .console{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:.75rem;height:320px;overflow-y:auto;font-family:'Courier New',monospace;font-size:.76rem;line-height:1.65}
  .console-entry{padding:2px 0;border-bottom:1px solid #1a1d27}
  .console-entry .ts{color:var(--muted);margin-right:.4rem}
  .console-entry.face .icon{color:var(--success)}
  .console-entry.no-face .icon{color:#444}
  .console-entry.error .icon{color:var(--accent2)}
  .console-entry.info .icon{color:var(--accent)}
  .console-entry.transcript .icon{color:var(--warn)}
  .console-controls{display:flex;gap:.5rem;margin-bottom:.75rem;align-items:center;flex-wrap:wrap}
  .inf-status{font-size:.75rem;color:var(--muted);margin-left:auto}
  .inf-status.running{color:var(--success)}

  /* D-pad */
  .dpad{display:grid;grid-template-columns:repeat(3,54px);grid-template-rows:repeat(3,54px);gap:5px;margin:0 auto 1rem;width:fit-content}
  .dpad button{width:54px;height:54px;border:1px solid var(--border);background:var(--bg);color:var(--text);border-radius:9px;font-size:1.2rem;cursor:pointer;user-select:none;-webkit-user-select:none;touch-action:none;transition:background .1s}
  .dpad button:hover{background:#1e2d4a;border-color:var(--accent)}
  .dpad button.pressing{background:var(--accent);border-color:var(--accent)}
  .dpad .center{background:var(--border);font-size:.72rem;color:var(--muted)}
  .dpad .center:hover{background:#333649;border-color:var(--border)}

  .zoom-row{display:flex;gap:8px;justify-content:center;margin-bottom:1rem}
  .zoom-row button{flex:1;padding:.5rem;border:1px solid var(--border);background:var(--bg);color:var(--text);border-radius:8px;cursor:pointer;font-size:.9rem;user-select:none;touch-action:none}
  .zoom-row button:hover,.zoom-row button.pressing{background:var(--accent);border-color:var(--accent)}

  .slider-row{display:flex;align-items:center;gap:.75rem;font-size:.8rem;color:var(--muted)}
  .slider-row input[type=range]{flex:1;accent-color:var(--accent)}

  .status-bar{display:flex;gap:1.25rem;flex-wrap:wrap;font-size:.82rem;margin-bottom:1.25rem}
  .status-bar span{color:var(--muted)}
  .status-bar strong{color:var(--text)}
  .patrol-row{display:flex;gap:.5rem;flex-wrap:wrap}

  .btn{padding:.45rem 1rem;border:none;border-radius:7px;cursor:pointer;font-size:.82rem;font-weight:500;transition:opacity .15s}
  .btn:hover{opacity:.85}
  .btn-primary{background:var(--accent);color:#fff}
  .btn-danger{background:var(--accent2);color:#fff}
  .btn-muted{background:var(--border);color:var(--text)}
  .btn-success{background:#1a5c3a;color:var(--success);border:1px solid var(--success)}

  #toast{position:fixed;bottom:1.5rem;right:1.5rem;background:var(--surface);border:1px solid var(--border);color:var(--text);padding:.6rem 1.1rem;border-radius:8px;font-size:.82rem;opacity:0;transition:opacity .3s;pointer-events:none;z-index:999}
  #toast.show{opacity:1}
</style>
</head>
<body>

<!-- Picker -->
<div id="picker-overlay">
  <div class="picker-box">
    <h2>📷 Select a Camera</h2>
    <p>Scanning your network for ONVIF cameras…</p>
    <div class="scan-status" id="scan-status">Scanning…</div>
    <ul class="cam-list" id="cam-list"></ul>
    <div class="picker-creds">
      <div><label>Username</label><input id="cred-user" value="admin"/></div>
      <div><label>Password</label><input id="cred-pass" type="password" value="admin"/></div>
    </div>
    <div style="display:flex;gap:.5rem">
      <button class="btn btn-muted" style="flex:1" onclick="runScan()">🔄 Scan Again</button>
      <button class="btn btn-primary" style="flex:2" id="connect-btn" onclick="connectCamera()" disabled>Connect</button>
    </div>
  </div>
</div>

<!-- Header -->
<header>
  <h1>📷 PTZ Camera Control</h1>
  <span class="badge on" id="cam-badge">not connected</span>
  <span class="badge" id="patrol-badge">patrol off</span>
  <span class="badge" id="inference-badge">detection off</span>
  <button class="btn btn-muted" style="margin-left:auto;font-size:.75rem;padding:.3rem .7rem" onclick="showPicker()">⇄ Switch Camera</button>
</header>

<div class="container">

  <!-- Top row -->
  <div class="row row-top">

    <div class="card">
      <h2>Live Feed</h2>
      <div class="feed-wrap">
        <img id="live-feed" src="" alt="No stream">
        <span class="feed-label" id="feed-label">No camera</span>
      </div>
    </div>

    <div class="card" style="display:flex;flex-direction:column">
      <h2>Detection Console</h2>
      <div class="console-controls">
        <button class="btn btn-success" id="btn-face" onclick="startInference()">👤 Face Detection</button>
        <button class="btn btn-primary" id="btn-stt"  onclick="startSTT()">🎤 Speech to Text</button>
        <button class="btn btn-danger"  id="btn-stop" onclick="stopAll()">■ Stop</button>
        <button class="btn btn-muted"   onclick="clearConsole()">🗑 Clear</button>
        <span class="inf-status" id="inf-status">Idle</span>
      </div>
      <div class="console" id="console">
        <div class="console-entry info">
          <span class="ts">--:--:--</span>
          <span class="icon">ℹ</span>
          <span> Connect a camera and press Start to begin.</span>
        </div>
      </div>
    </div>

  </div>

  <!-- Bottom row -->
  <div class="row row-bottom">

    <div class="card">
      <h2>PTZ Control</h2>
      <div class="dpad" id="dpad">
        <button data-pan="-1" data-tilt="1">↖</button>
        <button data-pan="0"  data-tilt="1">▲</button>
        <button data-pan="1"  data-tilt="1">↗</button>
        <button data-pan="-1" data-tilt="0">◀</button>
        <button class="center" id="home-btn">⌂</button>
        <button data-pan="1"  data-tilt="0">▶</button>
        <button data-pan="-1" data-tilt="-1">↙</button>
        <button data-pan="0"  data-tilt="-1">▼</button>
        <button data-pan="1"  data-tilt="-1">↘</button>
      </div>
      <div class="zoom-row">
        <button id="zoom-out">🔍−</button>
        <button id="zoom-in">🔍+</button>
      </div>
      <div class="slider-row">
        <span>Speed</span>
        <input type="range" id="speed" min="0.05" max="1.0" step="0.05" value="0.4">
        <span id="speed-val">0.40</span>
      </div>
    </div>

    <div class="card">
      <h2>PTZ Status</h2>
      <div class="status-bar">
        <div><span>Pan </span><strong id="s-pan">—</strong></div>
        <div><span>Tilt </span><strong id="s-tilt">—</strong></div>
        <div><span>Zoom </span><strong id="s-zoom">—</strong></div>
        <div><span>Patrol </span><strong id="s-patrol">—</strong></div>
      </div>
      <h2>Patrol</h2>
      <div class="patrol-row">
        <button class="btn btn-success" onclick="startPatrol()">▶ Start Patrol</button>
        <button class="btn btn-danger"  onclick="stopPatrol()">■ Stop Patrol</button>
      </div>
    </div>

  </div>
</div>
<div id="toast"></div>

<script>
function toast(msg, ms=2500) {
  const t = document.getElementById('toast');
  t.textContent = msg; t.classList.add('show');
  clearTimeout(t._tid);
  t._tid = setTimeout(() => t.classList.remove('show'), ms);
}

async function api(path, method='GET', body=null) {
  const opts = { method, headers: {'Content-Type':'application/json'} };
  if (body) opts.body = JSON.stringify(body);
  try { const r = await fetch(path, opts); return r.json(); }
  catch(e) { return { error: e.message }; }
}

// --- Picker ---
let selectedCamera = null;

function showPicker() {
  document.getElementById('picker-overlay').classList.remove('hidden');
  runScan();
}

async function runScan() {
  selectedCamera = null;
  document.getElementById('connect-btn').disabled = true;
  document.getElementById('scan-status').textContent = 'Scanning… (up to 10s)';
  document.getElementById('cam-list').innerHTML =
    '<li style="color:var(--muted);font-size:.82rem;padding:.5rem">Searching…</li>';
  const r = await api('/api/discover');
  if (r.error) { document.getElementById('scan-status').textContent = 'Error: ' + r.error; return; }
  const cameras = r.cameras || [];
  document.getElementById('scan-status').textContent =
    cameras.length ? `Found ${cameras.length} camera(s).` : 'No cameras found.';
  const list = document.getElementById('cam-list');
  if (!cameras.length) {
    list.innerHTML = '<li style="color:var(--muted);font-size:.82rem;padding:.5rem">No ONVIF cameras discovered.</li>';
    return;
  }
  list.innerHTML = cameras.map((cam, i) => `
    <li class="cam-item" onclick="selectCamera(${i})" id="cam-opt-${i}">
      <div class="cam-addr">${cam.xaddrs[0] || '—'}</div>
      <div class="cam-type">${cam.types.join(', ') || 'ONVIF Device'}</div>
    </li>`).join('');
  window._cams = cameras;
}

function selectCamera(i) {
  document.querySelectorAll('.cam-item').forEach(el => el.classList.remove('selected'));
  document.getElementById('cam-opt-' + i).classList.add('selected');
  selectedCamera = window._cams[i];
  document.getElementById('connect-btn').disabled = false;
}

async function connectCamera() {
  if (!selectedCamera) return;
  const xaddr = selectedCamera.xaddrs[0];
  const user  = document.getElementById('cred-user').value.trim() || 'admin';
  const pass  = document.getElementById('cred-pass').value;
  document.getElementById('connect-btn').textContent = 'Connecting…';
  document.getElementById('connect-btn').disabled    = true;
  const r = await api('/api/connect', 'POST', { xaddr, user, pass });
  document.getElementById('connect-btn').textContent = 'Connect';
  document.getElementById('connect-btn').disabled    = false;
  if (r.ok) {
    document.getElementById('picker-overlay').classList.add('hidden');
    document.getElementById('cam-badge').textContent = r.host;
    const feed = document.getElementById('live-feed');
    feed.src   = '/api/video_feed?' + Date.now();
    document.getElementById('feed-label').textContent = 'LIVE';
    toast('Connected to ' + r.host);
    consoleLog('info', 'Connected to ' + r.host);
    refreshStatus();
  } else {
    document.getElementById('scan-status').textContent = 'Error: ' + (r.error || 'Failed');
    toast('Error: ' + (r.error || 'Connection failed'), 4000);
  }
}

// --- PTZ hold ---
let _ptzActive = false;
function getSpeed() { return parseFloat(document.getElementById('speed').value); }

async function ptzStart(pan, tilt, zoom) {
  if (_ptzActive) return;
  _ptzActive = true;
  const s = getSpeed();
  await api('/api/ptz/start', 'POST', { pan: pan*s, tilt: tilt*s, zoom: zoom*s });
}

async function ptzStop() {
  if (!_ptzActive) return;
  _ptzActive = false;
  await api('/api/ptz/stop', 'POST');
}

function bindHold(el, pan, tilt, zoom=0) {
  const start = e => { e.preventDefault(); el.classList.add('pressing'); ptzStart(pan, tilt, zoom); };
  const stop  = e => { el.classList.remove('pressing'); ptzStop(); };
  el.addEventListener('mousedown',   start);
  el.addEventListener('touchstart',  start, { passive: false });
  el.addEventListener('mouseup',     stop);
  el.addEventListener('mouseleave',  stop);
  el.addEventListener('touchend',    stop);
  el.addEventListener('touchcancel', stop);
}

document.querySelectorAll('#dpad button[data-pan]').forEach(btn =>
  bindHold(btn, parseFloat(btn.dataset.pan), parseFloat(btn.dataset.tilt), 0)
);
document.getElementById('home-btn').addEventListener('click', async () => {
  await api('/api/ptz/home', 'POST');
  toast('Moved to home');
  refreshStatus();
});
bindHold(document.getElementById('zoom-out'), 0, 0, -1);
bindHold(document.getElementById('zoom-in'),  0, 0,  1);
document.getElementById('speed').addEventListener('input', e =>
  document.getElementById('speed-val').textContent = parseFloat(e.target.value).toFixed(2)
);
window.addEventListener('blur', () => ptzStop());

// --- Patrol ---
async function startPatrol() {
  const r = await api('/api/patrol/start', 'POST');
  toast(r.ok ? 'Patrol started' : 'Error: ' + (r.error || 'Failed'));
}
async function stopPatrol() {
  await api('/api/patrol/stop', 'POST');
  toast('Patrol stopped');
}

// --- Console ---
const consoleEl = document.getElementById('console');
let _cnt = 0;
const MAX = 200;

function consoleLog(type, text, ts=null) {
  const icons = { face:'👤', no_face:'—', error:'⚠', info:'ℹ', transcript:'🎤' };
  const div = document.createElement('div');
  div.className = 'console-entry ' + type;
  div.innerHTML = '<span class="ts">' + (ts || new Date().toTimeString().slice(0,8)) + '</span>'
                + '<span class="icon">' + (icons[type]||'•') + '</span> <span>' + text + '</span>';
  consoleEl.appendChild(div);
  if (++_cnt > MAX) { consoleEl.removeChild(consoleEl.firstChild); _cnt--; }
  consoleEl.scrollTop = consoleEl.scrollHeight;
}

function clearConsole() { consoleEl.innerHTML = ''; _cnt = 0; }

// --- Mode state ---
let _activeMode = null;  // 'face' | 'stt' | null
let evtSource   = null;

function _setMode(mode) {
  _activeMode = mode;
  const faceBtn = document.getElementById('btn-face');
  const sttBtn  = document.getElementById('btn-stt');
  if (mode === 'face') {
    faceBtn.disabled = true;
    sttBtn.disabled  = false;
    document.getElementById('inference-badge').textContent = '● detecting';
    document.getElementById('inference-badge').className   = 'badge on';
    document.getElementById('inf-status').textContent      = 'Face Detection';
    document.getElementById('inf-status').className        = 'inf-status running';
  } else if (mode === 'stt') {
    sttBtn.disabled  = true;
    faceBtn.disabled = false;
    document.getElementById('inference-badge').textContent = '● listening';
    document.getElementById('inference-badge').className   = 'badge on';
    document.getElementById('inf-status').textContent      = 'Speech to Text';
    document.getElementById('inf-status').className        = 'inf-status running';
  } else {
    faceBtn.disabled = false;
    sttBtn.disabled  = false;
    document.getElementById('inference-badge').textContent = 'detection off';
    document.getElementById('inference-badge').className   = 'badge';
    document.getElementById('inf-status').textContent      = 'Idle';
    document.getElementById('inf-status').className        = 'inf-status';
  }
}

function connectSSE(endpoint) {
  if (evtSource) evtSource.close();
  evtSource = new EventSource(endpoint);

  evtSource.addEventListener('face', function(e) {
    try {
      const d = JSON.parse(e.data);
      consoleLog('face', d.gender + ' (' + d.gender_conf + '%) · ' + d.age_group + ' / ' + d.age_bucket + ' (' + d.age_conf + '%)', d.ts);
    } catch(err) { consoleLog('error', 'Parse error: ' + err); }
  });
  evtSource.addEventListener('no_face', function(e) {
    try {
      const d = JSON.parse(e.data);
      consoleLog('no_face', 'No face detected', d.ts);
    } catch(err) {}
  });
  evtSource.addEventListener('transcript', function(e) {
    try {
      const d = JSON.parse(e.data);
      if (d.text) consoleLog('transcript', d.text, d.ts);
    } catch(err) { consoleLog('error', 'Parse error: ' + err); }
  });
  evtSource.onerror = function() {
    document.getElementById('inference-badge').textContent = 'stream error';
    document.getElementById('inference-badge').className   = 'badge warn';
  };
}

async function startInference() {
  if (_activeMode === 'stt') await _stopSTT();
  const r = await api('/api/inference/start', 'POST');
  if (r.ok) {
    _setMode('face');
    toast('Face detection started');
    consoleLog('info', 'Face detection started');
    connectSSE('/api/inference/stream');
  } else {
    toast('Error: ' + (r.error || 'Failed'), 4000);
  }
}

async function startSTT() {
  if (_activeMode === 'face') await _stopInference();
  const r = await api('/api/stt/start', 'POST');
  if (r.ok) {
    _setMode('stt');
    toast('Speech to text started');
    consoleLog('info', 'Listening for speech…');
    connectSSE('/api/stt/stream');
  } else {
    toast('Error: ' + (r.error || 'Failed'), 4000);
  }
}

async function _stopInference() {
  await api('/api/inference/stop', 'POST');
  if (evtSource) { evtSource.close(); evtSource = null; }
}

async function _stopSTT() {
  await api('/api/stt/stop', 'POST');
  if (evtSource) { evtSource.close(); evtSource = null; }
}

async function stopAll() {
  if (evtSource) { evtSource.close(); evtSource = null; }
  await api('/api/inference/stop', 'POST');
  await api('/api/stt/stop', 'POST');
  _setMode(null);
  toast('Stopped');
  consoleLog('info', 'Detection stopped');
}

// --- Status poll ---
async function refreshStatus() {
  const s = await api('/api/ptz/status');
  if (s.error) return;
  document.getElementById('s-pan').textContent    = s.pan  != null ? s.pan.toFixed(3)  : '—';
  document.getElementById('s-tilt').textContent   = s.tilt != null ? s.tilt.toFixed(3) : '—';
  document.getElementById('s-zoom').textContent   = s.zoom != null ? s.zoom.toFixed(3) : '—';
  document.getElementById('s-patrol').textContent = s.patrol_running ? '● running' : '○ idle';
  const pb = document.getElementById('patrol-badge');
  if (s.patrol_running) { pb.textContent = '● ' + (s.current_waypoint||'…'); pb.classList.add('on'); }
  else { pb.textContent = 'patrol off'; pb.classList.remove('on'); }
}

showPicker();
setInterval(refreshStatus, 3000);
</script>
</body>
</html>
"""


# -----------------------------------------------------------------------------
#  Routes - UI
# -----------------------------------------------------------------------------

@app.route("/")
def index():
    resp = make_response(HTML)
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    resp.headers["Pragma"]        = "no-cache"
    return resp


# -----------------------------------------------------------------------------
#  Routes - MJPEG live feed
# -----------------------------------------------------------------------------

@app.route("/api/video_feed")
def video_feed():
    return Response(
        _mjpeg_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache"},
    )


# -----------------------------------------------------------------------------
#  Routes - Discovery & Connection
# -----------------------------------------------------------------------------

@app.route("/api/discover")
def api_discover():
    try:
        cameras = discover_cameras(timeout=8)
        return jsonify({"cameras": cameras})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/connect", methods=["POST"])
def api_connect():
    global ctrl, patrol
    data  = request.get_json() or {}
    xaddr = data.get("xaddr", "")
    user  = data.get("user",  "admin")
    pwd   = data.get("pass",  "admin")

    m = re.search(r'https?://([^/:]+)(?::(\d+))?', xaddr)
    if not m:
        return jsonify({"ok": False, "error": "Cannot parse address: " + xaddr}), 400

    host = m.group(1)
    port = int(m.group(2)) if m.group(2) else 80

    try:
        new_ctrl = ONVIFController(host, port, user, pwd)
        new_ctrl.get_profiles()

        # Use SubStream for live feed if available (lower res = less CPU)
        saved_token = new_ctrl.profile_token
        if len(new_ctrl.profiles) > 1:
            new_ctrl.profile_token = new_ctrl.profiles[1].token
        rtsp_url = new_ctrl.get_stream_uri(protocol="RTSP")
        new_ctrl.profile_token = saved_token

        with _lock:
            if patrol and patrol._running:
                patrol.stop()
            if inference.is_running():
                inference.stop()
            if stt.is_running():
                stt.stop()
            ctrl   = new_ctrl
            patrol = PatrolManager(ctrl)

        _open_stream(rtsp_url)
        return jsonify({"ok": True, "host": host, "port": port})
    except Exception as e:
        ctrl = None
        return jsonify({"ok": False, "error": str(e)}), 500


# -----------------------------------------------------------------------------
#  Routes - PTZ
# -----------------------------------------------------------------------------

def _require_ctrl():
    if ctrl is None:
        raise RuntimeError("No camera connected.")


@app.route("/api/ptz/start", methods=["POST"])
def ptz_start():
    data = request.get_json() or {}
    try:
        _require_ctrl()
        req = ctrl.ptz.create_type("ContinuousMove")
        req.ProfileToken = ctrl.profile_token
        req.Velocity = {
            "PanTilt": {"x": float(data.get("pan",  0)),
                        "y": float(data.get("tilt", 0))},
            "Zoom":    {"x": float(data.get("zoom", 0))},
        }
        ctrl.ptz.ContinuousMove(req)
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/ptz/stop", methods=["POST"])
def ptz_stop_route():
    try:
        _require_ctrl()
        ctrl.ptz_stop()
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/ptz/home", methods=["POST"])
def ptz_home():
    try:
        _require_ctrl()
        ctrl.ptz_go_home()
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/ptz/status")
def ptz_status():
    try:
        _require_ctrl()
        s  = ctrl.ptz_get_status()
        ps = patrol.status() if patrol else {}
        s["patrol_running"]   = ps.get("running", False)
        s["current_waypoint"] = ps.get("current_waypoint", "")
        return jsonify(s)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# -----------------------------------------------------------------------------
#  Routes - Patrol
# -----------------------------------------------------------------------------

@app.route("/api/patrol/start", methods=["POST"])
def patrol_start():
    try:
        _require_ctrl()
        ok = patrol.start()
        if ok:
            return jsonify({"ok": True})
        return jsonify({"ok": False,
                        "error": patrol.status().get("error", "Failed")}), 400
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/patrol/stop", methods=["POST"])
def patrol_stop():
    if patrol:
        patrol.stop()
    return jsonify({"ok": True})


# -----------------------------------------------------------------------------
#  Routes - Inference
# -----------------------------------------------------------------------------

@app.route("/api/inference/start", methods=["POST"])
def inference_start():
    try:
        _require_ctrl()
        # Use SubStream for inference (lower res = faster + less CPU)
        saved = ctrl.profile_token
        if len(ctrl.profiles) > 1:
            ctrl.profile_token = ctrl.profiles[1].token
        rtsp_url = ctrl.get_stream_uri(protocol="RTSP")
        ctrl.profile_token = saved
        inference.start(rtsp_url)
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/inference/stop", methods=["POST"])
def inference_stop():
    inference.stop()
    return jsonify({"ok": True})


@app.route("/api/inference/stream")
def inference_stream():
    def event_generator():
        while True:
            try:
                item       = inference.result_queue.get(timeout=15)
                event_type = item["type"]
                payload    = json.dumps({"ts": item["ts"], **item["data"]})
                yield "event: " + event_type + "\ndata: " + payload + "\n\n"
            except Exception:
                yield ": keepalive\n\n"
    return Response(
        event_generator(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# -----------------------------------------------------------------------------
#  Routes - STT
# -----------------------------------------------------------------------------

@app.route("/api/stt/start", methods=["POST"])
def stt_start():
    try:
        _require_ctrl()
        # Use MainStream for STT (better audio quality)
        saved = ctrl.profile_token
        ctrl.profile_token = ctrl.profiles[0].token
        rtsp_url = ctrl.get_stream_uri(protocol="RTSP")
        ctrl.profile_token = saved
        stt.start(rtsp_url)
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/stt/stop", methods=["POST"])
def stt_stop():
    stt.stop()
    return jsonify({"ok": True})


@app.route("/api/stt/stream")
def stt_stream():
    def event_generator():
        while True:
            try:
                item    = stt.result_queue.get(timeout=15)
                payload = json.dumps({
                    "ts":   item["data"]["ts"],
                    "text": item["data"]["text"],
                })
                yield "event: transcript\ndata: " + payload + "\n\n"
            except Exception:
                yield ": keepalive\n\n"
    return Response(
        event_generator(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# -----------------------------------------------------------------------------
#  Entry point
# -----------------------------------------------------------------------------

def _prewarm_models():
    """
    Load both models at startup in background threads so they are ready
    the moment the user clicks Face Detection or Speech to Text.
    Without this, the first click incurs a loading delay that cuts off
    the beginning of the first transcript.
    """
    def _load_stt():
        try:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Pre-warming STT model...")
            stt._load_model()
            print(f"[{datetime.now().strftime('%H:%M:%S')}] STT model ready.")
        except Exception as e:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] STT pre-warm failed: {e}")

    def _load_inference():
        try:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Pre-warming inference models...")
            from inference import FaceInferenceEngine
            inference.engine = FaceInferenceEngine()
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Inference models ready.")
        except Exception as e:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Inference pre-warm failed: {e}")

    threading.Thread(target=_load_stt,       daemon=True, name="PrewarmSTT").start()
    threading.Thread(target=_load_inference, daemon=True, name="PrewarmInference").start()


if __name__ == "__main__":
    print(f"[{datetime.now().strftime('%H:%M:%S')}] PTZ Camera Web Interface")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Open http://<board-ip>:{WEB_PORT} in your browser")
    _prewarm_models()
    app.run(host=WEB_HOST, port=WEB_PORT, debug=False, threaded=True)


if __name__ == "__main__":
    print(f"[{datetime.now().strftime('%H:%M:%S')}] PTZ Camera Web Interface")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Open http://<board-ip>:{WEB_PORT} in your browser")
    _prewarm_models()
    app.run(host=WEB_HOST, port=WEB_PORT, debug=False, threaded=True)


