"""A minimal drawing canvas built with Streamlit Components v2 (no third-party package).
The canvas sends its PNG (as a data URL) back to Python when the user lifts the pen."""
import base64
import io

import numpy as np
import streamlit as st
from PIL import Image

HTML = """
<div class="wrap">
  <canvas id="pad" width="280" height="280" aria-label="Digit drawing canvas"></canvas>
  <div class="row">
    <button id="clear">🧹 Clear drawing</button>
    <span class="hint">Draw one digit (0-9) with the mouse or a finger</span>
  </div>
</div>
"""
CSS = """
.wrap {display:flex; flex-direction:column; gap:8px; align-items:flex-start;}
canvas {max-width:100%; height:auto; background:#000; border-radius:8px; touch-action:none; cursor:crosshair;
        border:2px solid var(--st-primary-color);}
button {padding:6px 14px; border-radius:6px; border:1px solid #888; background:transparent;
        color:var(--st-text-color); cursor:pointer;}
.hint {font-size:0.85rem; opacity:0.75; margin-left:8px;}
.row {display:flex; flex-wrap:wrap; gap:8px; align-items:center;}
"""
JS = """
export default function(component) {
  const { setStateValue, parentElement } = component;
  const pad = parentElement.querySelector('#pad');
  if (pad.dataset.ready === '1') { return; }
  pad.dataset.ready = '1';
  const ctx = pad.getContext('2d');
  ctx.fillStyle = '#000'; ctx.fillRect(0, 0, pad.width, pad.height);
  ctx.strokeStyle = '#fff'; ctx.lineWidth = 20; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  let drawing = false;
  const pos = (e) => { const r = pad.getBoundingClientRect();
    return [(e.clientX - r.left) * pad.width / r.width, (e.clientY - r.top) * pad.height / r.height]; };
  pad.addEventListener('pointerdown', (e) => { drawing = true; pad.setPointerCapture(e.pointerId);
    const [x, y] = pos(e); ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + 0.1, y + 0.1); ctx.stroke(); });
  pad.addEventListener('pointermove', (e) => { if (!drawing) return; const [x, y] = pos(e);
    ctx.lineTo(x, y); ctx.stroke(); });
  const finish = () => { if (!drawing) return; drawing = false; setStateValue('image', pad.toDataURL('image/png')); };
  pad.addEventListener('pointerup', finish); pad.addEventListener('pointercancel', finish);
  parentElement.querySelector('#clear').addEventListener('click', () => {
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, pad.width, pad.height); setStateValue('image', '');
  });
}
"""

_canvas = st.components.v2.component("digit_canvas", html=HTML, css=CSS, js=JS)


def draw_canvas(key="digit_canvas"):
    """Render the canvas; return a (280, 280) uint8 numpy array, or None if empty."""
    result = _canvas(key=key, on_image_change=lambda: None)
    url = getattr(result, "image", None)
    if not url:
        return None
    img = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("L")
    arr = np.asarray(img)
    return arr if arr.max() > 0 else None
