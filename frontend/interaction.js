/**
 * Layer 4: Interaction Loop — Frontend
 * Handles: LOOK · MOVE · CLICK · SCROLL · TYPE
 * Wires WebSocket ↔ NW_RENDERER (Layer 5)
 */

const WS_URL = `ws://${location.host}/ws/${crypto.randomUUID()}`;
const USER_ID = localStorage.getItem('nw_user_id') || (() => {
  const id = crypto.randomUUID();
  localStorage.setItem('nw_user_id', id);
  return id;
})();

let ws;
let layout       = null;
let dwellStart   = Date.now();
let activeNodeId = null;
let currentYear  = 2024;
let activeAgent  = null;   // 'optimist' | 'skeptic' | 'historian' | null

// ── WebSocket ─────────────────────────────────────────────────────────────────
function connect() {
  ws = new WebSocket(WS_URL);
  window._NW_WS = ws;

  ws.onopen = () => {
    const q = new URLSearchParams(location.search).get('q') || 'Neural Computers';
    ws.send(JSON.stringify({ type: 'init', query: q, user_id: USER_ID }));
  };

  ws.onmessage = e => {
    const msg = JSON.parse(e.data);
    const R = window.NW_RENDERER;
    switch (msg.type) {
      case 'layout':              layout = msg.data; dwellStart = Date.now(); activeNodeId = null;
                                  R?.applyLayout(msg.data); break;
      case 'texture':             R?.applyTexture(msg.node_id, msg.url); break;
      case 'domain_pano':         R?.applyDomainPanorama(msg.url); break;
      case 'specific_pano':       R?.applySpecificPanorama(msg.url); break;
      case 'hero_video':          R?.applyHeroVideo(msg.url); break;
      case 'temporal_slice':      R?.applyTemporalSlice(msg); break;
      case 'contradictions':      R?.applyContradictions(msg); break;
      case 'knowledge_gaps':      R?.applyGaps(msg); break;
      case 'perspective_overlay': R?.applyPerspectives(msg); break;
      case 'ghost_predictions':   R?.applyGhosts(msg); break;
      case 'error':               console.error('[NeuralWiki]', msg.message); break;
    }
  };

  ws.onclose = () => setTimeout(connect, 2000);
}

// ── WASD frustum reporting (throttled, fires every 500ms while moving) ────────
let _frustumTimer = null;
function _reportFrustum() {
  if (!ws || ws.readyState !== 1) return;
  ws.send(JSON.stringify({ type: 'frustum', user_id: USER_ID }));
}
window.addEventListener('keydown', e => {
  if (['w','a','s','d','arrowup','arrowdown','arrowleft','arrowright'].includes(e.key.toLowerCase())) {
    if (!_frustumTimer) _frustumTimer = setInterval(_reportFrustum, 500);
  }
});
window.addEventListener('keyup', e => {
  if (['w','a','s','d','arrowup','arrowdown','arrowleft','arrowright'].includes(e.key.toLowerCase())) {
    clearInterval(_frustumTimer); _frustumTimer = null;
  }
});

// ── Keyboard shortcuts ────────────────────────────────────────────────────────
window.addEventListener('keydown', e => {
  if (!ws || ws.readyState !== 1) return;
  if (document.activeElement?.id === 'search') return;

  if (e.key === 'c') ws.send(JSON.stringify({ type: 'contradictions' }));
  if (e.key === 'g') ws.send(JSON.stringify({ type: 'gaps' }));

  // P = cycle perspective agents: none → optimist → skeptic → historian → none
  if (e.key === 'p') {
    const cycle = [null, 'optimist', 'skeptic', 'historian'];
    activeAgent = cycle[(cycle.indexOf(activeAgent) + 1) % cycle.length];
    if (activeAgent) {
      ws.send(JSON.stringify({ type: 'perspectives', agent_a: activeAgent, agent_b: 'default' }));
    } else {
      window.NW_RENDERER?.setAgentOverlay(null);
    }
  }

  if (e.key === ' ') { e.preventDefault(); ws.send(JSON.stringify({ type: 'predict' })); }
});

// ── SCROLL = time travel ──────────────────────────────────────────────────────
window.addEventListener('wheel', e => {
  if (!ws || ws.readyState !== 1) return;
  if (document.activeElement?.id === 'search') return;
  currentYear = Math.max(2010, Math.min(2026, currentYear + (e.deltaY > 0 ? -1 : 1)));
  const query = layout?.focal_entity ?? '';
  ws.send(JSON.stringify({ type: 'temporal', year: currentYear, query }));
}, { passive: true });

// ── Bootstrap ─────────────────────────────────────────────────────────────────
window.addEventListener('DOMContentLoaded', connect);

window.NW_INTERACTION = { layout: () => layout, activeNodeId: () => activeNodeId };
