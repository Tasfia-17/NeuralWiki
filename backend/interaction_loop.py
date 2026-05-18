"""
Layer 4: Interaction Loop — FastAPI WebSocket server
Handles: click → context update → graph expansion → layout → texture queue → feedback
"""

import os
import asyncio
import json
import time
from typing import Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from dotenv import load_dotenv
from hydra_db import AsyncHydraDB

from beyond_visuals import (
    temporal_slice, find_contradictions,
    find_knowledge_gaps, compare_perspectives, predict_next,
)
from context_compiler import compile as compile_scene
from layout_engine import build_layout, PanoramaLayout
from frame_assembler import assemble

load_dotenv()

TENANT_ID = os.environ["TENANT_ID"]
hydra = AsyncHydraDB(token=os.environ["HYDRA_DB_API_KEY"])

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_frontend = Path(__file__).parent.parent / "frontend"
if _frontend.exists():
    app.mount("/", StaticFiles(directory=str(_frontend), html=True), name="frontend")

# In-memory session state: {session_id: {layout, node_id_map, dwell_start, history}}
_sessions: dict[str, dict] = {}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _node_id_map(layout: PanoramaLayout) -> dict[str, str]:
    """node_id → entity_name"""
    return {n.id: n.entity_name for n in layout.nodes}


async def _write_feedback(user_id: str, from_entity: str, to_entity: str,
                          dwell_seconds: float, hop_depth: int):
    """FEEDBACK step: store interaction pattern in HydraDB Memories."""
    await hydra.upload.add_memory(
        tenant_id=TENANT_ID,
        sub_tenant_id=user_id,
        memories=[{
            "text": (
                f"User navigated from '{from_entity}' to '{to_entity}'. "
                f"Dwell time: {dwell_seconds:.1f}s. "
                f"Hop depth in session: {hop_depth}."
            ),
            "infer": True,
            "custom_instructions": (
                "Extract: preferred exploration depth (deep vs breadth), "
                "domain interests, navigation patterns."
            ),
        }]
    )


async def _expand_graph(entity_name: str, user_id: Optional[str]) -> A2UILayout:
    """GRAPH EXPANSION + LAYOUT RECOMPUTE: recall neighbors → new layout."""
    scene = await compile_scene(entity_name, user_id)
    return build_layout(scene)


# ── WebSocket message protocol ────────────────────────────────────────────────
# Client → Server:
#   {"type": "init",  "query": "...", "user_id": "..."}
#   {"type": "click", "node_id": "node_3", "dwell_ms": 4200}
#   {"type": "ping"}
#
# Server → Client:
#   {"type": "layout",   "data": <A2UILayout.to_dict()>}          # immediate
#   {"type": "texture",  "node_id": "...", "url": "..."}          # async, as ready
#   {"type": "ambient",  "url": "..."}                            # async
#   {"type": "hero",     "image_url": "...", "video_url": "..."}  # async
#   {"type": "error",    "message": "..."}

async def _stream_textures(ws: WebSocket, layout: PanoramaLayout):
    """Generate node textures async and push each one as it arrives."""
    async def _one(node):
        from frame_assembler import _runway, _gen_node_texture_sync
        if not _runway:
            return
        loop = asyncio.get_event_loop()
        try:
            url = await loop.run_in_executor(None, _gen_node_texture_sync, node)
            node.texture_url = url
            await ws.send_json({"type": "texture", "node_id": node.id, "url": url})
        except Exception:
            pass

    await asyncio.gather(*[_one(n) for n in layout.nodes[:8]])


async def _stream_panoramas(ws: WebSocket, layout: PanoramaLayout):
    """
    Three-phase panorama streaming:
    1. domain_pano  — instant (cache hit)
    2. specific_pano — ~10s (query-specific equirectangular)
    3. hero_video    — ~60s (animated video from specific panorama)
    """
    from frame_assembler import (
        _runway, _cached_domain_panorama,
        _generate_specific_panorama, _generate_hero_video,
    )

    # Phase 1: instant domain panorama
    domain_url = _cached_domain_panorama(layout.ambient.domain)
    if domain_url:
        layout.ambient.texture_url = domain_url
        await ws.send_json({"type": "domain_pano", "url": domain_url})

    if not _runway:
        return

    # Phase 2: query-specific panorama
    try:
        specific_url = await _generate_specific_panorama(layout)
        await ws.send_json({"type": "specific_pano", "url": specific_url})
    except Exception:
        return

    # Phase 3: hero video
    try:
        video_url = await _generate_hero_video(specific_url, layout)
        await ws.send_json({"type": "hero_video", "url": video_url})
    except Exception:
        pass


async def _stream_frustum_nodes(ws: WebSocket, focal_entity: str, user_id: str):
    """
    MOVE action: recall entities near the current view anchor.
    Sends a lightweight layout update with newly visible nodes.
    Debounced by the 500ms interval in interaction.js.
    """
    try:
        scene      = await compile_scene(focal_entity, user_id)
        new_layout = build_layout(scene)
        await ws.send_json({"type": "layout", "data": new_layout.to_dict()})
        asyncio.create_task(_stream_textures(ws, new_layout))
    except Exception:
        pass  # frustum recall failure is non-fatal


@app.websocket("/ws/{session_id}")
async def websocket_endpoint(ws: WebSocket, session_id: str):
    await ws.accept()
    session = {"layout": None, "user_id": None, "history": [], "dwell_start": time.time()}
    _sessions[session_id] = session

    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            mtype = msg.get("type")

            # ── INIT ──────────────────────────────────────────────────────────
            if mtype == "init":
                query   = msg.get("query", "")
                user_id = msg.get("user_id", session_id)
                session["user_id"] = user_id
                session["history"] = [query]
                session["dwell_start"] = time.time()

                # Immediate: layout (< 200ms target)
                layout = await _expand_graph(query, user_id)
                session["layout"] = layout
                await ws.send_json({"type": "layout", "data": layout.to_dict()})

                # Async: textures + panoramas (fill in as ready)
                asyncio.create_task(_stream_textures(ws, layout))
                asyncio.create_task(_stream_panoramas(ws, layout))

            # ── CLICK ─────────────────────────────────────────────────────────
            elif mtype == "click":
                node_id   = msg.get("node_id", "")
                dwell_ms  = msg.get("dwell_ms", 0)
                layout    = session.get("layout")
                user_id   = session.get("user_id", session_id)

                if not layout:
                    await ws.send_json({"type": "error", "message": "No active layout"})
                    continue

                # INPUT ENCODER: node_id → entity_name
                id_map      = _node_id_map(layout)
                entity_name = id_map.get(node_id)
                if not entity_name:
                    await ws.send_json({"type": "error", "message": f"Unknown node {node_id}"})
                    continue

                from_entity = session["history"][-1] if session["history"] else ""
                dwell_sec   = dwell_ms / 1000.0
                hop_depth   = len(session["history"])

                # CONTEXT UPDATE + FEEDBACK (fire-and-forget)
                asyncio.create_task(
                    _write_feedback(user_id, from_entity, entity_name, dwell_sec, hop_depth)
                )

                session["history"].append(entity_name)
                session["dwell_start"] = time.time()

                # GRAPH EXPANSION + LAYOUT RECOMPUTE
                new_layout = await _expand_graph(entity_name, user_id)
                session["layout"] = new_layout

                # Immediate layout push
                await ws.send_json({"type": "layout", "data": new_layout.to_dict()})

                # Async texture/panorama fill
                asyncio.create_task(_stream_textures(ws, new_layout))
                asyncio.create_task(_stream_panoramas(ws, new_layout))

            elif mtype == "ping":
                await ws.send_json({"type": "pong"})

            # ── LOOK: user gazes at a node → update latent context ─────────
            elif mtype == "look":
                node_id = msg.get("node_id")
                layout  = session.get("layout")
                user_id = session.get("user_id", session_id)
                if layout and node_id:
                    entity = _node_id_map(layout).get(node_id, "")
                    if entity:
                        # Fire-and-forget: store gaze as weak preference signal
                        asyncio.create_task(hydra.upload.add_memory(
                            tenant_id=TENANT_ID,
                            sub_tenant_id=user_id,
                            memories=[{
                                "text": f"User looked at '{entity}' (gaze focus).",
                                "infer": False,
                            }]
                        ))

            # ── FRUSTUM: camera moved → recall entities now in view ────────
            elif mtype == "frustum":
                layout  = session.get("layout")
                user_id = session.get("user_id", session_id)
                if layout:
                    # Recall entities related to current focal entity
                    # (full frustum geometry not available server-side;
                    #  we use the current focal entity as the view anchor)
                    focal = layout.focal_entity
                    asyncio.create_task(_stream_frustum_nodes(ws, focal, user_id))

            # ── A. TEMPORAL SLICE ──────────────────────────────────────────
            elif mtype == "temporal":
                query = msg.get("query") or (session["history"][-1] if session["history"] else "")
                year  = int(msg.get("year", 2024))
                data  = await temporal_slice(query, year)
                await ws.send_json(data)

            # ── B. CONTRADICTIONS ──────────────────────────────────────────
            elif mtype == "contradictions":
                topic = msg.get("topic") or (session["history"][-1] if session["history"] else "")
                data  = await find_contradictions(topic)
                await ws.send_json(data)

            # ── C. KNOWLEDGE GAPS ──────────────────────────────────────────
            elif mtype == "gaps":
                topic = msg.get("topic") or (session["history"][-1] if session["history"] else "")
                data  = await find_knowledge_gaps(topic)
                await ws.send_json(data)

            # ── D. PERSPECTIVE OVERLAY ─────────────────────────────────────
            elif mtype == "perspectives":
                topic    = msg.get("topic") or (session["history"][-1] if session["history"] else "")
                agent_a  = msg.get("agent_a", "skeptic")
                agent_b  = msg.get("agent_b", "optimist")
                data     = await compare_perspectives(topic, agent_a, agent_b)
                await ws.send_json(data)

            # ── E. GHOST PREDICTIONS ───────────────────────────────────────
            elif mtype == "predict":
                user_id = session.get("user_id", session_id)
                current = session["history"][-1] if session["history"] else ""
                data    = await predict_next(user_id, current, session["history"])
                await ws.send_json(data)

    except WebSocketDisconnect:
        _sessions.pop(session_id, None)
    except Exception as e:
        await ws.send_json({"type": "error", "message": str(e)})
