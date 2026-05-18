"""
Beyond Visuals — 5 advanced features
A. Temporal reasoning  (scroll wheel = time travel)
B. Contradiction detection  (CONTRADICTS edges + confidence)
C. Knowledge gap highlighting  (orphan nodes, ghost nodes)
D. Multi-agent perspective overlay  (sub-tenant A vs B)
E. Predictive navigation / GhostWiki  (predict next interest)
Each function returns data the WebSocket pushes to the frontend.
"""

import os
import asyncio
from hydra_db import AsyncHydraDB

TENANT_ID = os.environ.get("TENANT_ID", "neuralwiki")
hydra = AsyncHydraDB(token=os.environ["HYDRA_DB_API_KEY"])


# ── A. Temporal Reasoning ─────────────────────────────────────────────────────

async def temporal_slice(query: str, year: int) -> dict:
    """
    Recall knowledge filtered to a specific year.
    Returns layout-ready data with temporal_state per node.
    """
    result = await hydra.recall.full_recall(
        tenant_id=TENANT_ID,
        query=query,
        mode="thinking",
        graph_context=True,
        max_results=20,
        additional_context=f"Focus on knowledge valid in year {year}",
    )

    chunks = result.chunks or []
    triplets = []
    graph_ctx = result.graph_context or {}
    for path in (graph_ctx.get("query_paths") or []):
        triplets.extend(path.get("triplets", []))

    # Tag each chunk with temporal state relative to requested year
    nodes = []
    for c in chunks:
        # Use recency_score as proxy for temporal relevance
        score = getattr(c, "relevancy_score", 0.5)
        nodes.append({
            "name":           getattr(c, "source_title", "Unknown"),
            "temporal_state": "current" if score > 0.7 else "past",
            "opacity":        score,
        })

    return {
        "type":     "temporal_slice",
        "year":     year,
        "nodes":    nodes,
        "triplets": triplets,
    }


# ── B. Contradiction Detection ────────────────────────────────────────────────

async def find_contradictions(topic: str) -> dict:
    """
    Find CONTRADICTS edges in the graph for a topic.
    Returns pairs with confidence scores for visual tension rendering.
    """
    result = await hydra.recall.full_recall(
        tenant_id=TENANT_ID,
        query=f"contradictions disagreements debate {topic}",
        mode="thinking",
        graph_context=True,
        max_results=20,
    )

    graph_ctx = result.graph_context or {}
    contradictions = []

    for path in (graph_ctx.get("query_paths") or []):
        for triplet in path.get("triplets", []):
            rel = triplet.get("relation", {})
            predicate = rel.get("canonical_predicate", "").upper()
            if predicate == "CONTRADICTS":
                src = triplet.get("source", {}).get("name", "")
                tgt = triplet.get("target", {}).get("name", "")
                score = path.get("relevancy_score", 0.5)
                contradictions.append({
                    "claim_a":    src,
                    "claim_b":    tgt,
                    "confidence": round(score, 2),
                    "tension":    round(score, 2),  # drives pulse speed in renderer
                })

    # Also surface from chunks — look for contradictory language
    for chunk in (result.chunks or []):
        content = getattr(chunk, "chunk_content", "")
        if any(w in content.lower() for w in ["contradicts", "disagrees", "disputes", "challenges"]):
            contradictions.append({
                "claim_a":    getattr(chunk, "source_title", "Source A"),
                "claim_b":    topic,
                "confidence": round(getattr(chunk, "relevancy_score", 0.5), 2),
                "tension":    0.6,
                "excerpt":    content[:200],
            })

    return {"type": "contradictions", "topic": topic, "pairs": contradictions}


# ── C. Knowledge Gap Highlighting ────────────────────────────────────────────

async def find_knowledge_gaps(topic: str) -> dict:
    """
    Identify what's NOT known: orphan nodes, low-confidence edges, missing connections.
    Returns ghost_nodes (predicted but unverified) and gap_nodes (known unknowns).
    """
    result = await hydra.recall.full_recall(
        tenant_id=TENANT_ID,
        query=topic,
        mode="thinking",
        graph_context=True,
        max_results=30,
    )

    graph_ctx = result.graph_context or {}
    all_triplets = []
    for path in (graph_ctx.get("query_paths") or []):
        all_triplets.extend(path.get("triplets", []))

    # Nodes mentioned in relations but with no chunk content = gaps
    mentioned = set()
    sourced   = set()
    for t in all_triplets:
        mentioned.add(t.get("source", {}).get("name", ""))
        mentioned.add(t.get("target", {}).get("name", ""))
    for c in (result.chunks or []):
        sourced.add(getattr(c, "source_title", ""))

    gap_nodes = [
        {"name": n, "type": "gap", "opacity": 0.3, "label": "?"}
        for n in mentioned - sourced if n
    ]

    # Ghost nodes: predict likely next concepts from low-confidence paths
    ghost_nodes = []
    for path in (graph_ctx.get("query_paths") or []):
        score = path.get("relevancy_score", 1.0)
        if score < 0.5:  # low confidence = predicted/unverified
            for t in path.get("triplets", []):
                tgt = t.get("target", {}).get("name", "")
                if tgt and tgt not in sourced:
                    ghost_nodes.append({
                        "name":       tgt,
                        "type":       "ghost",
                        "opacity":    round(score, 2),
                        "confidence": round(score, 2),
                    })

    return {
        "type":        "knowledge_gaps",
        "topic":       topic,
        "gap_nodes":   gap_nodes,
        "ghost_nodes": ghost_nodes[:10],
    }


# ── D. Multi-Agent Perspective Overlay ───────────────────────────────────────

async def compare_perspectives(topic: str, agent_a_id: str, agent_b_id: str) -> dict:
    """
    Recall the same topic from two different sub-tenant memory profiles.
    Returns agreement/disagreement overlay data.
    """
    # Parallel recall from both agent memories
    a_task = hydra.recall.recall_preferences(
        tenant_id=TENANT_ID,
        sub_tenant_id=agent_a_id,
        query=topic,
        mode="thinking",
        max_results=10,
    )
    b_task = hydra.recall.recall_preferences(
        tenant_id=TENANT_ID,
        sub_tenant_id=agent_b_id,
        query=topic,
        mode="thinking",
        max_results=10,
    )
    a_result, b_result = await asyncio.gather(a_task, b_task)

    def chunk_titles(r):
        return {getattr(c, "source_title", "") for c in (r.chunks or [])}

    a_titles = chunk_titles(a_result)
    b_titles = chunk_titles(b_result)

    agree    = [{"name": t, "overlay": "green"} for t in a_titles & b_titles if t]
    only_a   = [{"name": t, "overlay": "blue"}  for t in a_titles - b_titles if t]
    only_b   = [{"name": t, "overlay": "red"}   for t in b_titles - a_titles if t]

    return {
        "type":    "perspective_overlay",
        "topic":   topic,
        "agent_a": agent_a_id,
        "agent_b": agent_b_id,
        "agree":   agree,
        "only_a":  only_a,
        "only_b":  only_b,
    }


# ── E. Predictive Navigation / GhostWiki ─────────────────────────────────────

async def predict_next(user_id: str, current_entity: str, history: list[str]) -> dict:
    """
    Predict what the user will want to explore next.
    Uses: user memory profile + graph neighbors + exploration history.
    Returns ghost_nodes with confidence scores.
    """
    # What does this user care about?
    prefs_task = hydra.recall.recall_preferences(
        tenant_id=TENANT_ID,
        sub_tenant_id=user_id,
        query=current_entity,
        mode="thinking",
        max_results=5,
    )
    # What's connected to the current entity?
    graph_task = hydra.recall.full_recall(
        tenant_id=TENANT_ID,
        query=current_entity,
        mode="thinking",
        graph_context=True,
        max_results=15,
    )
    prefs, graph = await asyncio.gather(prefs_task, graph_task)

    # Collect graph neighbors
    neighbors: dict[str, float] = {}
    graph_ctx = graph.graph_context or {}
    for path in (graph_ctx.get("query_paths") or []):
        score = path.get("relevancy_score", 0.5)
        for t in path.get("triplets", []):
            tgt = t.get("target", {}).get("name", "")
            if tgt and tgt != current_entity and tgt not in history:
                # Boost score if it matches user preferences
                pref_boost = any(
                    tgt.lower() in getattr(c, "chunk_content", "").lower()
                    for c in (prefs.chunks or [])
                )
                neighbors[tgt] = min(1.0, score + (0.2 if pref_boost else 0))

    # Sort by confidence, return top 5 as ghost nodes
    ghost_nodes = [
        {
            "name":       name,
            "type":       "ghost",
            "opacity":    round(conf, 2),
            "confidence": round(conf, 2),
            "position":   "periphery",  # renderer places these at edges
        }
        for name, conf in sorted(neighbors.items(), key=lambda x: -x[1])[:5]
    ]

    return {
        "type":        "ghost_predictions",
        "current":     current_entity,
        "ghost_nodes": ghost_nodes,
    }
