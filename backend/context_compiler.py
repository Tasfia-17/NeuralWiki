"""
Layer 1: Context Compiler
Pipeline: query → HydraDB graph traversal → subgraph extraction
        → spatial profile assignment → 360° panorama scene description
"""

import os
import re
import math
import asyncio
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv
from hydra_db import AsyncHydraDB
from openai import AsyncOpenAI

load_dotenv()

TENANT_ID = os.environ["TENANT_ID"]
hydra  = AsyncHydraDB(token=os.environ["HYDRA_DB_API_KEY"])
openai = AsyncOpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={"HTTP-Referer": "https://github.com/Tasfia-17/NeuralWiki"},
)

# ── Spatial profiles per entity type ─────────────────────────────────────────
# form      → visual metaphor in the panorama cityscape
# scale     → relative size (focal node overrides to 1.0)
# radiance  → glow intensity 0–1
SPATIAL_PROFILES = {
    "Concept":  {"form": "tower",    "scale": 0.7, "radiance": 0.8},
    "Document": {"form": "archive",  "scale": 0.5, "radiance": 0.4},
    "Person":   {"form": "avatar",   "scale": 0.6, "radiance": 0.6},
    "Claim":    {"form": "crystal",  "scale": 0.4, "radiance": 0.9},
    "Event":    {"form": "portal",   "scale": 0.6, "radiance": 0.7},
}
DEFAULT_PROFILE = {"form": "orb", "scale": 0.5, "radiance": 0.5}

# ── Edge visual styles (panorama-aware) ──────────────────────────────────────
EDGE_STYLES = {
    "PROPOSES":    {"color": "gold",   "form": "beam",    "pulse": False},
    "PROPOSED_BY": {"color": "gold",   "form": "beam",    "pulse": False},
    "CONTRADICTS": {"color": "red",    "form": "rift",    "pulse": True},
    "ENABLES":     {"color": "green",  "form": "bridge",  "pulse": False},
    "REFINES":     {"color": "blue",   "form": "stair",   "pulse": False},
    "CITES":       {"color": "white",  "form": "thread",  "pulse": False},
    "SIMILAR_TO":  {"color": "purple", "form": "thread",  "pulse": False},
}
DEFAULT_EDGE_STYLE = {"color": "silver", "form": "thread", "pulse": False}

# ── Panorama prompt template ──────────────────────────────────────────────────
PANORAMA_SYSTEM_PROMPT = """\
You are a visual scene director for a 360° generative knowledge interface.
Convert a knowledge graph into a cinematic equirectangular panorama description
for Runway gen4_image.

Hard rules:
- Output must describe a SEAMLESS 360° equirectangular panorama (left edge = right edge).
- The focal concept occupies the center-front as the tallest, brightest structure.
- CONTRADICTS edges → red pulsing rifts / fault lines between structures.
- ENABLES edges → green luminous bridges.
- PROPOSES / PROPOSED_BY edges → gold beams of light.
- Background: deep space, data particles, no horizon line.
- Style: cybernetic cityscape, 8K, scientific visualization, cinematic lighting.
- Output: one paragraph, max 90 words, no bullet points, no labels/text in image.\
"""


# ── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class SpatialNode:
    name:     str
    type:     str
    form:     str   # tower | orb | archive | avatar | crystal | portal | monolith
    scale:    float # 0–1, focal node = 1.0
    radiance: float # 0–1 glow intensity
    # Spherical position in panorama (set by layout_engine, seeded here)
    azimuth:  float = 0.0   # degrees 0–360 around Y axis
    elevation: float = 0.0  # degrees -90 (nadir) to +90 (zenith)


@dataclass
class SpatialEdge:
    source:   str
    relation: str
    target:   str
    color:    str
    form:     str   # beam | rift | bridge | stair | thread
    pulse:    bool
    # 4D: azimuth/elevation of source + target endpoints (filled by layout_engine)
    src_az:   float = 0.0
    src_el:   float = 0.0
    tgt_az:   float = 0.0
    tgt_el:   float = 0.0


@dataclass
class SceneDescription:
    query:        str
    focal_entity: str
    nodes:        list[SpatialNode]
    edges:        list[SpatialEdge]
    prompt:       str   # equirectangular panorama prompt for Runway
    domain:       str   # ml | physics | biology | history | default
    has_contradictions: bool = False


# ── Public API ────────────────────────────────────────────────────────────────

async def compile(query: str, user_id: Optional[str] = None) -> SceneDescription:
    """
    Full Layer 1 pipeline:
    1. Parallel: HydraDB multi-hop graph recall + user preference recall
    2. Subgraph extraction with spatial profile assignment
    3. Focal entity identification
    4. Domain detection
    5. 360° panorama scene description via LLM
    """
    if not query or not query.strip():
        raise ValueError("Query must not be empty.")

    # Step 1: parallel HydraDB calls
    tasks = [
        hydra.recall.full_recall(
            tenant_id=TENANT_ID,
            query=query,
            mode="thinking",
            graph_context=True,
            max_results=30,
        )
    ]
    if user_id:
        tasks.append(
            hydra.recall.recall_preferences(
                tenant_id=TENANT_ID,
                sub_tenant_id=user_id,
                query=query,
                mode="thinking",
                max_results=5,
            )
        )

    results = await asyncio.gather(*tasks, return_exceptions=True)

    knowledge_result = results[0]
    if isinstance(knowledge_result, Exception):
        raise RuntimeError(f"HydraDB recall failed: {knowledge_result}") from knowledge_result

    user_prefs = None
    if user_id and len(results) > 1 and not isinstance(results[1], Exception):
        user_prefs = results[1]

    # Step 2: extract subgraph + assign spatial profiles
    raw_nodes, raw_edges = _extract_subgraph(knowledge_result)

    if not raw_nodes:
        raise ValueError(f"No knowledge found for query: '{query}'. "
                         "Ensure HydraDB is seeded (run setup_hydradb.py).")

    # Step 3: focal entity
    focal_entity = _extract_focal_entity(query, raw_nodes)

    # Step 4: domain
    domain = _detect_domain(raw_nodes)

    # Step 5: build typed spatial objects
    nodes = _build_spatial_nodes(raw_nodes, focal_entity)
    edges = _build_spatial_edges(raw_edges)

    has_contradictions = any(e.relation == "CONTRADICTS" for e in edges)

    # Step 6: panorama prompt
    prompt = await _build_panorama_prompt(focal_entity, nodes, edges, domain, user_prefs)

    return SceneDescription(
        query=query,
        focal_entity=focal_entity,
        nodes=nodes,
        edges=edges,
        prompt=prompt,
        domain=domain,
        has_contradictions=has_contradictions,
    )


# ── Internal helpers ──────────────────────────────────────────────────────────

def _extract_subgraph(recall_result) -> tuple[list[dict], list[dict]]:
    """Extract raw node/edge dicts from HydraDB graph_context triplets."""
    nodes_seen: set[str] = set()
    nodes: list[dict] = []
    edges: list[dict] = []

    graph_ctx = getattr(recall_result, "graph_context", None) or {}
    query_paths = graph_ctx.get("query_paths", []) if isinstance(graph_ctx, dict) else []

    for path in query_paths:
        for triplet in path.get("triplets", []):
            src = triplet.get("source", {})
            rel = triplet.get("relation", {})
            tgt = triplet.get("target", {})

            src_name = (src.get("name") or "").strip()
            tgt_name = (tgt.get("name") or "").strip()
            relation = (rel.get("canonical_predicate") or "RELATED_TO").upper()

            if src_name and src_name not in nodes_seen:
                nodes.append({"name": src_name, "type": src.get("type", "Concept")})
                nodes_seen.add(src_name)
            if tgt_name and tgt_name not in nodes_seen:
                nodes.append({"name": tgt_name, "type": tgt.get("type", "Concept")})
                nodes_seen.add(tgt_name)
            if src_name and tgt_name:
                edges.append({"source": src_name, "relation": relation, "target": tgt_name})

    # Fallback: pull document titles from chunks when graph is sparse
    chunks = getattr(recall_result, "chunks", []) or []
    for chunk in chunks[:5]:
        title = (getattr(chunk, "source_title", "") or "").strip()
        if title and title not in nodes_seen:
            nodes.append({"name": title, "type": "Document"})
            nodes_seen.add(title)

    return nodes, edges


def _extract_focal_entity(query: str, nodes: list[dict]) -> str:
    """
    Identify the focal entity by matching query tokens against known node names.
    Falls back to cleaned query string if no match found.
    """
    # Strip common question prefixes
    cleaned = re.sub(
        r"^(what is|how do|how does|explain|tell me about|describe)\s+",
        "", query.strip(), flags=re.IGNORECASE
    ).rstrip("?").strip()

    cleaned_lower = cleaned.lower()

    # Prefer exact node name match
    for node in nodes:
        if node["name"].lower() == cleaned_lower:
            return node["name"]

    # Prefer longest partial match (avoids picking a 1-word substring of a longer concept)
    best_match = None
    best_len = 0
    for node in nodes:
        name_lower = node["name"].lower()
        if name_lower in cleaned_lower or cleaned_lower in name_lower:
            if len(node["name"]) > best_len:
                best_match = node["name"]
                best_len = len(node["name"])

    return best_match or cleaned or nodes[0]["name"]


def _detect_domain(nodes: list[dict]) -> str:
    """Keyword-based domain detection for ambient panorama theming."""
    text = " ".join(n["name"].lower() for n in nodes)
    if any(k in text for k in ("neural", "transformer", "attention", "mamba", "llm", "gpu", "model")):
        return "ml"
    if any(k in text for k in ("quantum", "relativity", "particle", "photon", "entropy")):
        return "physics"
    if any(k in text for k in ("protein", "dna", "cell", "genome", "neuron", "synapse")):
        return "biology"
    if any(k in text for k in ("war", "empire", "revolution", "century", "ancient")):
        return "history"
    return "default"


def _build_spatial_nodes(raw_nodes: list[dict], focal_entity: str) -> list[SpatialNode]:
    """Assign spatial profiles; focal node gets scale=1.0 and max radiance."""
    spatial = []
    n = len(raw_nodes)
    for i, node in enumerate(raw_nodes):
        profile = SPATIAL_PROFILES.get(node["type"], DEFAULT_PROFILE).copy()
        is_focal = node["name"] == focal_entity

        # Distribute nodes evenly around the panorama; focal stays at azimuth=0
        azimuth   = 0.0 if is_focal else (360.0 * i / max(n - 1, 1))
        elevation = 0.0 if is_focal else (10.0 * math.sin(2 * math.pi * i / max(n, 1)))

        spatial.append(SpatialNode(
            name      = node["name"],
            type      = node["type"],
            form      = "monolith" if is_focal else profile["form"],
            scale     = 1.0 if is_focal else profile["scale"],
            radiance  = 1.0 if is_focal else profile["radiance"],
            azimuth   = round(azimuth, 2),
            elevation = round(elevation, 2),
        ))
    return spatial


def _build_spatial_edges(raw_edges: list[dict]) -> list[SpatialEdge]:
    style = lambda rel: EDGE_STYLES.get(rel, DEFAULT_EDGE_STYLE)
    return [
        SpatialEdge(
            source   = e["source"],
            relation = e["relation"],
            target   = e["target"],
            color    = style(e["relation"])["color"],
            form     = style(e["relation"])["form"],
            pulse    = style(e["relation"])["pulse"],
        )
        for e in raw_edges
    ]


async def _build_panorama_prompt(
    focal_entity: str,
    nodes: list[SpatialNode],
    edges: list[SpatialEdge],
    domain: str,
    user_prefs=None,
) -> str:
    """Generate a 360° equirectangular panorama prompt for Runway gen4_image."""

    # Compact graph summary for LLM
    node_lines = "\n".join(
        f"- {n.name} ({n.type}, {n.form}, radiance={n.radiance:.1f})"
        for n in nodes[:20]
    )
    edge_lines = "\n".join(
        f"- {e.source} --[{e.relation}]--> {e.target} ({e.color} {e.form}{'  PULSING' if e.pulse else ''})"
        for e in edges[:30]
    )

    domain_hints = {
        "ml":      "Neon circuit patterns, floating tensor grids, GPU monoliths.",
        "physics": "Quantum foam, particle trails, relativistic light bending.",
        "biology": "Bioluminescent organic structures, DNA helices, synaptic webs.",
        "history": "Ancient stone monuments, time-worn archways, sepia light.",
        "default": "Abstract crystalline structures, data streams, cosmic dust.",
    }

    user_context = ""
    if user_prefs:
        pref_chunks = getattr(user_prefs, "chunks", []) or []
        if pref_chunks:
            user_context = f"\nUser interest context: {pref_chunks[0].chunk_content[:150]}"

    user_prompt = (
        f"Focal concept: {focal_entity}\n"
        f"Domain: {domain} — {domain_hints[domain]}\n\n"
        f"Nodes:\n{node_lines}\n\n"
        f"Relationships:\n{edge_lines}"
        f"{user_context}"
    )

    response = await openai.chat.completions.create(
        model="openai/gpt-4.5-preview",
        messages=[
            {"role": "system", "content": PANORAMA_SYSTEM_PROMPT},
            {"role": "user",   "content": user_prompt},
        ],
        max_tokens=160,
        temperature=0.7,
    )

    return response.choices[0].message.content.strip()


# ── CLI test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    async def _test():
        scene = await compile("How do Neural Computers work?")
        print(f"Focal entity : {scene.focal_entity}")
        print(f"Domain       : {scene.domain}")
        print(f"Nodes        : {len(scene.nodes)}")
        print(f"Edges        : {len(scene.edges)}")
        print(f"Contradictions: {scene.has_contradictions}")
        print(f"\nPanorama prompt:\n{scene.prompt}")
        print("\nSpatial nodes (first 5):")
        for n in scene.nodes[:5]:
            print(f"  {n.name:30s} form={n.form:10s} az={n.azimuth:6.1f}° el={n.elevation:5.1f}° scale={n.scale:.1f}")

    asyncio.run(_test())
