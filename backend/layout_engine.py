"""
Layer 2: Panorama Layout Engine
Takes Layer 1 SceneDescription → produces PanoramaLayout JSON.
Surfaces: NODE_SURFACE (spherical coords), EDGE_SURFACE, CONTEXT_PANEL, AMBIENT_LAYER
"""

import math
import random
from dataclasses import dataclass, field, asdict
from typing import Optional
from context_compiler import SceneDescription, SpatialNode, SpatialEdge

# ── Knowledge Weather states ──────────────────────────────────────────────────
# Derived from graph topology; drives Three.js procedural shaders.
WEATHER_STATES = {
    "clear_consensus":  {"label": "Clear Consensus",  "shader": "bright_ambient"},
    "active_debate":    {"label": "Active Debate",     "shader": "stormy_fog"},
    "new_discovery":    {"label": "New Discovery",     "shader": "aurora"},
    "paradigm_shift":   {"label": "Paradigm Shift",    "shader": "lightning"},
    "forgotten_idea":   {"label": "Forgotten Idea",    "shader": "dim_fog"},
    "emerging_field":   {"label": "Emerging Field",    "shader": "dawn_gradient"},
}

EDGE_COLORS = {
    "PROPOSES":    "#FFD700",
    "PROPOSED_BY": "#FFD700",
    "CONTRADICTS": "#FF2222",
    "ENABLES":     "#00FF88",
    "REFINES":     "#4488FF",
    "CITES":       "#FFFFFF",
    "SIMILAR_TO":  "#AA88FF",
}
DEFAULT_EDGE_COLOR = "#AAAAAA"

DOMAIN_PANORAMA_PROMPTS = {
    "ml":      ("360 equirectangular cybernetic cityscape, crystalline towers representing AI concepts, "
                "neon circuits, dark space, data particles, seamless wrap, 8K"),
    "physics": ("360 equirectangular cosmic archipelago, floating islands, quantum particle effects, "
                "nebula background, relativistic light bending, seamless wrap, 8K"),
    "biology": ("360 equirectangular cellular organism interior, organic membrane structures, "
                "DNA helixes, bioluminescent, seamless wrap, 8K"),
    "history": ("360 equirectangular ancient ruins, archaeological strata, stone monuments, "
                "temporal layers, golden hour, seamless wrap, 8K"),
    "default": ("360 equirectangular abstract knowledge space, floating geometric forms, "
                "luminous connections, dark void, seamless wrap, 8K"),
}


# ── Output dataclasses ────────────────────────────────────────────────────────

@dataclass
class NodeSurface:
    surface_type:  str   = "NODE_SURFACE"
    id:            str   = ""
    entity_name:   str   = ""
    entity_type:   str   = "Concept"
    form:          str   = "orb"        # tower|orb|archive|avatar|crystal|portal|monolith
    # Spherical position (degrees) — Three.js converts to Cartesian on sphere
    azimuth:       float = 0.0          # 0–360° around Y axis
    elevation:     float = 0.0          # -90° (nadir) to +90° (zenith)
    sphere_radius: float = 4.0          # distance from camera (all nodes same shell)
    visual_weight: float = 0.5          # 0–1, drives size + brightness
    render_style:  str   = "normal"     # vivid|normal|tension|ghosted
    hydradb_uri:   str   = ""
    texture_url:   Optional[str] = None


@dataclass
class EdgeSurface:
    surface_type: str  = "EDGE_SURFACE"
    id:           str  = ""
    source_id:    str  = ""
    target_id:    str  = ""
    relation:     str  = ""
    color:        str  = "#AAAAAA"
    form:         str  = "thread"       # beam|rift|bridge|stair|thread
    animated:     bool = True
    pulse:        bool = False


@dataclass
class ContextPanel:
    surface_type:  str  = "CONTEXT_PANEL"
    anchor_node_id: str = ""
    visible:       bool = False
    content:       dict = field(default_factory=dict)


@dataclass
class AmbientLayer:
    surface_type:      str           = "AMBIENT_LAYER"
    domain:            str           = "default"
    panorama_prompt:   str           = ""   # equirectangular prompt for Runway
    weather_state:     str           = "clear_consensus"
    weather_shader:    str           = "bright_ambient"
    texture_url:       Optional[str] = None  # pre-gen domain panorama (filled by Layer 3)
    specific_url:      Optional[str] = None  # query-specific panorama (crossfade target)


@dataclass
class PanoramaLayout:
    focal_entity: str
    scene_prompt: str           # equirectangular panorama prompt for Runway
    domain:       str
    nodes:        list
    edges:        list
    context_panels: list
    ambient:      AmbientLayer
    has_contradictions: bool = False

    def to_dict(self) -> dict:
        return {
            "focal_entity":      self.focal_entity,
            "scene_prompt":      self.scene_prompt,
            "domain":            self.domain,
            "has_contradictions": self.has_contradictions,
            "nodes":             [asdict(n) for n in self.nodes],
            "edges":             [asdict(e) for e in self.edges],
            "context_panels":    [asdict(p) for p in self.context_panels],
            "ambient":           asdict(self.ambient),
        }


# ── Spherical force-directed layout ──────────────────────────────────────────
# Operates in (azimuth, elevation) space; focal node pinned at (0°, 0°).

def _spherical_force_directed(
    nodes: list[SpatialNode],
    edges: list[SpatialEdge],
    focal_name: str,
    iterations: int = 80,
) -> dict[str, tuple[float, float]]:
    """Returns {name: (azimuth_deg, elevation_deg)}."""
    names = [n.name for n in nodes]
    if not names:
        return {}

    # Seed from Layer 1 spatial profiles (already distributed)
    pos: dict[str, list[float]] = {
        n.name: [n.azimuth, n.elevation] for n in nodes
    }
    # Focal always at center-front
    pos[focal_name] = [0.0, 0.0]

    edge_pairs = {(e.source, e.target) for e in edges} | {(e.target, e.source) for e in edges}

    for _ in range(iterations):
        forces: dict[str, list[float]] = {n: [0.0, 0.0] for n in names}

        # Repulsion (angular distance)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                daz = pos[a][0] - pos[b][0]
                del_ = pos[a][1] - pos[b][1]
                dist = max(math.hypot(daz, del_), 0.5)
                rep = 80.0 / (dist * dist)
                forces[a][0] += rep * daz / dist
                forces[a][1] += rep * del_ / dist
                forces[b][0] -= rep * daz / dist
                forces[b][1] -= rep * del_ / dist

        # Attraction along edges
        for e in edges:
            s, t = e.source, e.target
            if s not in pos or t not in pos:
                continue
            daz = pos[t][0] - pos[s][0]
            del_ = pos[t][1] - pos[s][1]
            dist = max(math.hypot(daz, del_), 0.5)
            att = dist * 0.04
            forces[s][0] += att * daz / dist
            forces[s][1] += att * del_ / dist
            forces[t][0] -= att * daz / dist
            forces[t][1] -= att * del_ / dist

        for n in names:
            if n == focal_name:
                continue  # focal stays pinned
            pos[n][0] = (pos[n][0] + forces[n][0]) % 360.0
            pos[n][1] = max(-60.0, min(60.0, pos[n][1] + forces[n][1]))

    return {n: (round(pos[n][0], 2), round(pos[n][1], 2)) for n in names}


# ── Knowledge Weather detection ───────────────────────────────────────────────

def _detect_weather(nodes: list[SpatialNode], edges: list[SpatialEdge]) -> tuple[str, str]:
    """Returns (weather_state_key, shader_name)."""
    n_nodes = len(nodes)
    n_edges = len(edges)
    contradictions = sum(1 for e in edges if e.relation == "CONTRADICTS")
    enables        = sum(1 for e in edges if e.relation == "ENABLES")
    density        = n_edges / max(n_nodes, 1)

    if contradictions >= 2:
        return "paradigm_shift", "lightning"
    if contradictions == 1:
        return "active_debate", "stormy_fog"
    if enables >= 3 and density > 1.5:
        return "new_discovery", "aurora"
    if n_nodes <= 3:
        return "forgotten_idea", "dim_fog"
    if density < 0.5:
        return "emerging_field", "dawn_gradient"
    return "clear_consensus", "bright_ambient"


# ── Main entry point ──────────────────────────────────────────────────────────

def build_layout(scene: SceneDescription) -> PanoramaLayout:
    """Convert SceneDescription → PanoramaLayout with spherical coordinates."""

    # Spherical force-directed positions
    positions = _spherical_force_directed(scene.nodes, scene.edges, scene.focal_entity)

    # Edge degree for visual_weight
    edge_count: dict[str, int] = {}
    for e in scene.edges:
        edge_count[e.source] = edge_count.get(e.source, 0) + 1
        edge_count[e.target] = edge_count.get(e.target, 0) + 1
    max_deg = max(edge_count.values(), default=1)

    # NODE_SURFACEs
    node_surfaces: list[NodeSurface] = []
    node_id_map:   dict[str, str]    = {}

    for i, n in enumerate(scene.nodes):
        nid = f"node_{i}"
        node_id_map[n.name] = nid
        az, el = positions.get(n.name, (0.0, 0.0))
        is_focal = (n.name == scene.focal_entity)
        weight   = 1.0 if is_focal else 0.3 + 0.6 * (edge_count.get(n.name, 0) / max_deg)

        has_contradiction = any(
            e.relation == "CONTRADICTS" and n.name in (e.source, e.target)
            for e in scene.edges
        )
        render_style = "tension" if has_contradiction else ("vivid" if is_focal else "normal")

        node_surfaces.append(NodeSurface(
            id            = nid,
            entity_name   = n.name,
            entity_type   = n.type,
            form          = n.form,
            azimuth       = az,
            elevation     = el,
            sphere_radius = 4.0,
            visual_weight = round(weight, 2),
            render_style  = render_style,
            hydradb_uri   = f"hydradb://{n.name.replace(' ', '_').lower()}",
        ))

    # EDGE_SURFACEs
    edge_surfaces: list[EdgeSurface] = []
    for i, e in enumerate(scene.edges):
        edge_surfaces.append(EdgeSurface(
            id        = f"edge_{i}",
            source_id = node_id_map.get(e.source, ""),
            target_id = node_id_map.get(e.target, ""),
            relation  = e.relation,
            color     = EDGE_COLORS.get(e.relation, DEFAULT_EDGE_COLOR),
            form      = e.form,
            animated  = True,
            pulse     = e.pulse,
        ))

    # CONTEXT_PANELs
    context_panels = [
        ContextPanel(
            anchor_node_id = ns.id,
            visible        = False,
            content        = {"entity": ns.entity_name, "type": ns.entity_type, "form": ns.form},
        )
        for ns in node_surfaces
    ]

    # Knowledge Weather
    weather_key, shader = _detect_weather(scene.nodes, scene.edges)

    # AMBIENT_LAYER
    ambient = AmbientLayer(
        domain          = scene.domain,
        panorama_prompt = DOMAIN_PANORAMA_PROMPTS[scene.domain],
        weather_state   = weather_key,
        weather_shader  = shader,
    )

    return PanoramaLayout(
        focal_entity       = scene.focal_entity,
        scene_prompt       = scene.prompt,
        domain             = scene.domain,
        nodes              = node_surfaces,
        edges              = edge_surfaces,
        context_panels     = context_panels,
        ambient            = ambient,
        has_contradictions = scene.has_contradictions,
    )


# ── CLI test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json, asyncio
    from context_compiler import compile as compile_scene

    async def _test():
        scene  = await compile_scene("How do Neural Computers work?")
        layout = build_layout(scene)
        data   = layout.to_dict()
        print(f"Domain         : {data['domain']}")
        print(f"Weather        : {data['ambient']['weather_state']} → shader={data['ambient']['weather_shader']}")
        print(f"Nodes          : {len(data['nodes'])}")
        print(f"Edges          : {len(data['edges'])}")
        print(f"Contradictions : {data['has_contradictions']}")
        print(f"Panorama prompt: {data['ambient']['panorama_prompt'][:80]}...")
        print("\nSpatial nodes (first 5):")
        for n in data["nodes"][:5]:
            print(f"  {n['entity_name']:30s} az={n['azimuth']:6.1f}° el={n['elevation']:5.1f}° "
                  f"form={n['form']:10s} weight={n['visual_weight']:.2f}")

    asyncio.run(_test())
