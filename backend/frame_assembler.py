"""
Layer 3: Panorama Frame Assembly Pipeline
MODE A: Query-specific equirectangular panorama (4096×2048) → hero video (gen4.5)
MODE B: Node textures (512×512 sprites)
MODE C: Domain pre-gen panorama (cache-first, instant load)

Strategy:
  1. Immediately serve pre-generated domain panorama (cache hit, ~0ms)
  2. Async generate query-specific panorama (~10s) → crossfade signal to frontend
  3. Async generate hero video from specific panorama (~60s) → second crossfade
"""

import os
import asyncio
from dataclasses import dataclass
from typing import Optional
from runwayml import RunwayML
from layout_engine import PanoramaLayout, NodeSurface, AmbientLayer

RUNWAY_API_KEY = os.environ.get("RUNWAYML_API_SECRET", "")
_runway = RunwayML(api_key=RUNWAY_API_KEY) if RUNWAY_API_KEY else None

# Pre-generated domain panoramas live in assets/panoramas/{domain}.png
ASSETS_DIR = os.path.join(os.path.dirname(__file__), "..", "assets")


@dataclass
class AssembledFrame:
    layout:           PanoramaLayout
    domain_pano_url:  Optional[str]   # instant: pre-gen domain panorama
    specific_pano_url: Optional[str]  # ~10s: query-specific panorama (crossfade target)
    hero_video_url:   Optional[str]   # ~60s: animated video from specific panorama


# ── Cache helpers ─────────────────────────────────────────────────────────────

def _cached_domain_panorama(domain: str) -> Optional[str]:
    """Return local file path if pre-generated domain panorama exists."""
    try:
        from pregen_assets import get_panorama
        url = get_panorama(domain)
        if url:
            return url
    except ImportError:
        pass
    # Fallback: check assets dir directly
    path = os.path.join(ASSETS_DIR, "panoramas", f"{domain}.png")
    return f"/assets/panoramas/{domain}.png" if os.path.exists(path) else None


def _cached_node_texture(entity_type: str) -> Optional[str]:
    try:
        from pregen_assets import get_node_texture
        return get_node_texture(entity_type)
    except ImportError:
        return None


# ── Runway generation helpers (sync, run in executor) ────────────────────────

def _gen_equirect_panorama_sync(prompt: str) -> str:
    """Generate 4096×2048 equirectangular panorama via Runway gen4_image."""
    equirect_prompt = (
        f"{prompt} "
        "Equirectangular projection, seamless 360-degree wrap, "
        "left edge matches right edge exactly, top is zenith, bottom is nadir. "
        "No text, no UI elements, no watermarks."
    )
    task = _runway.text_to_image.create(
        model="gen4_image",
        ratio="4096:2048",
        prompt_text=equirect_prompt,
    ).wait_for_task_output()
    return task.output[0]


def _gen_hero_video_sync(image_url: str, prompt: str) -> str:
    """Animate the specific panorama into a 5s video via Runway gen4.5."""
    motion_prompt = (
        f"Slow ambient drift through: {prompt}. "
        "Gentle parallax, particle flow, no fast movement, cinematic."
    )
    task = _runway.image_to_video.create(
        model="gen4.5",
        prompt_image=image_url,
        prompt_text=motion_prompt,
        ratio="1280:720",
        duration=5,
    ).wait_for_task_output()
    return task.output[0]


def _gen_node_texture_sync(node: NodeSurface) -> str:
    cached = _cached_node_texture(node.entity_type)
    if cached:
        return cached
    prompt = (
        f"Abstract icon for '{node.entity_name}' ({node.entity_type}, {node.form}). "
        "Dark space background, glowing aura, no text, 512×512, icon-style, "
        f"{'bright blue' if node.render_style == 'vivid' else 'red pulsing' if node.render_style == 'tension' else 'soft white'}."
    )
    task = _runway.text_to_image.create(
        model="gen4_image",
        ratio="1:1",
        prompt_text=prompt,
    ).wait_for_task_output()
    return task.output[0]


# ── Async assembly tasks ──────────────────────────────────────────────────────

async def _generate_specific_panorama(layout: PanoramaLayout) -> str:
    """Generate query-specific equirectangular panorama (~10s)."""
    loop = asyncio.get_event_loop()
    url  = await loop.run_in_executor(None, _gen_equirect_panorama_sync, layout.scene_prompt)
    layout.ambient.specific_url = url
    return url


async def _generate_hero_video(image_url: str, layout: PanoramaLayout) -> str:
    """Animate specific panorama into video (~60s)."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _gen_hero_video_sync, image_url, layout.scene_prompt)


async def _generate_node_textures(layout: PanoramaLayout, max_nodes: int = 8) -> None:
    """Fill texture_url on top-N nodes by visual_weight (parallel)."""
    if not _runway:
        return
    loop  = asyncio.get_event_loop()
    nodes = sorted(layout.nodes, key=lambda n: -n.visual_weight)[:max_nodes]
    urls  = await asyncio.gather(
        *[loop.run_in_executor(None, _gen_node_texture_sync, n) for n in nodes],
        return_exceptions=True,
    )
    for node, url in zip(nodes, urls):
        if isinstance(url, str):
            node.texture_url = url


# ── Main entry point ──────────────────────────────────────────────────────────

async def assemble(layout: PanoramaLayout) -> AssembledFrame:
    """
    Full Layer 3 pipeline.

    Returns immediately with domain_pano_url (pre-gen, instant).
    specific_pano_url and hero_video_url are filled async and pushed
    over WebSocket by interaction_loop.py as they complete.
    """
    # Step 1: instant domain panorama (cache hit)
    domain_url = _cached_domain_panorama(layout.ambient.domain)
    layout.ambient.texture_url = domain_url

    if not _runway:
        return AssembledFrame(
            layout=layout,
            domain_pano_url=domain_url,
            specific_pano_url=None,
            hero_video_url=None,
        )

    # Step 2+3: specific panorama then video (sequential — video needs image)
    # Node textures run in parallel with panorama generation
    specific_url = None
    video_url    = None

    async def _pano_then_video():
        nonlocal specific_url, video_url
        specific_url = await _generate_specific_panorama(layout)
        video_url    = await _generate_hero_video(specific_url, layout)

    await asyncio.gather(
        _pano_then_video(),
        _generate_node_textures(layout),
    )

    return AssembledFrame(
        layout=layout,
        domain_pano_url=domain_url,
        specific_pano_url=specific_url,
        hero_video_url=video_url,
    )


# ── CLI test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import asyncio
    from context_compiler import compile as compile_scene

    async def _test():
        scene  = await compile_scene("How do Neural Computers work?")
        from layout_engine import build_layout
        layout = build_layout(scene)

        if not RUNWAY_API_KEY:
            print("RUNWAYML_API_SECRET not set — testing cache path only")
            frame = await assemble(layout)
            print(f"Domain panorama : {frame.domain_pano_url}")
            print(f"Specific panorama: {frame.specific_pano_url}")
            print(f"Hero video      : {frame.hero_video_url}")
            print(f"Node textures   : {sum(1 for n in frame.layout.nodes if n.texture_url)}")
            return

        print("Assembling (domain pano instant, specific ~10s, video ~60s)...")
        frame = await assemble(layout)
        print(f"Domain panorama : {frame.domain_pano_url}")
        print(f"Specific panorama: {frame.specific_pano_url}")
        print(f"Hero video      : {frame.hero_video_url}")
        print(f"Node textures   : {sum(1 for n in frame.layout.nodes if n.texture_url)}/{len(frame.layout.nodes)}")

    asyncio.run(_test())
