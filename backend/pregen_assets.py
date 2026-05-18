"""
Pre-generation script — run BEFORE the hackathon demo.
Generates and caches:
  - 50 node textures (5 entity types × 10 visual variants)
  - 10 edge animations (5 relation types × 2 variants)
  - 5 ambient backgrounds (one per domain)
Saves everything to assets/ as JSON manifest + image files.
"""

import os
import json
import time
import base64
import urllib.request
from pathlib import Path
from runwayml import RunwayML, TaskFailedError

client = RunwayML(api_key=os.environ["RUNWAYML_API_SECRET"])
ASSETS_DIR = Path(__file__).parent.parent / "assets"
ASSETS_DIR.mkdir(exist_ok=True)
MANIFEST_PATH = ASSETS_DIR / "manifest.json"

# ── Asset definitions ─────────────────────────────────────────────────────────

NODE_TYPES = {
    "Concept": [
        "abstract glowing orb, electric blue, neural network aura, dark space, no text",
        "crystalline geometric shape, cyan glow, particle field, dark background",
    ],
    "Person": [
        "golden humanoid silhouette, warm light halo, dark space, no text",
        "amber glowing figure outline, soft radiance, cosmic background",
    ],
    "Document": [
        "white luminous scroll shape, data streams, dark background, no text",
        "bright rectangular light panel, text lines as light, dark space",
    ],
    "Claim": [
        "pulsing red-white diamond shape, assertion energy, dark space, no text",
        "sharp angular form, white core, red edge glow, dark background",
    ],
    "Event": [
        "starburst explosion shape, timeline threads, gold and white, dark space",
        "radial burst node, temporal rings, bright center, dark background",
    ],
}

EDGE_TYPES = {
    "PROPOSES":    "golden flowing ribbon, directional particle stream, dark space, no text",
    "CONTRADICTS": "red pulsing thread, tension energy, opposing forces, dark background",
    "ENABLES":     "green flowing connection, enabling energy, growth particles, dark space",
    "CITES":       "white dashed ribbon, reference link, subtle glow, dark background",
    "REFINES":     "blue gradient ribbon, refinement flow, smooth particles, dark space",
}

AMBIENT_DOMAINS = {
    "ml":      "neural network topology visualization, gradient flows, latent space geometry, deep space, no text, panoramic",
    "physics": "quantum particle field, wave functions, dark matter visualization, cosmic background, no text, panoramic",
    "biology": "cellular biology visualization, DNA double helix, bioluminescent organisms, dark background, no text, panoramic",
    "history": "ancient map overlays, timeline threads, archaeological layers, dark atmospheric, no text, panoramic",
    "default": "deep space nebula, particle flow, cosmic energy, dark background, no text, panoramic",
}

# ── Equirectangular 360° domain panoramas ─────────────────────────────────────
PANORAMA_DOMAINS = {
    "ml":      ("360 equirectangular cybernetic cityscape, crystalline towers representing AI concepts, "
                "neon circuits, dark space, data particles, seamless wrap, 8K, no text"),
    "physics": ("360 equirectangular cosmic archipelago, floating islands, quantum particle effects, "
                "nebula background, relativistic light bending, seamless wrap, 8K, no text"),
    "biology": ("360 equirectangular cellular organism interior, organic membrane structures, "
                "DNA helixes, bioluminescent, seamless wrap, 8K, no text"),
    "history": ("360 equirectangular ancient ruins, archaeological strata, stone monuments, "
                "temporal layers, golden hour, seamless wrap, 8K, no text"),
    "default": ("360 equirectangular abstract knowledge space, floating geometric forms, "
                "luminous connections, dark void, seamless wrap, 8K, no text"),
}

# ── Hero video motion prompts (one per domain) ────────────────────────────────
HERO_MOTION_PROMPTS = {
    "ml":      "Slow drift through cybernetic cityscape, neon data streams flow, nodes pulse gently.",
    "physics": "Gentle parallax through cosmic archipelago, quantum particles drift, nebula breathes.",
    "biology": "Slow float through cellular interior, bioluminescent pulses, DNA helixes rotate.",
    "history": "Slow pan over ancient ruins, golden light shifts, temporal layers shimmer.",
    "default": "Ambient drift through abstract space, geometric forms rotate slowly, light flows.",
}


# ── Generation helpers ────────────────────────────────────────────────────────

def _download(url: str, path: Path):
    urllib.request.urlretrieve(url, path)


def _gen_image(prompt: str, ratio: str = "1:1") -> str:
    """Returns image URL from Runway gen4_image."""
    task = client.text_to_image.create(
        model="gen4_image",
        ratio=ratio,
        prompt_text=prompt,
    ).wait_for_task_output()
    return task.output[0]


def _gen_video(image_url: str, motion_prompt: str) -> str:
    """Returns video URL from Runway gen4.5."""
    task = client.image_to_video.create(
        model="gen4.5",
        prompt_image=image_url,
        prompt_text=motion_prompt,
        ratio="1280:720",
        duration=5,
    ).wait_for_task_output()
    return task.output[0]


# ── Pre-generation runs ───────────────────────────────────────────────────────

def pregenerate_nodes(manifest: dict):
    print("\n── Node textures ──────────────────────────────")
    manifest.setdefault("nodes", {})
    for entity_type, prompts in NODE_TYPES.items():
        manifest["nodes"].setdefault(entity_type, [])
        for i, prompt in enumerate(prompts):
            key = f"{entity_type}_{i}"
            if key in [e.get("key") for e in manifest["nodes"][entity_type]]:
                print(f"  skip {key} (cached)")
                continue
            print(f"  generating {key}...")
            try:
                url = _gen_image(prompt, ratio="1:1")
                fname = f"node_{entity_type.lower()}_{i}.png"
                _download(url, ASSETS_DIR / fname)
                manifest["nodes"][entity_type].append({"key": key, "file": fname, "url": url})
                _save(manifest)
                time.sleep(1)  # rate limit courtesy
            except TaskFailedError as e:
                print(f"  FAILED {key}: {e}")


def pregenerate_edges(manifest: dict):
    print("\n── Edge animations ────────────────────────────")
    manifest.setdefault("edges", {})
    for relation, prompt in EDGE_TYPES.items():
        if relation in manifest["edges"]:
            print(f"  skip {relation} (cached)")
            continue
        print(f"  generating {relation}...")
        try:
            # Static texture first
            img_url = _gen_image(
                f"256x1024 horizontal ribbon, {prompt}, no text",
                ratio="1:2"
            )
            fname_img = f"edge_{relation.lower()}.png"
            _download(img_url, ASSETS_DIR / fname_img)

            # Animate it
            video_url = _gen_video(
                img_url,
                f"Slow directional particle flow along ribbon. {prompt}. Subtle loop."
            )
            fname_vid = f"edge_{relation.lower()}.mp4"
            _download(video_url, ASSETS_DIR / fname_vid)

            manifest["edges"][relation] = {
                "image": fname_img,
                "video": fname_vid,
                "image_url": img_url,
                "video_url": video_url,
            }
            _save(manifest)
            time.sleep(1)
        except TaskFailedError as e:
            print(f"  FAILED {relation}: {e}")


def pregenerate_ambients(manifest: dict):
    print("\n── Ambient backgrounds ────────────────────────")
    manifest.setdefault("ambients", {})
    for domain, prompt in AMBIENT_DOMAINS.items():
        if domain in manifest["ambients"]:
            print(f"  skip {domain} (cached)")
            continue
        print(f"  generating {domain}...")
        try:
            url = _gen_image(prompt, ratio="1920:1080")
            fname = f"ambient_{domain}.png"
            _download(url, ASSETS_DIR / fname)
            manifest["ambients"][domain] = {"file": fname, "url": url}
            _save(manifest)
            time.sleep(1)
        except TaskFailedError as e:
            print(f"  FAILED {domain}: {e}")


def pregenerate_panoramas(manifest: dict):
    """Pre-generate 5 equirectangular 360° domain panoramas (4096×2048)."""
    print("\n── 360° Domain Panoramas ──────────────────────")
    pano_dir = ASSETS_DIR / "panoramas"
    pano_dir.mkdir(exist_ok=True)
    manifest.setdefault("panoramas", {})
    for domain, prompt in PANORAMA_DOMAINS.items():
        if domain in manifest["panoramas"]:
            print(f"  skip {domain} (cached)")
            continue
        print(f"  generating panorama: {domain}...")
        try:
            url   = _gen_image(prompt, ratio="4096:2048")
            fname = f"{domain}.png"
            _download(url, pano_dir / fname)
            manifest["panoramas"][domain] = {"file": f"panoramas/{fname}", "url": url}
            _save(manifest)
            time.sleep(1)
        except TaskFailedError as e:
            print(f"  FAILED {domain}: {e}")


def pregenerate_hero_videos(manifest: dict):
    """Pre-generate 5 hero animations (one per domain, 5s each)."""
    print("\n── Hero Videos ────────────────────────────────")
    manifest.setdefault("hero_videos", {})
    for domain in PANORAMA_DOMAINS:
        if domain in manifest["hero_videos"]:
            print(f"  skip {domain} (cached)")
            continue
        pano_entry = manifest.get("panoramas", {}).get(domain)
        if not pano_entry:
            print(f"  skip {domain} (no panorama yet — run panoramas first)")
            continue
        print(f"  generating hero video: {domain}...")
        try:
            video_url = _gen_video(pano_entry["url"], HERO_MOTION_PROMPTS[domain])
            fname     = f"hero_{domain}.mp4"
            _download(video_url, ASSETS_DIR / fname)
            manifest["hero_videos"][domain] = {"file": fname, "url": video_url}
            _save(manifest)
            time.sleep(1)
        except TaskFailedError as e:
            print(f"  FAILED {domain}: {e}")


def _save(manifest: dict):
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))


# ── Manifest lookup (used at runtime by frame_assembler) ─────────────────────

def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return {}


def get_node_texture(entity_type: str, variant: int = 0) -> str | None:
    """Returns local file path for a pre-generated node texture."""
    m = load_manifest()
    entries = m.get("nodes", {}).get(entity_type, [])
    if not entries:
        entries = m.get("nodes", {}).get("Concept", [])  # fallback
    if not entries:
        return None
    entry = entries[variant % len(entries)]
    path = ASSETS_DIR / entry["file"]
    return str(path) if path.exists() else entry.get("url")


def get_edge_asset(relation: str) -> dict | None:
    """Returns {image, video} paths for a pre-generated edge."""
    m = load_manifest()
    entry = m.get("edges", {}).get(relation)
    if not entry:
        return None
    return {
        "image": str(ASSETS_DIR / entry["image"]) if (ASSETS_DIR / entry["image"]).exists() else entry.get("image_url"),
        "video": str(ASSETS_DIR / entry["video"]) if (ASSETS_DIR / entry["video"]).exists() else entry.get("video_url"),
    }


def get_ambient(domain: str) -> str | None:
    """Returns local file path for a pre-generated ambient background."""
    m = load_manifest()
    entry = m.get("ambients", {}).get(domain) or m.get("ambients", {}).get("default")
    if not entry:
        return None
    path = ASSETS_DIR / entry["file"]
    return str(path) if path.exists() else entry.get("url")


def get_panorama(domain: str) -> str | None:
    """Returns local file path for a pre-generated 360° equirectangular panorama."""
    m = load_manifest()
    entry = m.get("panoramas", {}).get(domain) or m.get("panoramas", {}).get("default")
    if not entry:
        return None
    path = ASSETS_DIR / entry["file"]
    return str(path) if path.exists() else entry.get("url")


def get_hero_video(domain: str) -> str | None:
    """Returns local file path for a pre-generated hero video."""
    m = load_manifest()
    entry = m.get("hero_videos", {}).get(domain) or m.get("hero_videos", {}).get("default")
    if not entry:
        return None
    path = ASSETS_DIR / entry["file"]
    return str(path) if path.exists() else entry.get("url")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    manifest = json.loads(MANIFEST_PATH.read_text()) if MANIFEST_PATH.exists() else {}
    print(f"Assets dir: {ASSETS_DIR}")
    print(f"Existing manifest keys: {list(manifest.keys())}")

    pregenerate_nodes(manifest)
    pregenerate_edges(manifest)
    pregenerate_ambients(manifest)
    pregenerate_panoramas(manifest)    # 5 × equirectangular 360° (~$0.30)
    pregenerate_hero_videos(manifest)  # 5 × 5s hero videos (~$1.25)

    print(f"\nDone. Manifest saved to {MANIFEST_PATH}")
    print(f"Node types cached  : {list(manifest.get('nodes', {}).keys())}")
    print(f"Edge types cached  : {list(manifest.get('edges', {}).keys())}")
    print(f"Ambient domains    : {list(manifest.get('ambients', {}).keys())}")
    print(f"Panoramas cached   : {list(manifest.get('panoramas', {}).keys())}")
    print(f"Hero videos cached : {list(manifest.get('hero_videos', {}).keys())}")
