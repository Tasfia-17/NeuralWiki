# NeuralWiki

Knowledge you can stand inside.

NeuralWiki is an AI agent that turns any concept into a 360-degree world you explore in real time. Type "Quantum Entanglement" and you are standing inside a cosmic panorama, surrounded by floating concept nodes, connected by glowing relationship edges. Click a node and the world evolves around it.

Built for the Build X-Agent Hackathon (xagt.ai).

---

## Demo

Visit the live deployment and type any concept to begin. No login required.

Keyboard controls once inside:
- Drag mouse -- look around the 360-degree world
- WASD -- move through the space
- Scroll wheel -- time travel (2010-2026), nodes shift to sepia (past) or ghostly blue (future)
- C -- highlight contradictions (red pulsing edges)
- G -- reveal knowledge gaps (wireframe ghost nodes)
- P -- cycle perspective agents: Optimist / Skeptic / Historian
- Space -- predict next concept (ghost nodes appear at periphery)

Toolbar buttons in the top bar do the same things for mouse-only users.

---

## Architecture

```
User query
    |
Layer 1: context_compiler.py
    HydraDB full_recall (mode=thinking, graph_context=True)
    GPT-4o-mini converts subgraph to 360-degree panorama prompt
    Output: SpatialNode + SpatialEdge objects with azimuth/elevation
    |
Layer 2: layout_engine.py
    Spherical force-directed layout (80 iterations)
    Focal entity pinned at azimuth=0, elevation=0 (center-front)
    Knowledge Weather detection from graph topology
    Output: PanoramaLayout JSON
    |
Layer 3: frame_assembler.py
    Phase 1: domain panorama from cache (instant)
    Phase 2: query-specific equirectangular panorama via Runway gen4_image (10s)
    Phase 3: hero video via Runway gen4.5 (60s)
    |
Layer 4: interaction_loop.py + interaction.js
    FastAPI WebSocket server
    Handles: init, click, look, frustum, temporal, contradictions, gaps, perspectives, predict
    |
Layer 5: index.html
    Three.js 360-degree sphere renderer
    Equirectangular texture on inside-out sphere (radius 1000)
    Nodes at radius 4 from camera, spherical coordinates
    Knowledge Weather procedural shaders (fog + particles)
```

---

## Knowledge Weather

Derived purely from graph topology -- zero API cost, 60 FPS.

| Graph State | Shader |
|---|---|
| No contradictions, dense graph | Bright ambient, amber particles |
| One CONTRADICTS edge | Stormy fog, red particles |
| Many ENABLES edges | Aurora, green particles |
| Multiple CONTRADICTS edges | Lightning, yellow particles |
| Very few nodes | Dim fog, muted particles |
| Sparse connections | Dawn gradient, warm particles |

---

## Pre-Generation Strategy

Run `python backend/pregen_assets.py` before the demo to cache:

| Asset | Count | Cost |
|---|---|---|
| 360-degree domain panoramas (4096x2048) | 5 | ~$0.30 |
| Concept node textures (512x512) | 30 | ~$0.60 |
| Hero videos (5s, gen4.5) | 5 | ~$1.25 |
| **Total** | | **~$2.15** |

During the demo, 90% of visuals load from cache instantly. 10% generate live to prove the pipeline works.

---

## Setup

### Requirements

- Python 3.12+
- HydraDB account (hydradb.io)
- OpenRouter API key (openrouter.ai) -- routes to GPT-4.5
- Runway ML API key

### Install

```bash
git clone https://github.com/Tasfia-17/NeuralWiki
cd NeuralWiki
pip install -r requirements.txt
```

### Configure

```bash
cp backend/.env.example backend/.env
# Edit backend/.env with your keys
```

```
HYDRA_DB_API_KEY=your_key
TENANT_ID=neuralwiki
OPENROUTER_API_KEY=your_key
RUNWAYML_API_SECRET=your_key
```

### Seed knowledge base

```bash
cd backend
python setup_hydradb.py
```

This ingests sample documents about Neural Computers, Attention Mechanism, and Mamba/SSM -- including a CONTRADICTS edge between Mamba and Transformer to demonstrate the conflict visualization.

### Pre-generate assets (optional but recommended)

```bash
python backend/pregen_assets.py
```

### Run

```bash
uvicorn backend.interaction_loop:app --reload --port 8000
```

Open http://localhost:8000

---

## Deploy to Railway

Railway supports persistent WebSocket connections. Vercel does not (serverless timeout).

1. Push this repo to GitHub
2. Go to railway.app, create a new project from the GitHub repo
3. Set environment variables in the Railway dashboard:
   - HYDRA_DB_API_KEY
   - TENANT_ID
   - OPENAI_API_KEY
   - RUNWAYML_API_SECRET
4. Railway detects `requirements.txt` and `Procfile` automatically
5. Deploy -- live at `https://your-app.up.railway.app`

---

## Project Structure

```
NeuralWiki/
  backend/
    context_compiler.py     Layer 1: HydraDB recall + GPT-4o scene description
    layout_engine.py        Layer 2: spherical force-directed layout + Knowledge Weather
    frame_assembler.py      Layer 3: Runway panorama generation (3-phase async)
    interaction_loop.py     Layer 4: FastAPI WebSocket server
    beyond_visuals.py       Temporal, contradictions, gaps, perspectives, predictions
    pregen_assets.py        Pre-generation script for demo caching
    setup_hydradb.py        One-time knowledge ingestion
    requirements.txt
    .env.example
  frontend/
    index.html              Layer 5: Three.js 360-degree renderer + full UI
    interaction.js          WebSocket client, input encoding
  assets/                   Pre-generated panoramas and textures (populated by pregen_assets.py)
  Procfile                  Railway start command
  railway.toml              Railway config
  requirements.txt          Root-level copy for Railway auto-detection
```

---

## How It Works

### The "standing inside knowledge" effect

A `SphereGeometry(1000)` with `side: THREE.BackSide` and `EquirectangularReflectionMapping` on the texture. The camera sits at the origin. The panorama wraps around the user at radius 1000. Concept nodes float at radius 4 -- close enough to interact with, far enough to feel spatial.

### Progressive reveal

The world loads in three phases:
1. Domain panorama from cache -- instant (0ms)
2. Query-specific panorama from Runway -- crossfades in (~10s)
3. Animated video from Runway gen4.5 -- crossfades in (~60s)

The user sees something immediately and watches the world improve.

### Feedback loop

Every interaction is stored in HydraDB:
- Gaze (which node the center of the screen points at) -- weak signal, stored without inference
- Click + dwell time -- strong signal, stored with `infer=True` to extract preferences
- Navigation path -- stored as session history

Future recalls for the same user are personalized based on this history.

### CONTRADICTS as a visual primitive

Epistemic conflict is not just a data property -- it drives the visual atmosphere. A single CONTRADICTS edge triggers stormy fog and red particles. Multiple CONTRADICTS edges trigger lightning. The contradiction detection feature (C key) pulses those edges red and highlights them in the detail panel.

---

## Built With

- HydraDB -- vector + knowledge graph database with multi-hop graph traversal
- OpenAI GPT-4o-mini -- scene description generation
- Runway gen4_image + gen4.5 -- equirectangular panorama and video generation
- FastAPI + uvicorn -- async WebSocket server
- Three.js 0.165.0 -- 360-degree WebGL renderer
- No frontend framework, no bundler, no build step

---

Built for the Build X-Agent Hackathon (xagt.ai) -- Builder Track
