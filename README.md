<div align="center">

<br />

```text
  ██████╗ ██████╗ ███████╗███╗   ██╗      ██████╗  █████╗ ██╗   ██╗███████╗███╗   ██╗
 ██╔═══██╗██╔══██╗██╔════╝████╗  ██║      ██╔══██╗██╔══██╗██║   ██║██╔════╝████╗  ██║
 ██║   ██║██████╔╝█████╗  ██╔██╗ ██║█████╗██████╔╝███████║██║   ██║█████╗  ██╔██╗ ██║
 ██║   ██║██╔═══╝ ██╔══╝  ██║╚██╗██║╚════╝██╔══██╗██╔══██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
 ╚██████╔╝██║     ███████╗██║ ╚████║      ██║  ██║██║  ██║ ╚████╔╝ ███████╗██║ ╚████║
  ╚═════╝ ╚═╝     ╚══════╝╚═╝  ╚═══╝      ╚═╝  ╚═╝╚═╝  ╚═╝  ╚═══╝  ╚══════╝╚═╝  ╚═══╝
```

### Local Multi-Agent OSINT / GEOINT Geolocation Platform (`$0` First)

**Multimodal Vision · Local Neural Geo-Prior (PLONK + GeoCLIP) · Venn Spatial Intersection · MegaLoc + XFeat/ALIKED LightGlue · 3D Tactical Globe**

<br />

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-111111?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async%20SSE-111111?style=for-the-badge&logo=fastapi&logoColor=009688)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/React-19%20%2B%20TypeScript-111111?style=for-the-badge&logo=react&logoColor=61DAFB)](https://react.dev/)
[![MapLibre GL 3D](https://img.shields.io/badge/MapLibre%20GL-v5%203D%20Globe-111111?style=for-the-badge&logo=mapbox&logoColor=white)](https://maplibre.org/)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-PLONK%20%2B%20MegaLoc%20%2B%20XFeat-111111?style=for-the-badge&logo=pytorch&logoColor=EE4C2C)](https://pytorch.org/)
[![Gemini & OpenRouter](https://img.shields.io/badge/AI-Gemini%204%20%2B%20OpenRouter-111111?style=for-the-badge&logo=googlegemini&logoColor=8AB4F8)](https://aistudio.google.com/)
[![Cost $0](https://img.shields.io/badge/API%20Cost-%240%20Free%20Tier-0a7d4f?style=for-the-badge)](#100-free-0-stack)
[![License MIT](https://img.shields.io/badge/License-MIT-222222?style=for-the-badge)](LICENSE)

<br />

[Architecture](#system-architecture) · [3-Cycle Funnel](#3-cycle-geospatial-funnel) · [How It Works](#how-it-works-analysis-engines) · [AI Gateway](#resilient-ai-gateway-free-tier-openrouter--paid-tier-1-neon) · [Quickstart](#installation--quickstart) · [Security](#security-ethics--license)

</div>

---

> [!NOTE]
> **Open-Raven** is built to run **100% locally** at **$0 third-party API cost** using the Google AI Studio Free Tier (multi-project rotation), an optional OpenRouter Vision relay, open geospatial sources (*OpenStreetMap, Overpass, Nominatim, Photon, Wikidata, AWS Terrarium DEM, Panoramax, KartaView, Wikimedia*), and a **local CPU PyTorch + ONNX vision stack** (*PLONK_OSV_5M + GeoCLIP neural prior, MegaLoc VPR, XFeat/LighterGlue + ALIKED/LightGlue geometric matching, MAGSAC++, and RapidOCR PP-OCRv6*). A strictly isolated **Paid Tier 1 Gemini API option** is also included to enable **`gemini-4-neon`** without ever touching the free mode.

---

## Overview & Key Capabilities

| Area | Built-In Capabilities |
| :--- | :--- |
| **Multimodal Forensics & Local OCR** | Raw EXIF extraction prior to EXIF orientation transpose, **2-pass** forensic inventory (12+ clue categories + 6-zone HD inspection sheet + 9 high-res clue crops with automatic mirror flip on window reflections), local **RapidOCR (PP-OCRv6 ONNX)** text grounding, and on-demand active **`zoom_inspect_image`** crops. |
| **Cycle 1 Neural Geo-Prior** | Runs **PLONK_OSV_5M** (CVPR 2025 spherical flow matching) + **GeoCLIP** (pre-encoded 100k GPS gallery) directly on raw pixels **in parallel with forensics** (~0 s added wall time) to produce antimeridian-safe probability clusters before the LLM even starts reasoning. |
| **Multi-Photo Triangulation** | Upload **1 to 5 photos** at launch or mid-investigation with a selectable spatial constraint per photo: **`Exact same spot (≤ 30 m)`** or **`Area < 500 m`**, leveraged simultaneously by AI agents and local PyTorch matching. |
| **Specific Search Mode** | Pinpoint a known **region** or **city** upfront (built-in search bar + live administrative boundary hover highlighting on the 3D globe) and **jump straight into Cycle 2**. |
| **Venn Spatial Intersection** | In Cycle 2, draws one geographic zone per independent visual clue and computes their exact curved overlaps to isolate the highest-agreement core on the globe (partial overlaps in green, maximum core in red). |
| **PyTorch Street Hunter (Cycle 3)** | Uniform, OSM-guided street-level sweep across *Panoramax / KartaView / Mapillary / Wikimedia* using **0 LLM API calls**: **MegaLoc** global ranking + **XFeat/LighterGlue** Top-20 pixel verification + **ALIKED/LightGlue** precision arbiter + aerial orthophoto fallback. |
| **Ground & Aerial Verification** | Multi-source *Street Scout* (`50 m → 350 m` + sequence walk refinement), 4-view rectilinear gnomonic 360° unwarping, OpenStreetMap road geometry stitching, 3D mountain horizon profiling, and centered *Esri Zoom 18/19* orthophoto verification. |
| **OceanIR 3D Tactical UI** | **MapLibre GL JS v5** 3D globe, anthracite WebGL starfield, real-time **SSE** agent feed, cycle rollback, false-positive exclusion memory, live agent graph modal, and Markdown / JSON report export. |

---

## System Architecture

```mermaid
flowchart TB
    subgraph FE["3D Tactical Frontend (React 19 + TypeScript + MapLibre GL v5)"]
        UI_DOSSIER["Dossier Panel\n(Multi-Photo + EXIF + Clues)"]
        UI_GLOBE["OceanIR 3D Globe\n(Venn · Candidates · Specific Search)"]
        UI_FEED["Live SSE Feed & Comparator\n(Street-Level + Mini-Map + Agent Graph)"]
    end

    subgraph API["Async FastAPI Backend (REST + SSE Replay Buffer)"]
        ROUTES["/api/investigate · /drilldown · /rollback-cycle\n/extra-photos · /geo/area-at · /openrouter/models"]
        STORE["TTL SessionStore + SSRF-Safe Image Proxy"]
    end

    subgraph AGENTS["Multi-Agent GEOINT Pipeline"]
        ORCH["OrchestratorAgent\n(Cycle Loop · Critique · Verdict)"]
        A1["1. ForensicExtractorAgent\n(EXIF + 2 HD Passes + RapidOCR)"]
        A2["2. GeoHypothesizerAgent\n(OSINT Tools · Zoom · Venn · Cycle 3 Hunter)"]
        A3["3. StreetImageryVerifierAgent\n(Panoramax · KartaView · 360° Gnomonic · Aerial)"]
    end

    subgraph ENGINES["Local Engines & Open Geospatial Tools ($0)"]
        PRIOR["Cycle 1 Local Neural Geo-Prior\n(PLONK_OSV_5M S² Flow + GeoCLIP 100k)"]
        PYTORCH["Cycle 3 Local PyTorch Vision & OCR\n(MegaLoc VPR · XFeat/ALIKED LightGlue · RapidOCR)"]
        GEO["OSM Overpass (Hedged) · Nominatim · Photon\nWikidata · DuckDuckGo · Reverse Image"]
        PHYS["Stitched OSM Road Geometry\n3D DEM Horizon · Esri Satellite Orthophotos"]
    end

    subgraph AI["Hybrid AI Gateway (GeminiGateway · Native Streaming)"]
        FAST["fast role ($0 Free Tier): gemini-3.5-flash-lite\n(Forensics · Zoom · Triage · Verdict)"]
        REASON["reasoning role: Free Tier Rotation\nHydrogen → 3.8-Flash → 3.6-Flash → OpenRouter"]
        PAID["Isolated Paid Tier 1 Option\ngemini-4-neon / 4-hydrogen (when toggled ON)"]
    end

    FE -- "REST + SSE" --> ROUTES
    ROUTES --> STORE
    ROUTES --> ORCH
    ORCH --> PRIOR & A1 & A2 & A3
    A1 --> PYTORCH
    A2 --> GEO & PHYS & PYTORCH
    A3 --> PYTORCH & PHYS
    A1 --> FAST
    A2 & A3 --> REASON
    A2 & A3 -. "if Tier 1 option ON" .-> PAID
    ORCH --> FAST
```

---

## 3-Cycle Geospatial Funnel

Open-Raven narrows the geographic scale step by step so it never guesses a random street prematurely or falls into major-capital bias:

```mermaid
flowchart LR
    START(["Upload 1–5 Photos\n(Standard or Specific Search)"])

    START -- "Standard Mode" --> C1["Cycle 1 · Region / City\nPLONK + GeoCLIP Pixel Prior +\nCalibrated radius: 6.5–35 km (urban)\nor 25–140 km (rural)"]
    START -- "Specific Search\n(Selected Region / City)" --> C2
    C1 -- "Analyst approval\n(or Exclude & Retry)" --> C2["Cycle 2 · District / Sector\nVenn Spatial Intersection +\nCalibrated radius: 0.8–4.5 km (urban)\nor 2–12 km (rural)"]
    C2 -- "Analyst approval\n(or Cycle Rollback)" --> C3["Cycle 3 · Exact Street & Spot\nOSM-Guided Uniform Sweep +\nMegaLoc + XFeat/ALIKED + Street Scout\nCalibrated radius: 15–600 m"]
    C3 --> FINAL(["Locked Verdict\n+ Street View / Panoramax / OSM Links\n+ JSON / Markdown Export"])
```

---

## How It Works: Analysis Engines

Open-Raven does not simply ask an LLM to guess coordinates—every visual clue is cross-checked, filtered, and grounded on the map by **6 complementary engines**.

### 1. Local Neural Geo-Prior & Active HD Zoom (Cycle 1)

- **Pixel-grounded global prior**: while the forensic agent extracts clues, **PLONK_OSV_5M** (a spherical flow-matching model trained on 5M street-level scenes) and **GeoCLIP** (matching against 100,000 pre-encoded GPS coordinates) run locally on CPU to surface the top geographic clusters directly from raw pixels.
- **Zero-hallucination micro-text reading**: **RapidOCR (PP-OCRv6 ONNX)** runs locally on high-resolution crops (automatically flipping window reflections horizontally), and agents can invoke **`zoom_inspect_image`** at any time to zoom into distant road signs, house numbers, or license plates from the full-resolution original image.

---

### 2. Clue Zones & Spatial Intersection (Cycle 2 — GeoSpy Style)

<div align="center">
  <img src="docs/assets/spatial-intersection-geospy.svg" alt="GeoSpy-style multi-clue spatial intersection diagram — Open-Raven" width="100%" />
</div>

<br />

Instead of hunting for a single point blindly, Open-Raven triangulates **by intersecting independent clue footprints**, just like an analyst overlaying translucent sheets on a map:

1. **One zone per visual clue** *(dashed purple ellipses)*: each distinct clue observed in the image—lighting and shadows, vegetation and terrain, architectural style and building materials, street furniture—draws its own plausible geographic footprint inside the Cycle 1 region.
2. **Partial overlaps** *(green)*: wherever multiple ellipses overlap, independent visual clues agree on the same sector. Isolated regions matching only a single clue are naturally deprioritized.
3. **Maximum intersection core** *(red)*: the tight core where **all clues converge simultaneously** shrinks the search footprint dramatically. Open-Raven clips those shapes cleanly inside the search boundary and anchors its top candidates (`01`, `02`…) inside that core before advancing to Cycle 3.

---

### 3. Local PyTorch Street Hunter & OSM-Guided Uniform Sweep (Cycle 3 — 0 LLM Calls)

At street level, sending dozens of public street-view frames to an LLM would be slow and expensive. Open-Raven runs a **100% local CPU vision pipeline** ([local_vision_vpr.py](backend/tools/local_vision_vpr.py) + [cycle3_street_hunter.py](backend/tools/cycle3_street_hunter.py)) in three stages:

- **Stage 1 — Uniform OSM-guided sweep**: collects *Panoramax, KartaView, Mapillary, and Wikimedia* frames across staggered multi-ring tiles plus real OSM road-corridor waypoints. A grid-stratified round-robin selector prevents dense city centers from starving outer streets, and 360° panoramas are projected into 4 distortion-free rectilinear views.
- **Stage 2 — Fast global ranking (`MegaLoc`)**: encodes the target photo(s) and every candidate street view into compact visual fingerprints to rank the most visually consistent streets in seconds.
- **Stage 3 — Pixel-level geometric lock (`XFeat/LighterGlue` + `ALIKED` arbiter)**: verifies the Top-20 street views in ~95 ms/pair using MAGSAC++ epipolar geometry across the whole scene. Any borderline match is automatically arbitrated by `ALIKED-n16 + LightGlue`, crushing false positives on repetitive foliage/bricks while confirming difficult cross-season matches.

---

### 4. 3D Terrain & Horizon Profiling (Rural & Mountain Areas)

In rural or mountainous regions with no street-level coverage, the skyline itself acts as a geographic fingerprint:

- Open-Raven fetches free global elevation tiles (*AWS Terrarium DEM*) around each candidate area.
- From the photographer's hypothesized location and viewing direction, it casts **5 fan rays** across the field of view while accounting for Earth curvature.
- It classifies the resulting skyline (*flat, central peak, U-shaped valley, left-to-right slope, right-to-left slope, ridge wall*) and eliminates candidates whose real horizon contradicts the photograph.

---

### 5. Stitched Road Geometry Matching (OpenStreetMap)

A photographed road encodes strong geometric constraints: compass heading, left or right curve ahead, and T-junctions or crossroads.

- Open-Raven downloads OpenStreetMap road polylines around each candidate, stitches contiguous ways together across split nodes, and measures true heading and curvature.
- Roads bending sharply (~11°+) are tagged as **left** or **right** curves; straight stretches are tagged accordingly, and multi-way junctions are flagged automatically—instantly ruling out straight boulevards when the photo clearly shows a bend or intersection.

---

### 6. Multi-Photo Triangulation

When you have multiple photos from the same scene or neighborhood (up to **5 photos** per investigation), you can upload them together or attach additional shots mid-run with an explicit proximity rule:

- **`Exact same spot (≤ 30 m)`**: photos show the same spot from different angles. Both the AI agents and local PyTorch matching fuse all angles simultaneously.
- **`Area < 500 m`**: photos come from nearby streets in the same district. Agents search for shops, signage, and landmarks co-occurring within a 500-meter radius.

---

## Resilient AI Gateway (Free Tier, OpenRouter & Paid Tier 1 Neon)

Open-Raven pairs an **ultra-resilient `$0` default mode** (native streaming + multi-project key rotation) with a strictly isolated **Paid API (Tier 1) option** for investigations requiring **`gemini-4-neon`** with zero Free Tier `503` spikes:

```mermaid
flowchart LR
    CALL["Agent Call"] --> SPLIT{"Role?"}
    SPLIT -- "fast · always $0 when Free key exists\n(Forensics · Zoom · Triage · Verdict)" --> LITE["gemini-3.5-flash-lite\n(Fast Free Tier)"]
    SPLIT -- "reasoning + Paid Tier 1 ON" --> PAID["Paid Gemini Key (Tier 1)\ngemini-4-neon or 4-hydrogen\n(60 RPM · zero Free Tier 503)"]
    SPLIT -- "reasoning · $0 Free Tier Mode\n(Hypotheses · Venn · Verifier)" --> H1["gemini-4-hydrogen\nHorizontal Rotation\nKey #1 → #2 → ... → #N"]
    H1 -- "429 / 503 wave\n(polite retry + short cooldown)" --> F38["gemini-3.8-flash\nKey #1 → #2 → ... → #N"]
    F38 -- "exhausted" --> F36["gemini-3.6-flash\nKey #1 → #2 → ... → #N"]
    F36 -- "if OpenRouter key set" --> OR["nvidia/nemotron-3.5-super-vl:free\n(OpenRouter Vision)"]
    OR -- "final safety net" --> LITE2["gemini-3.5-flash-lite\n→ gemini-3.1-flash-lite"]
```

- **Smart Role Split (maximum `$0` efficiency)**: forensic extraction, active zoom inspection, visual triage, reverse-image auditing, and final verdict synthesis run on `gemini-3.5-flash-lite` (Free Tier), reserving **100% of reasoning quota** for critical geospatial deduction (Hypotheses, Venn, high-precision verification).
- **Multi-Project Horizontal Rotation (Free Tier)**: each key from a separate Google Cloud project carries its own quota. On `429` or `503` after a polite retry, only the current key enters cooldown while the next key on the **same strong model** seamlessly takes over with full context handoff.
- **Strictly Isolated Paid Tier 1 Option (`gemini-4-neon`)**: toggleable in one click under *AI Settings* (or configured via `GEMINI_PAID_API_KEY` in `.env`). When **OFF**, the paid key is **never called (`$0` guaranteed)**. When **ON**, only reasoning calls route to the Tier 1 key (`gemini-4-neon` or `gemini-4-hydrogen`), while fast tasks stay on your free keys.
- **Hybrid OpenRouter Mode**: adding a free `openrouter.ai/keys` key lets you either run `nvidia/nemotron-3.5-super-vl:free` as your primary model (with automatic fallback to the horizontal Gemini chain) or keep it as an overload relay before `flash-lite`.

---

## 100% Free (`$0`) Stack

| Layer | Technologies & Sources | API Key Required? |
| :--- | :--- | :---: |
| **Multimodal AI** | Google Gemini API (`gemini-4-hydrogen`, `3.8-flash`, `3.6-flash`, `3.5-flash-lite`), optional OpenRouter Vision, **optional Tier 1 `gemini-4-neon`** | Yes (Free · Tier 1 opt.) |
| **Local Neural Geo-Prior** | PyTorch CPU · PLONK_OSV_5M (CVPR 2025) · GeoCLIP (pre-encoded 100k gallery) | No (100% local) |
| **Local Vision & OCR** | PyTorch CPU · MegaLoc (DINOv2-SALAD) · Kornia XFeat/LighterGlue & ALIKED/LightGlue · OpenCV MAGSAC++ · RapidOCR (PP-OCRv6 ONNX) | No (100% local) |
| **3D Globe & Mapping** | MapLibre GL JS v5 · OpenFreeMap Vector Dark · Esri World Imagery Satellite | No |
| **OSINT & Knowledge** | DuckDuckGo (`ddgs`) · Wikipedia · Wikidata SPARQL | No |
| **Geospatial & 3D Terrain** | OpenStreetMap Overpass QL (hedged + validated) · Nominatim · Photon Komoot · AWS Terrarium DEM | No |
| **Street-Level Imagery** | Panoramax STAC · KartaView · Wikimedia Geosearch · *(optional Mapillary Graph v4)* | No *(Mapillary opt.)* |

---

## Installation & Quickstart

### Prerequisites
- **Python 3.11+**
- **Node.js 20+** & `npm`
- One or more free **Google AI Studio** API keys ([aistudio.google.com/apikey](https://aistudio.google.com/apikey)) — *ideally across separate Google Cloud projects to multiply your free quota pool* — and/or an **OpenRouter** key ([openrouter.ai/keys](https://openrouter.ai/keys)).

### 1. Clone & Configure `.env`
```bash
git clone https://github.com/no-samsepi0l/open-Raven.git
cd open-Raven
cp .env.example .env
```
Fill in `.env`:
```dotenv
GEMINI_API_KEY=your_project_1_key
# Optional: comma-separated keys from separate Google Cloud projects for horizontal rotation
GEMINI_API_KEYS=your_project_2_key,your_project_3_key
# Optional: dedicated Paid Tier 1 key to enable gemini-4-neon (never called while toggle is OFF)
GEMINI_PAID_API_KEY=
# Optional: free OpenRouter key (https://openrouter.ai/keys)
OPENROUTER_API_KEY=
```

### 2. Install Backend & Frontend Dependencies
```bash
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
npm --prefix frontend install
```

#### Optional (Recommended) — Enable the Local PyTorch + ONNX Vision Stack (CPU)
```bash
backend/.venv/bin/pip install -e "./backend[vision]"
# Optional PLONK_OSV_5M (install with --no-deps on Python 3.13/3.14 to use modern binary scipy wheels)
backend/.venv/bin/pip install --no-deps diff-plonk
```
> Without this optional extra, Open-Raven runs cleanly and gracefully falls back to standard street-level and VLM verification.

### 3. Start the Application (`:8000` + `:5173`)
```bash
./dev.sh
```
Then open **[http://127.0.0.1:5173](http://127.0.0.1:5173)** in your browser.

---

## CLI, Tests & Benchmark

```bash
# Command-line investigation
backend/.venv/bin/python backend/cli_test.py --cycles 1 /path/to/photo.jpg

# Full unit & integration test suite (57 tests)
backend/.venv/bin/pytest -q

# Frontend TypeScript check & production build
./frontend/node_modules/.bin/tsc -p frontend/tsconfig.json --noEmit
npm --prefix frontend run build

# Secret-leak scan (tracked + untracked files)
bash scripts/check_secrets.sh --all
```

---

## Security, Ethics & License

### Secret Hygiene & Safety Guards
- `.env` and all variants (`**/.env*` except `.env.example`) are strictly excluded via `.gitignore`.
- [`scripts/check_secrets.sh`](scripts/check_secrets.sh) automatically blocks any commit containing a Google `AIza...` key, OpenRouter `sk-...` key, Mapillary token, or GitHub token.
- Keys entered in the UI *AI Settings* panel (Free Tier, Paid Tier 1, OpenRouter) stay confined to browser `localStorage`, live only in RAM per investigation session, and are **never written to state or JSON/Markdown exports**.
- External images are served through an internal regex-validated photo ID proxy (no arbitrary `?url=` parameter, preventing SSRF).

### Responsible Use
Open-Raven is designed for **journalistic fact-checking**, academic research in computer vision / visual geolocation, and **OSINT / CTF / GeoGuessr** challenges. It must never be used for harassment, doxxing, unlawful surveillance of private individuals, or any illegal activity.

### License
Distributed under the **[MIT License](LICENSE)**.
