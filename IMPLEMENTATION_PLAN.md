# IMPLEMENTATION PLAN — Open-Raven (Multi-Agent OSINT / GEOINT Tool)

> **Status:** Phase 0 approved (adjustments integrated) — Moving into Phase 1  
> **Objective:** A local full-stack AI image geolocation application inspired by **GeoSpy (Raven)**, powered by a **Gemini** multi-agent pipeline at **$0 by default**, visually verifying hypotheses against real street-level imagery (**Panoramax**, **Mapillary**, **Wikimedia Commons**) and ready for future desktop packaging (**Tauri / Electron + Python sidecar**).

---

## 1. Global Architecture & Engineering Principles

### 1.1 Decoupled Overview (Desktop-Ready)

```mermaid
flowchart LR
    subgraph UI["Frontend SPA (React 19 + Vite + TS + MapLibre GL v5 3D Globe)"]
        A[Image Viewer & BBoxes]
        B[Raven Tactical 3D Globe]
        C[Live SSE Feed & Comparator]
        D[Model Selector & Export]
    end

    subgraph API["Backend Sidecar (FastAPI + Python 3.11+ Async)"]
        E["REST API + SSE Stream<br/>/api/models, /api/investigate, /stream"]
        F["GeminiGateway<br/>Semaphore + RPM Limiter + Backoff + Fallback"]
        G["OrchestratorAgent<br/>State Machine + Critique Loop"]
        H1[ForensicExtractorAgent]
        H2[GeoHypothesizerAgent]
        H3[StreetImageryVerifierAgent]
    end

    subgraph EXT["100% Free Real Data Sources (Zero Mocks)"]
        S1["Gemini API (google-genai)<br/>Hydrogen / 3.8-Flash / 3.5-Flash-Lite"]
        S2["OSINT Web<br/>DuckDuckGo (ddgs) + Wikipedia / Wikidata"]
        S3["OSM Geospatial<br/>Overpass API + Nominatim / Photon"]
        S4["Street Imagery Providers<br/>Panoramax STAC + Mapillary v4 + Wikimedia"]
    end

    UI <-->|"REST JSON / Multipart + SSE<br/>VITE_API_BASE_URL"| E
    E --> G
    G --> H1 & H2 & H3
    H1 & H2 & H3 --> F --> S1
    H2 --> S2 & S3
    H3 --> S4
```

### 1.2 Guiding Principles
- **Zero simulation / zero silent mocks:** Every external provider performs real asynchronous HTTP requests (`httpx.AsyncClient`). If an optional API key is missing (e.g., `MAPILLARY_ACCESS_TOKEN`), the provider is explicitly marked `disabled` and skipped without fabricating results.
- **$0 by default (Gemini Free Tier):**
  - `GEMINI_REASONING_MODEL=gemini-4-hydrogen` (`thinking_level="medium"` by default, `"high"` for hypothesis generation and arbitration, **never** passing `temperature` or `top_p`).
  - `GEMINI_FAST_MODEL=gemini-3.5-flash-lite` (triage, lightweight structured extraction, formatting).
  - `GEMINI_FALLBACK_MODEL=gemini-3.8-flash` (automatic failover when Hydrogen hits `429` quota/rate limits).
  - Web search powered by `ddgs` + Wikipedia/Wikidata (Google Search Grounding disabled by default via `enable_search_grounding=false`).
- **Image normalization & strict bounding-box alignment:**
  - EXIF/XMP/GPS metadata is always extracted from the **raw image** before any transformation.
  - `PIL.ImageOps.exif_transpose()` is then systematically applied to normalize pixel orientation for both the copy sent to Gemini and the image served to the UI (eliminating any rotational offset in bounding boxes).
  - The copy sent to Gemini is resized to **2048 px maximum on the longest side** (preserving quota and latency), while the full-resolution transposed original is retained for tactical zooming in the UI.
  - Bounding box coordinates explicitly follow Gemini's normalized **`[0, 1000]`** scale (`ymin, xmin, ymax, xmax`), validated by Pydantic v2.
- **Security & Network Hygiene:**
  - Street-level image proxy operates strictly by internal ID (`/api/investigations/{id}/photos/{photo_id}`), never accepting an arbitrary `?url=` query parameter (SSRF prevention), with automatic TTL cleanup of temporary files and expired sessions.
  - Mandatory Python validation of every generated Overpass QL query before execution (mandatory bounded `bbox` or `around:` filter, `[timeout:15]`, explicit `out center 25;` limit).
  - Immediate cancellation via `POST /api/investigations/{id}/cancel` interrupting the `asyncio` task to preserve Gemini quota.
- **Desktop Readiness:**
  - Backend URL strictly centralized in `frontend/src/config.ts` (`VITE_API_BASE_URL`, default `http://127.0.0.1:8000`).
  - CORS configured for `localhost`, `127.0.0.1`, `tauri://localhost`, and `app://-`.
  - Backend requires zero external database (in-memory session state + temporary investigation image cache with automatic TTL purging), ready for sidecar compilation (`PyInstaller` / `Nuitka`).
  - Unified local startup via `dev.sh` and `Makefile`.

---

## 2. Complete Project Tree

```text
open-Raven/
├── IMPLEMENTATION_PLAN.md                 # This architecture document (Phase 0)
├── .env.example                           # Documented environment variables
├── .gitignore
├── Makefile                               # dev, install, test, lint commands
├── dev.sh                                 # Starts backend (uvicorn) + frontend (vite) in 1 command
│
├── backend/
│   ├── pyproject.toml                     # Python dependencies (FastAPI, google-genai, httpx, ddgs, ...)
│   ├── requirements.txt                   # Direct pip export for quick installation
│   ├── cli_test.py                        # Terminal GEOINT CLI test script (<image_path>)
│   ├── main.py                            # FastAPI entry point, lifespan, CORS, router mounting
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py                      # Pydantic Settings (.env), provider constants
│   │   ├── model_registry.py              # Model catalog (Free/Paid, capabilities, Hydrogen rules)
│   │   ├── gemini_client.py               # GeminiGateway: semaphore, RPM, 429 backoff, auto fallback
│   │   ├── rate_limiter.py                # Sliding-window RPM limiter + per-model CircuitBreaker
│   │   ├── sse.py                         # Per-investigation_id EventBus (asyncio.Queue + replay buffer)
│   │   └── session_store.py               # In-memory investigation store + TTL image proxy cache
│   │
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── models.py                      # ModelInfo, ModelConfigOverride, ProviderStatus
│   │   ├── investigation.py               # InvestigationState, Clues, BBox, Candidates, Verdict
│   │   └── events.py                      # SSEEventType + typed payloads for all SSE events
│   │
│   ├── prompts/
│   │   ├── geoint_playbook.md             # Detailed OSINT/GEOINT playbook (plates, bollards, poles, ...)
│   │   ├── forensic_prompt.py             # ForensicExtractorAgent instructions (with [ymin,xmin,ymax,xmax] BBoxes)
│   │   ├── hypothesizer_prompt.py         # GeoHypothesizerAgent instructions (Macro->Micro + Overpass QL)
│   │   ├── verifier_prompt.py             # StreetImageryVerifierAgent instructions (geometric comparison)
│   │   └── orchestrator_prompt.py         # Final synthesis & refinement critique instructions
│   │
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── exif_extractor.py              # EXIF/XMP/GPS extraction (Pillow + ExifRead) + ratios/dimensions
│   │   ├── image_utils.py                 # EXIF orientation normalization, resizing, 360° -> perspective crop
│   │   ├── web_search.py                  # Free web search via ddgs + Wikipedia/Wikidata APIs
│   │   ├── osm_geospatial.py              # Overpass QL (with mirror failover) + Nominatim / Photon
│   │   └── external_links.py              # Link builder (Google Maps/SV, OSM, Panoramax, Mapillary)
│   │
│   ├── providers/
│   │   ├── __init__.py
│   │   ├── base.py                        # Abstract StreetImageryProvider interface + azimuth scoring
│   │   ├── panoramax.py                   # Panoramax STAC API (api.panoramax.xyz, no API key)
│   │   ├── mapillary.py                   # Mapillary Graph API v4 (bbox < 0.01°, optional token)
│   │   ├── wikimedia.py                   # Wikimedia Commons Geosearch API (namespace 6, no API key)
│   │   ├── google_street_view.py          # Clean skeleton ready for future extension (disabled by default)
│   │   └── aggregator.py                  # Parallel 50m -> 150m fallback execution + deduplication/azimuth sort
│   │
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base.py                        # BaseAgent base class (gateway access, SSE emitter)
│   │   ├── forensic_extractor.py          # Agent 1: EXIF + forensic vision + bounding boxes
│   │   ├── geo_hypothesizer.py            # Agent 2: Macro->Micro funnel + Tool Calling loop + Overpass
│   │   ├── street_verifier.py             # Agent 3: StreetImageryAggregator + strict multimodal comparison
│   │   └── orchestrator.py                # Agent 4: State machine, critique loop (<80%), final verdict
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py                      # /api/health, /api/models, /api/providers/status, /api/investigate, SSE, export, proxy
│   │
│   └── tests/
│       ├── conftest.py
│       ├── test_exif_no_metadata.py       # Edge case: image without EXIF
│       ├── test_rate_limit_fallback.py    # Edge case: HTTP 429 -> backoff -> fallback_model + SSE model_switched
│       ├── test_no_street_coverage.py     # Edge case: area with no Panoramax/Mapillary -> satellite fallback
│       ├── test_providers_integration.py  # Real Panoramax, Wikimedia, Overpass, Nominatim, ddgs tests
│       └── test_pipeline_e2e.py           # Full Orchestrator + SSE cycle test
│
└── frontend/
    ├── package.json                       # React 19, Vite, TS, Tailwind CSS v4, maplibre-gl v5, lucide-react
    ├── tsconfig.json
    ├── vite.config.ts
    ├── index.html
    └── src/
        ├── main.tsx
        ├── App.tsx                        # Fullscreen 3-column resizable shell + TopBar
        ├── config.ts                      # Centralized config (VITE_API_BASE_URL, map tiles)
        ├── styles/
        │   └── globals.css                # GEOINT design system (#09090b, glassmorphism, radar/target animations)
        ├── types/
        │   └── geoint.ts                  # Strict TypeScript mirror of Pydantic schemas & SSE events
        ├── hooks/
        │   ├── useModelSettings.ts        # /api/models loader + localStorage persistence
        │   ├── useInvestigation.ts        # POST /api/investigate upload + EventSource SSE subscription + state
        │   └── useResizablePanels.ts      # Smooth resizing of the 3 columns
        ├── services/
        │   └── api.ts                     # Typed HTTP client (models, providers, investigate, cancel, export)
        └── components/
            ├── topbar/
            │   ├── TopBar.tsx             # Tactical top bar
            │   ├── ModelQuickSelector.tsx # Quick dropdown with Free / Paid badges
            │   ├── AiSettingsPanel.tsx    # AI Settings panel (custom ID, thinking_level, cycles, grounding)
            │   ├── ProviderStatusBar.tsx  # Live status indicators for Gemini, DDG, OSM, Panoramax, Mapillary, Wikimedia
            │   └── ExportMenu.tsx         # Markdown / JSON report export
            ├── left-panel/
            │   ├── DossierPanel.tsx       # Left column: drag & drop upload + viewer + EXIF
            │   ├── ImageViewer.tsx        # Smooth zoom/pan + interactive SVG Bounding Boxes layer
            │   └── ExifDrawer.tsx         # Collapsible EXIF/XMP/GPS metadata drawer
            ├── map/
            │   ├── TacticalGlobeMap.tsx   # Raven/OceanIR/GeoAxis-style MapLibre v5 3D Globe + cinematic flyTo
            │   ├── mapStyles.ts           # Carbon-black Dark Matter OSINT + Esri Satellite + sky/atmosphere styles
            │   ├── MapHudOverlay.tsx      # Tactical HUD (LAT/LNG/AZIMUTH, Dark/Satellite/2D-3D toggle, SV/OSM links)
            │   └── TargetLockMarker.tsx   # Animated target lock reticle + numbered candidate markers with tooltips
            └── right-panel/
                ├── FeedAndComparePanel.tsx # Right column: Live Feed + Comparator tabs / split view
                ├── LiveAgentFeed.tsx      # Real-time SSE feed (agents, model switches, DDG/Overpass queries)
                ├── QueryAccordion.tsx     # Collapsible monospace block for Overpass QL & DuckDuckGo results
                ├── VisualComparator.tsx   # Side-by-side + before/after slider comparator + score + matches
                └── VerdictSummaryCard.tsx # Final verdict card (coordinates, error margin, confidence, links)
```

---

## 3. `.env.example` Configuration & Model Registry

### 3.1 `.env.example` File
```env
# === Gemini API (Required - $0 Free Tier supported) ===
GEMINI_API_KEY=your_gemini_api_key_here

# Default models ($0 on Free Tier)
GEMINI_REASONING_MODEL=gemini-4-hydrogen
GEMINI_FAST_MODEL=gemini-3.5-flash-lite
GEMINI_FALLBACK_MODEL=gemini-3.8-flash

# === Pipeline settings ===
MAX_CYCLES=2
MAX_CANDIDATES=3
RATE_LIMIT_RPM=10
DEFAULT_THINKING_LEVEL=medium
ENABLE_SEARCH_GROUNDING=false

# === Optional geospatial providers (Free) ===
# Optional: free at https://www.mapillary.com/dashboard/developers
MAPILLARY_ACCESS_TOKEN=

# === Local server (Desktop-ready) ===
BACKEND_HOST=127.0.0.1
BACKEND_PORT=8000
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173,tauri://localhost
HTTP_USER_AGENT=OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)
```

### 3.2 Model Registry (`backend/core/model_registry.py`)

Each preset model is described with its exact API constraints to prevent SDK errors:

| Model ID | UI Label | Badge | `supports_thinking_level` | Allowed Levels | Strict API Constraints |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `gemini-4-hydrogen` | Gemini 4 Hydrogen | `Free` | `true` | `low`, `medium`, `high`, `xhigh` | **Strictly forbidden** to pass `temperature` or `top_p`. Default `medium`, `high` for hypotheses/arbitration. |
| `gemini-3.8-flash` | Gemini 3.8 Flash | `Free` | `true` | `low`, `medium`, `high` | Preferred fallback on Hydrogen `429`. |
| `gemini-3.5-flash-lite` | Gemini 3.5 Flash-Lite | `Free` | `false` | `[]` | Default fast model (triage, formatting, lightweight extraction). |
| `gemini-4-neon` | Gemini 4 Neon | `Paid` | `true` | `low`, `medium`, `high`, `xhigh` | Optional (paid tier). |
| `gemini-4-carbon` | Gemini 4 Carbon | `Paid` | `true` | `low`, `medium`, `high`, `xhigh` | Optional (paid tier). |
| `gemini-4-argon` | Gemini 4 Argon | `Paid` | `true` | `low`, `medium`, `high`, `xhigh` | Optional (paid tier). |
| *Custom ID* | Custom Model | `Custom` | `auto` | `low`, `medium`, `high`, `xhigh` | Accepted dynamically without restart; sends `thinking_level` only if supported (with clean fallback without `thinking_config` on SDK `400` error). |

---

## 4. Pydantic v2 Schemas (`backend/schemas/`)

### 4.1 Configuration & Provider Models (`backend/schemas/models.py`)

```python
from typing import Literal
from pydantic import BaseModel, Field

ThinkingLevel = Literal["low", "medium", "high", "xhigh"]
ModelTier = Literal["free", "paid", "custom"]

class ModelInfo(BaseModel):
    id: str
    display_name: str
    tier: ModelTier
    badge_label: Literal["Free", "Paid", "Custom"]
    supports_thinking_level: bool
    allowed_thinking_levels: list[ThinkingLevel] = Field(default_factory=list)
    disallow_sampling_params: bool = False  # True for gemini-4-hydrogen
    recommended_roles: list[Literal["reasoning", "fast", "fallback"]] = Field(default_factory=list)
    is_active_reasoning: bool = False
    is_active_fast: bool = False
    is_active_fallback: bool = False
    description: str = ""

class ModelsResponse(BaseModel):
    models: list[ModelInfo]
    defaults: "ModelConfigOverride"

class ModelConfigOverride(BaseModel):
    reasoning_model: str | None = Field(default=None, description="Override for GEMINI_REASONING_MODEL")
    fast_model: str | None = Field(default=None, description="Override for GEMINI_FAST_MODEL")
    fallback_model: str | None = Field(default=None, description="Override for GEMINI_FALLBACK_MODEL")
    thinking_level: ThinkingLevel | None = Field(default=None)
    max_cycles: int | None = Field(default=None, ge=1, le=3)
    enable_search_grounding: bool | None = Field(default=None)

class ResolvedModelConfig(BaseModel):
    reasoning_model: str
    fast_model: str
    fallback_model: str
    thinking_level: ThinkingLevel
    max_cycles: int = Field(ge=1, le=3)
    max_candidates: int = Field(ge=1, le=5)
    enable_search_grounding: bool = False

class ProviderStatusItem(BaseModel):
    id: Literal["gemini", "duckduckgo", "osm_overpass", "panoramax", "mapillary", "wikimedia"]
    name: str
    status: Literal["ready", "degraded", "disabled", "error"]
    requires_key: bool
    configured: bool
    detail: str

class ProvidersStatusResponse(BaseModel):
    providers: list[ProviderStatusItem]
```

### 4.2 Shared Investigation State (`backend/schemas/investigation.py`)

```python
from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field
from .models import ResolvedModelConfig

ClueCategory = Literal[
    "license_plate", "road_sign", "bollard", "utility_pole", "architecture",
    "road_marking", "vegetation", "sun_shadow", "language_script",
    "business_sign", "transit", "landmark", "topography", "other"
]

class BoundingBox(BaseModel):
    """Gemini normalized coordinates [ymin, xmin, ymax, xmax] strictly on the [0, 1000] scale."""
    scale: Literal[1000] = Field(default=1000, description="Explicit Gemini normalized scale [0, 1000]")
    ymin: int = Field(ge=0, le=1000)
    xmin: int = Field(ge=0, le=1000)
    ymax: int = Field(ge=0, le=1000)
    xmax: int = Field(ge=0, le=1000)

    @model_validator(mode="after")
    def check_ordering(self) -> "BoundingBox":
        if self.ymax <= self.ymin or self.xmax <= self.xmin:
            raise ValueError("Invalid BoundingBox: requires ymax > ymin and xmax > xmin on [0, 1000]")
        return self

class ExifMetadata(BaseModel):
    has_exif: bool = False
    width: int
    height: int
    aspect_ratio: float
    format: str
    camera_make: str | None = None
    camera_model: str | None = None
    datetime_original: str | None = None
    gps_lat: float | None = None
    gps_lng: float | None = None
    gps_altitude_m: float | None = None
    gps_img_direction_deg: float | None = None
    focal_length_mm: float | None = None
    raw_tags: dict[str, str] = Field(default_factory=dict)

class VisualClue(BaseModel):
    id: str
    category: ClueCategory
    label: str
    description: str
    ocr_text: str | None = None
    geo_implication: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox | None = None

class ForensicReport(BaseModel):
    summary: str
    estimated_hemisphere: Literal["north", "south", "unknown"] = "unknown"
    estimated_sun_azimuth_deg: float | None = None
    estimated_camera_heading_deg: float | None = None
    driving_side: Literal["left", "right", "unknown"] = "unknown"
    detected_languages: list[str] = Field(default_factory=list)
    ocr_strings: list[str] = Field(default_factory=list)
    clues: list[VisualClue] = Field(default_factory=list)
    initial_region_hints: list[str] = Field(default_factory=list)
    model_used: str

class WebSearchRecord(BaseModel):
    id: str
    cycle: int
    source: Literal["duckduckgo", "wikipedia", "wikidata", "google_grounding"]
    query: str
    result_count: int
    snippets: list[dict[str, str]] = Field(default_factory=list)  # title, url, snippet
    duration_ms: int

class OverpassQueryRecord(BaseModel):
    id: str
    cycle: int
    purpose: str
    query_ql: str
    endpoint_used: str
    elements_found: int
    extracted_points: list[dict[str, float | str]] = Field(default_factory=list)
    error: str | None = None
    duration_ms: int

class GeoZone(BaseModel):
    """Search zone that contracts from Macro -> Micro on the globe."""
    level: Literal["world", "continent", "country", "region", "city", "district", "street"]
    label: str
    center_lat: float
    center_lng: float
    radius_km: float
    bbox: tuple[float, float, float, float] | None = None  # [min_lng, min_lat, max_lng, max_lat]

class GeoCandidate(BaseModel):
    id: str
    rank: int = Field(ge=1)
    cycle: int = Field(ge=1)
    name: str
    country: str
    region: str | None = None
    city: str | None = None
    street_hint: str | None = None
    lat: float = Field(ge=-90.0, le=90.0)
    lng: float = Field(ge=-180.0, le=180.0)
    uncertainty_radius_m: float = Field(gt=0.0)
    prior_confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    supporting_clues: list[str] = Field(default_factory=list)
    source: Literal["exif_gps", "overpass", "nominatim", "web_search", "visual_reasoning"]

class StreetPhoto(BaseModel):
    id: str
    provider: Literal["panoramax", "mapillary", "wikimedia", "google_street_view"]
    image_url: str
    proxy_url: str | None = None          # /api/investigations/{id}/photos/{photo_id} (internal ID only, never ?url=)
    viewer_url: str | None = None         # External interactive viewer link
    lat: float
    lng: float
    distance_m: float
    compass_angle_deg: float | None = None
    azimuth_delta_deg: float | None = None
    is_panorama_360: bool = False
    captured_at: str | None = None
    attribution: str | None = None

class VisualVerificationResult(BaseModel):
    candidate_id: str
    cycle: int
    street_coverage_found: bool
    search_radius_used_m: int              # 50 or 150
    providers_queried: list[str] = Field(default_factory=list)
    photos_inspected: list[StreetPhoto] = Field(default_factory=list)
    best_photo: StreetPhoto | None = None
    visual_match_score: int = Field(ge=0, le=100)
    matches: list[str] = Field(default_factory=list)
    mismatches: list[str] = Field(default_factory=list)
    geometric_notes: str = ""
    satellite_fallback_note: str | None = None
    model_used: str

class CycleCritique(BaseModel):
    cycle: int
    best_score: int
    rejected_candidates: list[str]
    failure_reasons: list[str]
    refinement_directives: list[str]

class VerificationLinks(BaseModel):
    google_maps: str
    google_street_view: str
    openstreetmap: str
    panoramax: str
    mapillary: str

class FinalVerdict(BaseModel):
    lat: float
    lng: float
    estimated_error_m: float
    confidence_score: int = Field(ge=0, le=100)
    visual_match_score: int = Field(ge=0, le=100)
    location_label: str
    country: str
    region: str | None = None
    city: str | None = None
    address_or_street: str | None = None
    best_candidate_id: str | None = None
    best_evidence_photo: StreetPhoto | None = None
    street_coverage_available: bool
    summary: str
    key_evidence: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    verification_links: VerificationLinks

class InvestigationState(BaseModel):
    investigation_id: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"] = "queued"
    created_at: datetime
    completed_at: datetime | None = None
    filename: str
    image_url: str
    config: ResolvedModelConfig
    active_reasoning_model: str
    current_cycle: int = 1
    exif: ExifMetadata | None = None
    forensic_report: ForensicReport | None = None
    zone_history: list[GeoZone] = Field(default_factory=list)
    web_searches: list[WebSearchRecord] = Field(default_factory=list)
    overpass_queries: list[OverpassQueryRecord] = Field(default_factory=list)
    candidates: list[GeoCandidate] = Field(default_factory=list)
    verifications: list[VisualVerificationResult] = Field(default_factory=list)
    critiques: list[CycleCritique] = Field(default_factory=list)
    verdict: FinalVerdict | None = None
    error_message: str | None = None
```

### 4.3 SSE Event Contract (`backend/schemas/events.py`)

All events emitted on the SSE stream follow a uniform envelope:
```json
{
  "event_id": 14,
  "type": "candidate_verified",
  "timestamp": "2026-11-26T18:55:12.401Z",
  "cycle": 1,
  "agent": "StreetImageryVerifierAgent",
  "payload": { ... }
}
```

| SSE Event (`event:`) | Emitting Agent | Key Payload | UI Reaction |
| :--- | :--- | :--- | :--- |
| `agent_started` | All | `{ agent, step, model, thinking_level, message }` | Active cyan badge + Live Feed entry |
| `model_switched` | `GeminiGateway` | `{ from_model, to_model, reason, http_status, retry_after_s }` | Amber alert in feed + active model pill update |
| `exif_extracted` | `ForensicExtractorAgent` | `ExifMetadata` | Populates EXIF drawer (and centers map if GPS is present) |
| `clue_detected` | `ForensicExtractorAgent` | `VisualClue` | Adds clickable clue to the feed |
| `bbox_ready` | `ForensicExtractorAgent` | `{ clues: list[VisualClue] }` | Enables the SVG bounding box overlay on the image viewer |
| `web_search` | `GeoHypothesizerAgent` | `WebSearchRecord` | Collapsible DDG/Wikipedia accordion in the feed |
| `overpass_query` | `GeoHypothesizerAgent` | `OverpassQueryRecord` | Monospace Overpass QL accordion + extracted OSM points |
| `map_zone_updated` | `GeoHypothesizerAgent` / `OrchestratorAgent` | `{ zone: GeoZone, candidates?: list[GeoCandidate] }` | Animated search circle contraction on the 3D Globe + candidate markers |
| `candidate_verified` | `StreetImageryVerifierAgent` | `VisualVerificationResult` | Updates candidate score, color badge, and Visual Comparator |
| `cycle_refined` | `OrchestratorAgent` | `CycleCritique` | Cycle divider + failure reasons and new directives |
| `final_report` | `OrchestratorAgent` | `{ verdict: FinalVerdict, state_summary }` | Triggers **slow Raven-style cinematic `flyTo`**, locks target, opens final verdict |
| `error` | `OrchestratorAgent` | `{ code, message, recoverable }` | Clear error notification (no silent crash) |
| `heartbeat` | `SSE Manager` | `{ ts }` | Connection keep-alive every 15 s |

---

## 5. REST Endpoints & SSE Stream (`backend/api/routes.py`)

| Method | Route | Input | Output | Role |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | — | `{ status, version, uptime_s }` | Healthcheck (used by `dev.sh` and future Desktop sidecar) |
| `GET` | `/api/models` | — | `ModelsResponse` | Model catalog (`Free`/`Paid`), `thinking_level` support, active `.env` models |
| `GET` | `/api/providers/status` | — | `ProvidersStatusResponse` | Live status of Gemini, DuckDuckGo, OSM/Overpass, Panoramax, Mapillary, Wikimedia |
| `POST` | `/api/investigate` | `multipart/form-data`: `image` (JPEG/PNG/WEBP/HEIC max 20 MB) + `model_config` (optional JSON string of `ModelConfigOverride`) | `202 Accepted`: `{ investigation_id, status, stream_url, image_url, resolved_config }` | Creates the investigation, dynamically overrides config without restart, launches the async pipeline |
| `GET` | `/api/investigations/{id}/stream` | Optional query `last_event_id` | `text/event-stream` (SSE) | Real-time stream with **replay buffer** of already-emitted events (zero race condition between `POST` and `EventSource`) |
| `GET` | `/api/investigations/{id}` | — | `InvestigationState` | Full JSON snapshot of the investigation |
| `POST` | `/api/investigations/{id}/cancel` | — | `{ investigation_id, status: "cancelled" }` | Immediately interrupts the running `asyncio` task (`task.cancel()`) to preserve Gemini quota |
| `GET` | `/api/investigations/{id}/image` | — | `image/*` | Serves the full-resolution EXIF-transposed (`exif_transpose`) target image for UI zoom |
| `GET` | `/api/investigations/{id}/photos/{photo_id}` | — | `image/jpeg` | Secure internal-ID proxy for street-level photos (never accepts arbitrary `?url=`, anti-SSRF/CORS/TTL, temporary files purged by TTL) |
| `GET` | `/api/investigations/{id}/export` | `?format=markdown\|json` | `text/markdown` or `application/json` (`Content-Disposition: attachment`) | Full GEOINT dossier export |

---

## 6. Multi-Agent Architecture (Pure-Python State Machine)

### 6.1 State Machine Diagram (`OrchestratorAgent`)

```mermaid
stateDiagram-v2
    [*] --> FORENSIC_EXTRACTION
    FORENSIC_EXTRACTION --> HYPOTHESIS_GENERATION: Exif + Clues + BBoxes
    HYPOTHESIS_GENERATION --> STREET_VERIFICATION: Top 3..5 Candidates
    STREET_VERIFICATION --> ARBITRATION: Visual Match Scores
    ARBITRATION --> CYCLE_REFINEMENT: best_score < 80 AND cycle < max_cycles
    CYCLE_REFINEMENT --> HYPOTHESIS_GENERATION: Failure reasons + new constraints
    ARBITRATION --> FINAL_SYNTHESIS: best_score >= 80 OR cycle >= max_cycles
    FINAL_SYNTHESIS --> [*]: FinalVerdict + SSE final_report
```

### 6.2 Details of the 4 Agents (`backend/agents/`)

1. **`ForensicExtractorAgent` (`forensic_extractor.py`)**
   - **Deterministic step (pure Python):** `exif_extractor.py` extracts EXIF/XMP/GPS (Pillow + ExifRead), resolution, aspect ratio, orientation, focal length, and compass heading (`GPSImgDirection`). If EXIF GPS coordinates exist, they are flagged as a **priority hypothesis requiring visual verification** (since EXIF data may be missing or spoofed).
   - **Multimodal Vision step (`reasoning_model`, `thinking_level=config.thinking_level`, default `medium`):**
     - Injects the full `backend/prompts/geoint_playbook.md` covering license plate formats/colors, road signage & typography, bollards & reflectors, utility poles/insulators, road markings, architecture & roofing, vegetation/biomes, shadow analysis & solar azimuth, and languages/scripts/storefronts.
     - Extracts structured `VisualClue` records with confidence scores and **normalized bounding boxes `[ymin, xmin, ymax, xmax]`** (0..1000) for every localizable clue in the image.
   - **Events emitted:** `agent_started`, `exif_extracted`, `clue_detected` (per clue), `bbox_ready`.

2. **`GeoHypothesizerAgent` (`geo_hypothesizer.py`)**
   - **Macro -> Micro funnel:** Explicitly refines `Continent/Country` -> `Region/City` -> `District` -> `Streets/Intersections`, emitting `map_zone_updated` on each significant narrowing.
   - **Native Tool Calling loop (`google-genai`, `reasoning_model`, `thinking_level="high"` or higher if configured by the user):**
     - Tool `web_search(query, region)`: queries `ddgs` (DuckDuckGo Search) asynchronously (`asyncio.to_thread` + timeout).
     - Tool `wiki_lookup(query, lang)`: queries free Wikipedia / Wikidata APIs for monuments, squares, transit networks, and local businesses.
     - Tool `geocode_place(query, country_code)`: queries Nominatim (respecting 1 req/s + User-Agent) with **Photon** (`photon.komoot.io`) fallback.
     - Tool `run_overpass_ql(query_ql, purpose)`: executes a dynamically generated **Overpass QL** query when multiple spatial constraints coexist (e.g., `amenity=pharmacy` within 100 m of a `railway=tram_stop` and a specific intersection); **strict mandatory Python validation before execution** enforces a bounded `bbox` or `around:` filter, `[timeout:15]`, and an explicit `out center 25;` limit, with automatic failover across Overpass mirrors on HTTP `429`/`504`.
     - If `enable_search_grounding=true`, additionally enables `types.Tool(google_search=types.GoogleSearch())`.
   - **Structured output (fast 2nd pass or closing tool):** Produces a ranked top 3–5 (`MAX_CANDIDATES`, default 3 for verification) `GeoCandidate` list with `(lat, lng)` and `uncertainty_radius_m`.
   - **Refinement cycle (`cycle >= 2`):** Receives the full `CycleCritique` (rejected candidates, observed visual mismatches, new leads) to avoid repeating invalidated areas.

3. **`StreetImageryVerifierAgent` (`street_verifier.py`)**
   - **Abstract `StreetImageryProvider` interface (`backend/providers/base.py`):**
     ```python
     class StreetImageryProvider(ABC):
         name: str
         @abstractmethod
         def is_available(self) -> bool: ...
         @abstractmethod
         async def search_nearby(
             self, lat: float, lng: float, radius_m: int,
             preferred_azimuth_deg: float | None = None, limit: int = 6
         ) -> list[StreetPhoto]: ...
     ```
   - **Real parallel implementations (`StreetImageryAggregator`):**
     1. **`PanoramaxProvider`**: `GET https://api.panoramax.xyz/api/search?bbox=...&limit=12`, reads `properties["view:azimuth"]`, `pers:interior_orientation.field_of_view` (360° detection), and `assets.sd.href` / `assets.hd.href`.
     2. **`MapillaryProvider`**: `GET https://graph.mapillary.com/images?bbox=...&fields=id,geometry,compass_angle,is_pano,thumb_1024_url,captured_at` (bbox strictly `< 0.01°`, enabled only when `MAPILLARY_ACCESS_TOKEN` is configured).
     3. **`WikimediaCommonsProvider`**: `GET https://commons.wikimedia.org/w/api.php?action=query&generator=geosearch&ggsnamespace=6&ggscoord=lat|lng&ggsradius=...&prop=imageinfo|coordinates&iiprop=url|mime|extmetadata&iiurlwidth=1024&format=json`, strict filter on `image/jpeg|png|webp`.
     4. **`GoogleStreetViewProvider`**: documented abstract/skeleton class (`is_available() -> False`) ready for future integration without refactoring the aggregator.
   - **Radius & azimuth ranking strategy:**
     - Parallel query within a **50 m** radius. If no usable photo is found, automatically expands to **150 m**.
     - Ranks photos by combining distance to the candidate point and angular consistency (`compass_angle` / `view:azimuth` vs. estimated camera heading or bearing toward the target point).
     - For 360° equirectangular panoramas (Panoramax/Mapillary), downloads and extracts targeted perspective crops (or 2 directional views if heading is uncertain) to present Gemini with comparable views free of extreme distortion.
   - **Strict multimodal comparison (`reasoning_model`):**
     - Simultaneously submits the target image + up to 3 best candidate street photos (JPEG bytes cached in the local proxy for guaranteed UI rendering).
     - Strict geometric evaluation checklist: floor/window count and alignment, facade materials, street furniture (streetlights, bollards, signs), road width and curvature, skyline/terrain horizon.
     - Returns `visual_match_score` (0–100), explicit `matches` / `mismatches` lists, and best-evidence photo ID.
     - **No street-level coverage:** if none of the 3 providers returns an image within 150 m, `street_coverage_found=False`, `satellite_fallback_note` clearly explains the missing coverage, and the UI automatically switches the comparator panel to the **Esri satellite view** centered on the candidate.

4. **`OrchestratorAgent` (`orchestrator.py`)**
   - Drives state transitions and checks `cancel_event` between every step.
   - **Critique loop:**
     - If `max(visual_match_score) < 80` and `cycle < config.max_cycles`, uses `reasoning_model` (`thinking_level="high"`) to synthesize a `CycleCritique` (specific failure causes, underused clues, new queries to try), emits `cycle_refined`, and re-runs `GeoHypothesizerAgent` -> `StreetImageryVerifierAgent`.
   - **Final arbitration:**
     - Compiles `FinalVerdict` with `(lat, lng)` coordinates, `estimated_error_m`, `confidence_score`, best visual evidence, and 5 direct manual verification links (`Google Maps`, `Google Street View` with `heading`, `OpenStreetMap`, `Panoramax`, `Mapillary`).
     - Emits `final_report`.

---

## 7. Rate-Limiting, Backoff & Automatic Fallback

### 7.1 `GeminiGateway` Architecture (`backend/core/gemini_client.py` + `rate_limiter.py`)

To guarantee reliable execution on the Free Tier ($0) without ever crashing on an HTTP `429`:

```mermaid
flowchart TD
    REQ[Agent Call -> GeminiGateway] --> NORM["Normalize Model Config<br/>(Strip temperature/top_p for gemini-4-hydrogen)"]
    NORM --> CB{CircuitBreaker open<br/>for this model?}
    CB -- Yes --> SW[Select next model in chain]
    CB -- No --> SEM["Asyncio Semaphore (max_concurrent=2)<br/>+ SlidingWindowRateLimiter (RATE_LIMIT_RPM)"]
    SEM --> CALL["client.aio.models.generate_content(...)"]
    CALL -->|200 OK| OK[Return response + token metrics]
    CALL -->|429 / 503| CLASS{Daily RPD quota exhausted<br/>or attempts >= max_retries?}
    CLASS -- No --> BACKOFF["Exponential backoff + jitter<br/>(2s, 4s, 8s or Retry-After)"] --> SEM
    CLASS -- Yes --> OPEN["Open model CircuitBreaker (15 min cooldown)"]
    OPEN --> SW
    SW --> EMIT["Emit SSE model_switched<br/>(from_model, to_model, reason)"]
    EMIT --> NORM
```

### 7.2 Key Operational Rules
1. **Concurrency & Throughput (RPM):**
   - `asyncio.Semaphore(2)` to prevent concurrent bursts against the Free Tier.
   - `SlidingWindowRateLimiter(rpm=RATE_LIMIT_RPM)` (default `10` req/min) to smoothly pace requests before triggering a `429`.
2. **Classifying `429 RESOURCE_EXHAUSTED`:**
   - **Per-minute quota (transient RPM):** exponential backoff with jitter (`min(30, 2 * 2^attempt + uniform(0, 1))`, or honoring `Retry-After` when present), up to 3 attempts.
   - **Daily quota (RPD exhausted) detected in the error message** *(e.g., `PerDay`, `daily`, `limit: 0`)* **or failure after 3 retries:** immediately opens the `CircuitBreaker` on the failing model and switches without waiting.
3. **Deterministic fallback chain:**
   - For a *reasoning* task: `config.reasoning_model` (e.g., `gemini-4-hydrogen`) $\rightarrow$ `config.fallback_model` (e.g., `gemini-3.8-flash`) $\rightarrow$ `config.fast_model` (e.g., `gemini-3.5-flash-lite`).
   - For a *fast* task: `config.fast_model` $\rightarrow$ `config.fallback_model`.
   - Each switch emits an SSE `model_switched` event with `from_model`, `to_model`, and `reason`, and updates `state.active_reasoning_model`.
4. **Strict per-model parameter sanitization:**
   - If the model is `gemini-4-hydrogen` (or flagged `disallow_sampling_params=True`), `temperature` and `top_p` are **strictly excluded** from `GenerateContentConfig`.
   - `thinking_config=types.ThinkingConfig(thinking_level=...)` is injected only when supported by the active model; the requested level is clamped to the fallback model's maximum supported level if needed (e.g., `xhigh` on Hydrogen $\rightarrow$ `high` on `gemini-3.8-flash`).

---

## 8. GEOINT / Raven User Interface (`frontend/`)

### 8.1 Design System & UX
- **Tactical palette:** Carbon background `#09090b`, smoked-glass panels `#111114/90` + `backdrop-blur-md`, `1px solid rgba(255,255,255,0.08)` borders, **Cyan `#06b6d4`** accents (active analysis / target), **Amber `#f59e0b`** (hypotheses / fallback / warnings), **Emerald `#10b981`** (visual confirmations $\ge 80\%$).
- **Typography:** Geometric sans-serif (`Inter`) for UI + monospace (`JetBrains Mono`) for GPS coordinates, azimuths, Overpass QL queries, EXIF metadata, and SSE logs.
- **Fullscreen 3-column resizable layout:**
  - **Top bar (`TopBar`):** Tactical Open-Raven logo, **Quick Model Selector** (dropdown with `Free` / `Paid` badges), **AI Settings** button (full panel: `reasoning_model` + custom ID field, `fast_model`, `fallback_model`, `thinking_level` `low/medium/high/xhigh`, `max_cycles` `1..3`, `Search Grounding` toggle off by default, `localStorage` persistence), **Live Provider Status indicators**, **Export Report** button (`Markdown` / `JSON`).
  - **Left column (`DossierPanel`):** Drag-and-drop image upload zone, viewer with scroll-wheel zoom + pan + reset, **Bounding Boxes** toggle button (SVG overlay aligned to the rendered image dimensions with bidirectional highlight synced to feed clues), collapsible **EXIF/XMP/GPS** drawer.
  - **Center area (`TacticalGlobeMap`):** Full-bleed tactical map (see Section 8.2).
  - **Right column (`FeedAndComparePanel`):**
    - **Live Agent Feed**: real-time SSE feed with timestamps, active model badge, `model_switched` badges, collapsible accordions for DuckDuckGo & Overpass QL queries, cycle dividers.
    - **Visual Comparator**: dual **Side-by-side** and interactive **Before/After Slider** modes comparing the target image against the best Panoramax/Mapillary/Wikimedia photo (served via the backend proxy URL), `visual_match_score` gauge, match (emerald) / mismatch (amber) lists, or automatic fallback to an annotated **Esri Satellite** preview when no street-level coverage exists.

### 8.2 Raven / OceanIR / GeoAxis-Style 3D Globe Map & Camera Animation
- **Engine:** **MapLibre GL JS v5+** natively configured in **3D Globe** projection (`projection: { type: 'globe' }`).
- **Deep-black OSINT intelligence aesthetic:**
  - Obsidian-black space backdrop (`#050508`) with subtle cyan/midnight-blue atmospheric halo (`sky` + zoom-interpolated `atmosphere-blend` + subtle orbital vignette/glow).
  - Default basemap: **Carto Dark Matter** (no API key) enhanced with a subtle geodesic graticule and high-legibility vector/GeoJSON layers (search zone polygons, cyan/amber radar rings, numbered `#1..#5` markers).
  - Instant switch to **Esri World Imagery** (high-resolution satellite view, no API key) while retaining the 3D Globe projection, plus a **3D Globe / 2D Tactical** toggle button.
- **Cinematic camera dynamics (Raven Signature):**
  1. **Idle (`idle`):** 3D Globe centered in space view (`zoom: 1.6`, `pitch: 15`) with a very slow, smooth orbital drift (stopped on any mouse interaction).
  2. **Real-time contraction (`map_zone_updated`):** Smooth transitions (`easeTo` / `flyTo`, `duration: 1800ms`) tracking the Macro $\rightarrow$ Micro funnel with animated uncertainty circle contraction.
  3. **Final target lock (`final_report`):** **Slow, majestic, clean `flyTo` animation** inspired by Raven:
     - `duration: 4600` ms, `curve: 1.55`, smooth quintic easing (`easeInOutQuint`), progressive zoom from globe down to street level (`zoom: 17.5` or scaled to `estimated_error_m`), cinematic `pitch: 58°`, `bearing` oriented along the estimated camera heading.
     - Upon arrival: deploys the animated **Target Lock** reticle (double concentric ring + tactical crosshair + monospace coordinate tag) and one-click access to external links (Google Street View with exact heading, Google Maps, OSM, Panoramax, Mapillary).

---

## 9. Phased Execution Plan (Post-Approval)

| Phase | Scope & Deliverables | Acceptance Criteria |
| :--- | :--- | :--- |
| **Phase 0** *(current)* | `IMPLEMENTATION_PLAN.md` only | Explicit user approval |
| **Phase 1** | Project skeleton (`.env.example`, `Makefile`, `dev.sh`), FastAPI backend, Pydantic v2 schemas, `model_registry.py`, `GeminiGateway` (rate-limit/backoff/fallback), `geoint_playbook.md`, 4 agents + `OrchestratorAgent` + SSE, `backend/cli_test.py <image_path>` | `GET /api/models` works + `cli_test.py` executes the real pipeline on a test image in the terminal |
| **Phase 2** | Complete real providers: `ddgs`, Wikipedia/Wikidata, Overpass QL (with mirrors), Nominatim/Photon, Panoramax STAC, Mapillary v4, Wikimedia Commons, 50m -> 150m aggregator, 360° cropping & full multimodal visual comparison loop | Real visual verification on test coordinates + working evidence links + clean satellite fallback |
| **Phase 3** | React 19 + Vite + TS + Tailwind + MapLibre GL v5 Raven-style 3D Globe frontend, TopBar & dynamic model selector (`localStorage`), zoom/pan viewer + interactive BBoxes, Live SSE Feed, side-by-side / slider comparator, Markdown/JSON export | Clean strict TypeScript build (`tsc --noEmit` + `vite build`) + full E2E workflow in browser |
| **Phase 4** | Integration & edge-case `pytest` suite: image without EXIF, missing Panoramax/Mapillary coverage (satellite fallback), controlled HTTP `429` simulation verifying backoff + automatic failover to `fallback_model` + SSE `model_switched` event | All tests green + complete manual verification |

---

### Confirmation Points Before Starting Phase 1
The entire plan is ready and strictly aligned with the specification. Please confirm:
1. Whether the architecture, Pydantic schemas, REST/SSE contract (`POST /api/investigate` upload + `GET /api/investigations/{id}/stream` with replay buffer and local image proxy), and Raven-style MapLibre v5 3D Globe strategy meet your expectations.
2. Whether you would like any adjustments before kicking off **Phase 1** implementation.
