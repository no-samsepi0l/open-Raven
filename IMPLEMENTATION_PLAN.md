# IMPLEMENTATION PLAN — Open-Raven (Outil OSINT / GEOINT Multi-Agents)

> **Statut :** Phase 0 validée (ajustements intégrés) — Passage en Phase 1  
> **Objectif :** Application locale full-stack de géolocalisation d'images par IA inspirée de **GeoSpy (Raven)**, propulsée par un pipeline multi-agents **Gemini** à **0 € par défaut**, vérifiant visuellement ses hypothèses sur des photos de rue réelles (**Panoramax**, **Mapillary**, **Wikimedia Commons**) et prête pour un futur empaquetage Desktop (**Tauri / Electron + sidecar Python**).

---

## 1. Architecture Globale & Principes d'Ingénierie

### 1.1 Vue d'ensemble découplée (Desktop-Ready)

```mermaid
flowchart LR
    subgraph UI["Frontend SPA (React 19 + Vite + TS + MapLibre GL v5 Globe 3D)"]
        A[Visionneuse & BBoxes]
        B[Globe 3D Tactique Raven]
        C[Live SSE Feed & Comparateur]
        D[Sélecteur Modèles & Export]
    end

    subgraph API["Backend Sidecar (FastAPI + Python 3.11+ Async)"]
        E["REST API + SSE Stream<br/>/api/models, /api/investigate, /stream"]
        F["GeminiGateway<br/>Semaphore + RPM Limiter + Backoff + Fallback"]
        G["OrchestratorAgent<br/>Machine à états + Boucle Critique"]
        H1[ForensicExtractorAgent]
        H2[GeoHypothesizerAgent]
        H3[StreetImageryVerifierAgent]
    end

    subgraph EXT["Sources Réelles 100 % Gratuites (Zéro Mock)"]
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

### 1.2 Principes directeurs
- **Zéro simulation / zéro mock silencieux :** Chaque provider externe exécute de vrais appels HTTP asynchrones (`httpx.AsyncClient`). Si une clé optionnelle est absente (ex. `MAPILLARY_ACCESS_TOKEN`), le provider est explicitement déclaré `disabled` et ignoré sans faux résultats.
- **0 € par défaut (Free Tier Gemini) :**
  - `GEMINI_REASONING_MODEL=gemini-4-hydrogen` (`thinking_level="medium"` par défaut, `"high"` pour hypothèses et arbitrage, **jamais** de `temperature` ni `top_p`).
  - `GEMINI_FAST_MODEL=gemini-3.5-flash-lite` (triage, extraction structurée légère, formatage).
  - `GEMINI_FALLBACK_MODEL=gemini-3.8-flash` (bascule automatique si quota/rate-limit `429` épuisé sur Hydrogen).
  - Recherche Web assurée par `ddgs` + Wikipedia/Wikidata (Google Search Grounding désactivé par défaut via `enable_search_grounding=false`).
- **Normalisation d'image & alignement strict des bounding boxes :**
  - Les métadonnées EXIF/XMP/GPS sont toujours extraites sur l'**image brute** avant toute transformation.
  - `PIL.ImageOps.exif_transpose()` est ensuite appliqué systématiquement afin de normaliser l'orientation pixel aussi bien pour l'image envoyée à Gemini que pour l'image servie à l'UI (élimine tout décalage rotationnel des bounding boxes).
  - La copie transmise à Gemini est redimensionnée à **2048 px maximum sur le grand côté** (préservation du quota/latence), tandis que l'originale transposée pleine résolution est conservée pour le zoom tactique dans l'UI.
  - Les coordonnées de bounding boxes suivent explicitement l'échelle normalisée Gemini **`[0, 1000]`** (`ymin, xmin, ymax, xmax`) validée par Pydantic v2.
- **Sécurité & Hygiène réseau :**
  - Proxy d'images street-level strictement par identifiant interne (`/api/investigations/{id}/photos/{photo_id}`), sans jamais accepter d'URL arbitraire en paramètre `?url=` (prévention SSRF), accompagné d'un nettoyage automatique par TTL des fichiers temporaires et sessions expirées.
  - Validation Python obligatoire de toute requête Overpass QL générée avant exécution (`bbox` ou filtre `around:` borné obligatoire, `[timeout:15]`, limite `out center 25;`).
  - Annulation immédiate via `POST /api/investigations/{id}/cancel` interrompant la tâche `asyncio` afin de préserver le quota Gemini.
- **Préparation Desktop :**
  - URL du backend strictement centralisée dans `frontend/src/config.ts` (`VITE_API_BASE_URL`, défaut `http://127.0.0.1:8000`).
  - CORS configuré pour `localhost`, `127.0.0.1`, `tauri://localhost` et `app://-`.
  - Backend entièrement sans base de données externe (état en mémoire par session + cache temporaire d'images d'enquête avec nettoyage TTL automatique), compatible compilation sidecar (`PyInstaller` / `Nuitka`).
  - Lancement unifié local via `dev.sh` et `Makefile`.

---

## 2. Arborescence Complète du Projet

```text
open-Raven/
├── IMPLEMENTATION_PLAN.md                 # Ce document d'architecture (Phase 0)
├── .env.example                           # Variables d'environnement documentées
├── .gitignore
├── Makefile                               # Commandes dev, install, test, lint
├── dev.sh                                 # Lance backend (uvicorn) + frontend (vite) en 1 commande
│
├── backend/
│   ├── pyproject.toml                     # Dépendances Python (FastAPI, google-genai, httpx, ddgs, ...)
│   ├── requirements.txt                   # Export pip direct pour installation rapide
│   ├── cli_test.py                        # Script CLI de test GEOINT terminal (<image_path>)
│   ├── main.py                            # Point d'entrée FastAPI, lifespan, CORS, montage routes
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py                      # Settings Pydantic (.env), constantes providers
│   │   ├── model_registry.py              # Registre modèles (Gratuit/Payant, capabilities, règles Hydrogen)
│   │   ├── gemini_client.py               # GeminiGateway : sémaphore, RPM, backoff 429, fallback auto
│   │   ├── rate_limiter.py                # Sliding-window RPM limiter + CircuitBreaker par modèle
│   │   ├── sse.py                         # EventBus par investigation_id (asyncio.Queue + replay buffer)
│   │   └── session_store.py               # Store en mémoire des enquêtes + proxy cache d'images TTL
│   │
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── models.py                      # ModelInfo, ModelConfigOverride, ProviderStatus
│   │   ├── investigation.py               # InvestigationState, Clues, BBox, Candidates, Verdict
│   │   └── events.py                      # SSEEventType + payloads typés de tous les événements SSE
│   │
│   ├── prompts/
│   │   ├── geoint_playbook.md             # Playbook OSINT/GEOINT détaillé (plaques, bollards, poteaux, ...)
│   │   ├── forensic_prompt.py             # Instructions ForensicExtractorAgent (avec BBoxes [ymin,xmin,ymax,xmax])
│   │   ├── hypothesizer_prompt.py         # Instructions GeoHypothesizerAgent (Macro->Micro + Overpass QL)
│   │   ├── verifier_prompt.py             # Instructions StreetImageryVerifierAgent (comparaison géométrique)
│   │   └── orchestrator_prompt.py         # Instructions synthèse finale & critique de raffinement
│   │
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── exif_extractor.py              # Extraction EXIF/XMP/GPS (Pillow + ExifRead) + ratios/dimensions
│   │   ├── image_utils.py                 # Normalisation orientation EXIF, redimensionnement, crop 360° -> perspective
│   │   ├── web_search.py                  # Recherche Web gratuite via ddgs + Wikipedia/Wikidata API
│   │   ├── osm_geospatial.py              # Overpass QL (avec fallback miroirs) + Nominatim / Photon
│   │   └── external_links.py              # Générateur de liens (Google Maps/SV, OSM, Panoramax, Mapillary)
│   │
│   ├── providers/
│   │   ├── __init__.py
│   │   ├── base.py                        # Interface abstraite StreetImageryProvider + scoring azimutal
│   │   ├── panoramax.py                   # Panoramax STAC API (api.panoramax.xyz, 0 clé)
│   │   ├── mapillary.py                   # Mapillary Graph API v4 (bbox < 0.01°, token optionnel)
│   │   ├── wikimedia.py                   # Wikimedia Commons Geosearch API (namespace 6, 0 clé)
│   │   ├── google_street_view.py          # Squelette propre prêt pour extension future (non activé par défaut)
│   │   └── aggregator.py                  # Exécution parallèle 50m -> fallback 150m + déduplication/tri azimut
│   │
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base.py                        # Classe de base BaseAgent (accès gateway, SSE emitter)
│   │   ├── forensic_extractor.py          # Agent 1 : EXIF + vision forensique + bounding boxes
│   │   ├── geo_hypothesizer.py            # Agent 2 : Entonnoir Macro->Micro + boucle Tool Calling + Overpass
│   │   ├── street_verifier.py             # Agent 3 : StreetImageryAggregator + comparaison multimodale stricte
│   │   └── orchestrator.py                # Agent 4 : Machine à états, boucle critique (<80%), verdict final
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py                      # /api/health, /api/models, /api/providers/status, /api/investigate, SSE, export, proxy
│   │
│   └── tests/
│       ├── conftest.py
│       ├── test_exif_no_metadata.py       # Cas limite : image sans EXIF
│       ├── test_rate_limit_fallback.py    # Cas limite : HTTP 429 -> backoff -> fallback_model + SSE model_switched
│       ├── test_no_street_coverage.py     # Cas limite : zone sans Panoramax/Mapillary -> fallback satellite
│       ├── test_providers_integration.py  # Tests réels Panoramax, Wikimedia, Overpass, Nominatim, ddgs
│       └── test_pipeline_e2e.py           # Test complet du cycle Orchestrator + SSE
│
└── frontend/
    ├── package.json                       # React 19, Vite, TS, Tailwind CSS v4, maplibre-gl v5, lucide-react
    ├── tsconfig.json
    ├── vite.config.ts
    ├── index.html
    └── src/
        ├── main.tsx
        ├── App.tsx                        # Shell plein écran 3 colonnes redimensionnables + TopBar
        ├── config.ts                      # Configuration centralisée (VITE_API_BASE_URL, tuiles carte)
        ├── styles/
        │   └── globals.css                # Design system GEOINT (#09090b, glassmorphism, animations radar/cible)
        ├── types/
        │   └── geoint.ts                  # Miroir TypeScript strict des schémas Pydantic & événements SSE
        ├── hooks/
        │   ├── useModelSettings.ts        # Chargement /api/models + persistance localStorage
        │   ├── useInvestigation.ts        # Upload POST /api/investigate + abonnement EventSource SSE + state
        │   └── useResizablePanels.ts      # Redimensionnement fluide des 3 colonnes
        ├── services/
        │   └── api.ts                     # Client HTTP typé (models, providers, investigate, cancel, export)
        └── components/
            ├── topbar/
            │   ├── TopBar.tsx             # Barre supérieure tactique
            │   ├── ModelQuickSelector.tsx # Menu déroulant rapide avec pastilles Gratuit / Payant
            │   ├── AiSettingsPanel.tsx    # Panneau Paramètres IA (custom ID, thinking_level, cycles, grounding)
            │   ├── ProviderStatusBar.tsx  # Voyants live Gemini, DDG, OSM, Panoramax, Mapillary, Wikimedia
            │   └── ExportMenu.tsx         # Export rapport Markdown / JSON
            ├── left-panel/
            │   ├── DossierPanel.tsx       # Colonne gauche : upload drag & drop + visionneuse + EXIF
            │   ├── ImageViewer.tsx        # Zoom/pan fluide + couche SVG Bounding Boxes interactives
            │   └── ExifDrawer.tsx         # Tiroir métadonnées EXIF/XMP/GPS dépliable
            ├── map/
            │   ├── TacticalGlobeMap.tsx   # Globe 3D MapLibre v5 style Raven/OceanIR/GeoAxis + flyTo cinématique
            │   ├── mapStyles.ts           # Styles Dark Matter OSINT noir carbone + Esri Satellite + sky/atmosphere
            │   ├── MapHudOverlay.tsx      # HUD tactique (LAT/LNG/AZIMUTH, switch Dark/Satellite/2D-3D, liens SV/OSM)
            │   └── TargetLockMarker.tsx   # Réticule verrouillé animé + marqueurs candidats numérotés avec tooltips
            └── right-panel/
                ├── FeedAndComparePanel.tsx # Colonne droite : onglets / split Live Feed + Comparateur
                ├── LiveAgentFeed.tsx      # Flux SSE temps réel (agents, switches modèle, requêtes DDG/Overpass)
                ├── QueryAccordion.tsx     # Bloc repliable monospace pour Overpass QL & résultats DuckDuckGo
                ├── VisualComparator.tsx   # Comparateur Côte à côte + Slider avant-après + score + concordances
                └── VerdictSummaryCard.tsx # Carte verdict final (coordonnées, marge d'erreur, confiance, liens)
```

---

## 3. Configuration `.env.example` & Registre des Modèles

### 3.1 Fichier `.env.example`
```env
# === API Gemini (Obligatoire - Free Tier 0 € supporté) ===
GEMINI_API_KEY=your_gemini_api_key_here

# Modèles par défaut (0 € sur Free Tier)
GEMINI_REASONING_MODEL=gemini-4-hydrogen
GEMINI_FAST_MODEL=gemini-3.5-flash-lite
GEMINI_FALLBACK_MODEL=gemini-3.8-flash

# === Paramètres du pipeline ===
MAX_CYCLES=2
MAX_CANDIDATES=3
RATE_LIMIT_RPM=10
DEFAULT_THINKING_LEVEL=medium
ENABLE_SEARCH_GROUNDING=false

# === Providers géospatiaux optionnels (Gratuits) ===
# Optionnel : gratuit via https://www.mapillary.com/dashboard/developers
MAPILLARY_ACCESS_TOKEN=

# === Serveur local (Desktop-ready) ===
BACKEND_HOST=127.0.0.1
BACKEND_PORT=8000
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173,tauri://localhost
HTTP_USER_AGENT=OpenRaven-GEOINT/1.0 (local OSINT tool; contact: local)
```

### 3.2 Registre des Modèles (`backend/core/model_registry.py`)

Chaque modèle prédéfini est décrit avec ses contraintes API exactes afin d'éviter toute erreur SDK :

| Model ID | Libellé UI | Badge | `supports_thinking_level` | Niveaux autorisés | Contraintes API strictes |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `gemini-4-hydrogen` | Gemini 4 Hydrogen | `Gratuit` | `true` | `low`, `medium`, `high`, `xhigh` | **Interdiction absolue** de passer `temperature` ou `top_p`. Défaut `medium`, `high` pour hypothèses/arbitrages. |
| `gemini-3.8-flash` | Gemini 3.8 Flash | `Gratuit` | `true` | `low`, `medium`, `high` | Fallback privilégié sur `429` Hydrogen. |
| `gemini-3.5-flash-lite` | Gemini 3.5 Flash-Lite | `Gratuit` | `false` | `[]` | Modèle rapide par défaut (triage, formatage, extraction légère). |
| `gemini-4-neon` | Gemini 4 Neon | `Payant` | `true` | `low`, `medium`, `high`, `xhigh` | Optionnel (tier payant). |
| `gemini-4-carbon` | Gemini 4 Carbon | `Payant` | `true` | `low`, `medium`, `high`, `xhigh` | Optionnel (tier payant). |
| `gemini-4-argon` | Gemini 4 Argon | `Payant` | `true` | `low`, `medium`, `high`, `xhigh` | Optionnel (tier payant). |
| *Custom ID* | Modèle personnalisé | `Personnalisé` | `auto` | `low`, `medium`, `high`, `xhigh` | Accepté dynamiquement sans redémarrer ; n'envoie `thinking_level` que s'il est supporté (avec fallback propre sans `thinking_config` en cas d'erreur `400` SDK). |

---

## 4. Schémas Pydantic v2 (`backend/schemas/`)

### 4.1 Modèles de Configuration & Providers (`backend/schemas/models.py`)

```python
from typing import Literal
from pydantic import BaseModel, Field

ThinkingLevel = Literal["low", "medium", "high", "xhigh"]
ModelTier = Literal["free", "paid", "custom"]

class ModelInfo(BaseModel):
    id: str
    display_name: str
    tier: ModelTier
    badge_label: Literal["Gratuit", "Payant", "Personnalisé"]
    supports_thinking_level: bool
    allowed_thinking_levels: list[ThinkingLevel] = Field(default_factory=list)
    disallow_sampling_params: bool = False  # True pour gemini-4-hydrogen
    recommended_roles: list[Literal["reasoning", "fast", "fallback"]] = Field(default_factory=list)
    is_active_reasoning: bool = False
    is_active_fast: bool = False
    is_active_fallback: bool = False
    description: str = ""

class ModelsResponse(BaseModel):
    models: list[ModelInfo]
    defaults: "ModelConfigOverride"

class ModelConfigOverride(BaseModel):
    reasoning_model: str | None = Field(default=None, description="Surcharge GEMINI_REASONING_MODEL")
    fast_model: str | None = Field(default=None, description="Surcharge GEMINI_FAST_MODEL")
    fallback_model: str | None = Field(default=None, description="Surcharge GEMINI_FALLBACK_MODEL")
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

### 4.2 État Partagé de l'Enquête (`backend/schemas/investigation.py`)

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
    """Coordonnées normalisées Gemini [ymin, xmin, ymax, xmax] strictement sur l'échelle [0, 1000]."""
    scale: Literal[1000] = Field(default=1000, description="Échelle normalisée explicite Gemini [0, 1000]")
    ymin: int = Field(ge=0, le=1000)
    xmin: int = Field(ge=0, le=1000)
    ymax: int = Field(ge=0, le=1000)
    xmax: int = Field(ge=0, le=1000)

    @model_validator(mode="after")
    def check_ordering(self) -> "BoundingBox":
        if self.ymax <= self.ymin or self.xmax <= self.xmin:
            raise ValueError("BoundingBox invalide : ymax > ymin et xmax > xmin requis sur [0, 1000]")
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
    """Zone de recherche qui se contracte de Macro -> Micro sur le globe."""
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
    proxy_url: str | None = None          # /api/investigations/{id}/photos/{photo_id} (ID interne uniquement, jamais ?url=)
    viewer_url: str | None = None         # Lien interactif externe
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
    search_radius_used_m: int              # 50 ou 150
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

### 4.3 Contrat des Événements SSE (`backend/schemas/events.py`)

Tous les événements émis sur le flux SSE suivent une enveloppe uniforme :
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

| Événement SSE (`event:`) | Agent émetteur | Payload clé | Réaction UI |
| :--- | :--- | :--- | :--- |
| `agent_started` | Tous | `{ agent, step, model, thinking_level, message }` | Badge actif cyan + entrée Live Feed |
| `model_switched` | `GeminiGateway` | `{ from_model, to_model, reason, http_status, retry_after_s }` | Alerte ambre dans le feed + mise à jour pastille modèle actif |
| `exif_extracted` | `ForensicExtractorAgent` | `ExifMetadata` | Alimente le tiroir EXIF (et centre la carte si GPS présent) |
| `clue_detected` | `ForensicExtractorAgent` | `VisualClue` | Ajoute l'indice cliquable dans le feed |
| `bbox_ready` | `ForensicExtractorAgent` | `{ clues: list[VisualClue] }` | Active la couche SVG des bounding boxes sur la visionneuse |
| `web_search` | `GeoHypothesizerAgent` | `WebSearchRecord` | Accordéon repliable DDG/Wikipedia dans le feed |
| `overpass_query` | `GeoHypothesizerAgent` | `OverpassQueryRecord` | Accordéon monospace Overpass QL + points OSM extraits |
| `map_zone_updated` | `GeoHypothesizerAgent` / `OrchestratorAgent` | `{ zone: GeoZone, candidates?: list[GeoCandidate] }` | Contraction animée du cercle de recherche sur le Globe 3D + marqueurs candidats |
| `candidate_verified` | `StreetImageryVerifierAgent` | `VisualVerificationResult` | Met à jour le score du candidat, le badge couleur et le Comparateur Visuel |
| `cycle_refined` | `OrchestratorAgent` | `CycleCritique` | Séparateur de cycle + raisons d'échec et nouvelles directives |
| `final_report` | `OrchestratorAgent` | `{ verdict: FinalVerdict, state_summary }` | Déclenche le **`flyTo` cinématique lent style Raven**, verrouille la cible, ouvre le verdict final |
| `error` | `OrchestratorAgent` | `{ code, message, recoverable }` | Notification d'erreur claire (sans plantage silencieux) |
| `heartbeat` | `SSE Manager` | `{ ts }` | Maintien de connexion toutes les 15 s |

---

## 5. Endpoints REST & Flux SSE (`backend/api/routes.py`)

| Méthode | Route | Entrée | Sortie | Rôle |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | — | `{ status, version, uptime_s }` | Healthcheck (utilisé par `dev.sh` et futur sidecar Desktop) |
| `GET` | `/api/models` | — | `ModelsResponse` | Catalogue modèles (`Gratuit`/`Payant`), support `thinking_level`, modèles actifs `.env` |
| `GET` | `/api/providers/status` | — | `ProvidersStatusResponse` | Statut réel Gemini, DuckDuckGo, OSM/Overpass, Panoramax, Mapillary, Wikimedia |
| `POST` | `/api/investigate` | `multipart/form-data`: `image` (JPEG/PNG/WEBP/HEIC max 20 Mo) + `model_config` (JSON string optionnel de `ModelConfigOverride`) | `202 Accepted` : `{ investigation_id, status, stream_url, image_url, resolved_config }` | Crée l'enquête, surcharge dynamiquement la config sans redémarrer, lance le pipeline asynchrone |
| `GET` | `/api/investigations/{id}/stream` | Query optionnelle `last_event_id` | `text/event-stream` (SSE) | Flux temps réel avec **replay buffer** des événements déjà émis (zéro race condition entre `POST` et `EventSource`) |
| `GET` | `/api/investigations/{id}` | — | `InvestigationState` | Snapshot JSON complet de l'enquête |
| `POST` | `/api/investigations/{id}/cancel` | — | `{ investigation_id, status: "cancelled" }` | Interrompt immédiatement la tâche `asyncio` en cours (`task.cancel()`) pour préserver le quota Gemini |
| `GET` | `/api/investigations/{id}/image` | — | `image/*` | Sert l'image cible transposée EXIF (`exif_transpose`) pleine résolution pour le zoom UI |
| `GET` | `/api/investigations/{id}/photos/{photo_id}` | — | `image/jpeg` | Proxy sécurisé par ID interne des photos Street-Level (jamais de `?url=` arbitraire, anti-SSRF/CORS/TTL, fichiers temporaires purgés par TTL) |
| `GET` | `/api/investigations/{id}/export` | `?format=markdown\|json` | `text/markdown` ou `application/json` (`Content-Disposition: attachment`) | Export complet du dossier GEOINT |

---

## 6. Architecture Multi-Agents (Machine à États Python Pur)

### 6.1 Diagramme de la Machine à États (`OrchestratorAgent`)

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

### 6.2 Détail des 4 Agents (`backend/agents/`)

1. **`ForensicExtractorAgent` (`forensic_extractor.py`)**
   - **Étape déterministe (Python pur) :** `exif_extractor.py` extrait EXIF/XMP/GPS (Pillow + ExifRead), résolution, ratio, orientation, focale et direction boussole (`GPSImgDirection`). Si des coordonnées GPS EXIF existent, elles sont signalées comme **hypothèse prioritaire à vérifier visuellement** (un EXIF pouvant être absent ou falsifié).
   - **Étape Vision Multimodale (`reasoning_model`, `thinking_level=config.thinking_level`, défaut `medium`) :**
     - Injecte intégralement `backend/prompts/geoint_playbook.md` couvrant : formats/couleurs de plaques d'immatriculation, signalisation routière & typographie, bollards & réflecteurs, poteaux électriques/isolateurs, marquages au sol, architecture & toitures, végétation/biomes, analyse d'ombres & azimut solaire, langues/scripts/enseignes.
     - Extrait des `VisualClue` structurés avec score de certitude et **bounding boxes normalisées `[ymin, xmin, ymax, xmax]`** (0..1000) pour chaque indice localisable sur l'image.
   - **Événements émis :** `agent_started`, `exif_extracted`, `clue_detected` (par indice), `bbox_ready`.

2. **`GeoHypothesizerAgent` (`geo_hypothesizer.py`)**
   - **Entonnoir Macro -> Micro :** Raffine explicitement `Continent/Pays` -> `Région/Ville` -> `Quartier` -> `Rues/Carrefours` en émettant `map_zone_updated` à chaque resserrement significatif.
   - **Boucle de Tool Calling native (`google-genai`, `reasoning_model`, `thinking_level="high"` ou supérieur si configuré par l'utilisateur) :**
     - Outil `web_search(query, region)` : interroge `ddgs` (DuckDuckGo Search) de manière asynchrone (`asyncio.to_thread` + timeout).
     - Outil `wiki_lookup(query, lang)` : interroge les API gratuites Wikipedia / Wikidata pour monuments, places, réseaux de transport, noms d'entreprises locales.
     - Outil `geocode_place(query, country_code)` : interroge Nominatim (respect 1 req/s + User-Agent) avec fallback **Photon** (`photon.komoot.io`).
     - Outil `run_overpass_ql(query_ql, purpose)` : exécute une requête **Overpass QL** générée dynamiquement lorsque plusieurs contraintes spatiales coexistent (ex. `amenity=pharmacy` à moins de 100 m d'un `railway=tram_stop` et d'un carrefour spécifique) ; **validation Python stricte obligatoire avant exécution** imposant la présence d'une `bbox` ou d'un filtre `around:` borné, `[timeout:15]`, et une limite explicite `out center 25;`, avec bascule automatique vers miroirs Overpass en cas de HTTP `429`/`504`.
     - Si `enable_search_grounding=true`, active en complément `types.Tool(google_search=types.GoogleSearch())`.
   - **Sortie structurée (2e passe rapide ou outil de clôture) :** Produit un top 3 à 5 (`MAX_CANDIDATES`, défaut 3 pour la vérification) de `GeoCandidate` classés avec `(lat, lng)` et `uncertainty_radius_m`.
   - **Cycle de raffinement (`cycle >= 2`) :** Reçoit la `CycleCritique` complète (candidats rejetés, discordances visuelles constatées, nouvelles pistes) afin d'éviter toute répétition des zones invalidées.

3. **`StreetImageryVerifierAgent` (`street_verifier.py`)**
   - **Interface abstraite `StreetImageryProvider` (`backend/providers/base.py`) :**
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
   - **Implémentations parallèles réelles (`StreetImageryAggregator`) :**
     1. **`PanoramaxProvider`** : `GET https://api.panoramax.xyz/api/search?bbox=...&limit=12`, lit `properties["view:azimuth"]`, `pers:interior_orientation.field_of_view` (détection 360°) et `assets.sd.href` / `assets.hd.href`.
     2. **`MapillaryProvider`** : `GET https://graph.mapillary.com/images?bbox=...&fields=id,geometry,compass_angle,is_pano,thumb_1024_url,captured_at` (bbox strictement `< 0.01°`, activé uniquement si `MAPILLARY_ACCESS_TOKEN` est configuré).
     3. **`WikimediaCommonsProvider`** : `GET https://commons.wikimedia.org/w/api.php?action=query&generator=geosearch&ggsnamespace=6&ggscoord=lat|lng&ggsradius=...&prop=imageinfo|coordinates&iiprop=url|mime|extmetadata&iiurlwidth=1024&format=json`, filtre strict sur `image/jpeg|png|webp`.
     4. **`GoogleStreetViewProvider`** : classe abstraite/squelette documenté (`is_available() -> False`) prête pour ajout futur sans refactoriser l'agrégateur.
   - **Stratégie de rayon & tri azimutal :**
     - Requête parallèle dans un rayon de **50 m**. Si aucune photo exploitable n'est trouvée, élargissement automatique à **150 m**.
     - Classement des clichés par combinaison de distance au point candidat et cohérence angulaire (`compass_angle` / `view:azimuth` vs direction caméra estimée ou orientation vers le point cible).
     - Pour les panoramas équirectangulaires 360° (Panoramax/Mapillary), téléchargement + découpage ciblé (ou 2 vues directionnelles si azimut incertain) afin de présenter à Gemini des perspectives comparables sans distorsion extrême.
   - **Comparaison multimodale stricte (`reasoning_model`) :**
     - Soumet simultanément l'image cible + jusqu'à 3 meilleures photos de rue candidates (octets JPEG mis en cache proxy local pour affichage UI garanti).
     - Grille d'évaluation géométrique stricte : alignement/nombre d'étages et fenêtres, matériaux de façade, mobilier urbain (lampadaires, bollards, panneaux), largeur et courbure de chaussée, ligne d'horizon/relief.
     - Retourne `visual_match_score` (0–100), listes explicites `matches` / `mismatches` et identifiant de la meilleure preuve.
     - **Absence de couverture street-level :** si aucun des 3 providers ne retourne d'image dans les 150 m, `street_coverage_found=False`, `satellite_fallback_note` explique clairement l'absence de couverture et l'UI bascule automatiquement le panneau comparateur sur la **vue satellite Esri** centrée sur le candidat.

4. **`OrchestratorAgent` (`orchestrator.py`)**
   - Pilote les transitions d'état et respecte `cancel_event` entre chaque étape.
   - **Boucle critique :**
     - Si `max(visual_match_score) < 80` et `cycle < config.max_cycles`, utilise `reasoning_model` (`thinking_level="high"`) pour synthétiser une `CycleCritique` (causes précises d'échec, indices sous-exploités, nouvelles requêtes à tenter), émet `cycle_refined` et relance `GeoHypothesizerAgent` -> `StreetImageryVerifierAgent`.
   - **Arbitrage final :**
     - Compile `FinalVerdict` avec coordonnées `(lat, lng)`, `estimated_error_m`, `confidence_score`, meilleure preuve visuelle, et les 5 liens directs de vérification manuelle (`Google Maps`, `Google Street View` avec `heading`, `OpenStreetMap`, `Panoramax`, `Mapillary`).
     - Émet `final_report`.

---

## 7. Gestion du Rate-Limiting, Backoff & Fallback Automatique

### 7.1 Architecture de `GeminiGateway` (`backend/core/gemini_client.py` + `rate_limiter.py`)

Pour garantir une exécution fiable sur le Free Tier (0 €) sans jamais crasher sur un HTTP `429` :

```mermaid
flowchart TD
    REQ[Appel Agent -> GeminiGateway] --> NORM["Normalisation Config Modèle<br/>(Retire temperature/top_p si gemini-4-hydrogen)"]
    NORM --> CB{CircuitBreaker ouvert<br/>pour ce modèle ?}
    CB -- Oui --> SW[Sélection modèle suivant dans la chaîne]
    CB -- Non --> SEM["Asyncio Semaphore (max_concurrent=2)<br/>+ SlidingWindowRateLimiter (RATE_LIMIT_RPM)"]
    SEM --> CALL["client.aio.models.generate_content(...)"]
    CALL -->|200 OK| OK[Retour réponse + métriques tokens]
    CALL -->|429 / 503| CLASS{Quota journalier RPD épuisé<br/>ou tentatives >= max_retries ?}
    CLASS -- Non --> BACKOFF["Backoff exponentiel + jitter<br/>(2s, 4s, 8s ou Retry-After)"] --> SEM
    CLASS -- Oui --> OPEN["Ouvre CircuitBreaker modèle (cooldown 15 min)"]
    OPEN --> SW
    SW --> EMIT["Émet SSE model_switched<br/>(from_model, to_model, reason)"]
    EMIT --> NORM
```

### 7.2 Règles opérationnelles clés
1. **Concurrence & Débit (RPM) :**
   - `asyncio.Semaphore(2)` pour éviter les rafales concurrentes vers le Free Tier.
   - `SlidingWindowRateLimiter(rpm=RATE_LIMIT_RPM)` (défaut `10` req/min) qui espace proprement les requêtes avant même de provoquer un `429`.
2. **Classification des `429 RESOURCE_EXHAUSTED` :**
   - **Quota par minute (RPM transitoire) :** backoff exponentiel avec jitter (`min(30, 2 * 2^attempt + uniform(0, 1))`, ou respect du header `Retry-After` s'il est fourni), jusqu'à 3 tentatives.
   - **Quota journalier (RPD épuisé) détecté dans le message d'erreur** *(ex. `PerDay`, `daily`, `limit: 0`)* **ou échec après 3 retries :** ouverture immédiate du `CircuitBreaker` sur le modèle fautif et bascule immédiate sans attendre.
3. **Chaîne de fallback déterministe :**
   - Pour une tâche *reasoning* : `config.reasoning_model` (ex. `gemini-4-hydrogen`) $\rightarrow$ `config.fallback_model` (ex. `gemini-3.8-flash`) $\rightarrow$ `config.fast_model` (ex. `gemini-3.5-flash-lite`).
   - Pour une tâche *fast* : `config.fast_model` $\rightarrow$ `config.fallback_model`.
   - Chaque bascule émet un événement SSE `model_switched` avec `from_model`, `to_model`, `reason` et met à jour `state.active_reasoning_model`.
4. **Sanitisation stricte des paramètres par modèle :**
   - Si le modèle est `gemini-4-hydrogen` (ou marqué `disallow_sampling_params=True`), `temperature` et `top_p` sont **strictement exclus** de `GenerateContentConfig`.
   - `thinking_config=types.ThinkingConfig(thinking_level=...)` n'est injecté que si le modèle actif le supporte ; le niveau demandé est ramené au niveau maximal accepté par le modèle de fallback si besoin (ex. `xhigh` sur Hydrogen $\rightarrow$ `high` sur `gemini-3.8-flash`).

---

## 8. Interface Graphique GEOINT / Raven (`frontend/`)

### 8.1 Design System & Ergonomie
- **Palette tactique :** Fond carbone `#09090b`, panneaux verre fumé `#111114/90` + `backdrop-blur-md`, bordures `1px solid rgba(255,255,255,0.08)`, accents **Cyan `#06b6d4`** (analyse active / cible), **Ambre `#f59e0b`** (hypothèses / fallback / avertissements), **Émeraude `#10b981`** (confirmations visuelles $\ge 80\%$).
- **Typographie :** Sans-serif géométrique (`Inter`) pour l'interface + monospace (`JetBrains Mono`) pour coordonnées GPS, azimuts, requêtes Overpass QL, métadonnées EXIF et logs SSE.
- **Layout plein écran en 3 colonnes redimensionnables :**
  - **Barre supérieure (`TopBar`) :** Logo tactique Open-Raven, **Sélecteur rapide de modèle** (dropdown avec pastilles `Gratuit` / `Payant`), bouton **Paramètres IA** (panneau complet : `reasoning_model` + champ ID personnalisé, `fast_model`, `fallback_model`, `thinking_level` `low/medium/high/xhigh`, `max_cycles` `1..3`, toggle `Search Grounding` off par défaut, persistance `localStorage`), **Voyants de statut live** des providers, bouton **Exporter le rapport** (`Markdown` / `JSON`).
  - **Colonne gauche (`DossierPanel`) :** Zone drag-and-drop d'image, visionneuse avec zoom molette + pan + reset, bouton toggle **Bounding Boxes** (couche SVG alignée sur les dimensions rendues réelles de l'image, surlignage bidirectionnel avec les indices du feed), tiroir **EXIF/XMP/GPS** repliable.
  - **Zone centrale (`TacticalGlobeMap`) :** Carte tactique plein cadre (voir section 8.2).
  - **Colonne droite (`FeedAndComparePanel`) :**
    - **Live Agent Feed** : flux SSE en temps réel avec horodatage, badge modèle actif, badges `model_switched`, accordéons repliables pour requêtes DuckDuckGo & Overpass QL, séparateurs de cycles.
    - **Comparateur Visuel** : double mode **Côte à côte** et **Slider avant-après** interactif entre l'image analysée et la meilleure photo Panoramax/Mapillary/Wikimedia (via l'URL proxy backend), jauge `visual_match_score`, listes concordances (émeraude) / discordances (ambre), ou bascule automatique sur un aperçu **Satellite Esri** annoté si aucune couverture street-level n'existe.

### 8.2 Carte 3D Globe style Raven / OceanIR / GeoAxis & Animation Caméra
- **Moteur :** **MapLibre GL JS v5+** configuré nativement en projection **Globe 3D** (`projection: { type: 'globe' }`).
- **Esthétique gouvernementale OSINT noir profond :**
  - Fond spatial noir obsidienne (`#050508`) avec halo atmosphérique cyan/bleu-nuit discret (`sky` + `atmosphere-blend` interpolé selon le zoom + vignette/lueur orbitale subtile).
  - Couche de base par défaut : **Carto Dark Matter** (sans clé API) rehaussée d'un graticule géodésique subtil et de couches vectorielles/GeoJSON haute lisibilité (polygones de zone de recherche, anneaux radar cyan/ambre, marqueurs numérotés `#1..#5`).
  - Bascule instantanée vers **Esri World Imagery** (vue satellite haute résolution, sans clé) tout en conservant la projection Globe 3D, plus bouton de bascule **3D Globe / 2D Tactique**.
- **Dynamique de caméra cinématique (Signature Raven) :**
  1. **Veille (`idle`) :** Globe 3D centré en vue spatiale (`zoom: 1.6`, `pitch: 15`) animé d'une très lente dérive orbitale fluide (interrompue dès toute interaction souris).
  2. **Contraction temps réel (`map_zone_updated`) :** Transitions douces (`easeTo` / `flyTo`, `duration: 1800ms`) accompagnant l'entonnoir Macro $\rightarrow$ Micro avec contraction animée du cercle d'incertitude.
  3. **Verrouillage final (`final_report`) :** Animation **`flyTo` lente, majestueuse et épurée** inspirée de Raven :
     - `duration: 4600` ms, `curve: 1.55`, fonction d'easing quintique fluide (`easeInOutQuint`), zoom progressif depuis le globe jusqu'au niveau rue (`zoom: 17.5` ou adapté à `estimated_error_m`), inclinaison cinématique `pitch: 58°`, `bearing` orienté selon l'azimut estimé de la prise de vue.
     - À l'arrivée : déploiement du réticule **Target Lock** animé (double anneau concentrique + croix tactique + étiquette coordonnées monospace) et accès en un clic aux liens externes (Google Street View avec azimut exact, Google Maps, OSM, Panoramax, Mapillary).

---

## 9. Plan d'Exécution par Phases (Après Validation)

| Phase | Contenu & Livrables | Critère de validation |
| :--- | :--- | :--- |
| **Phase 0** *(actuelle)* | `IMPLEMENTATION_PLAN.md` uniquement | Validation explicite de l'utilisateur |
| **Phase 1** | Squelette projet (`.env.example`, `Makefile`, `dev.sh`), Backend FastAPI, schémas Pydantic v2, `model_registry.py`, `GeminiGateway` (rate-limit/backoff/fallback), `geoint_playbook.md`, 4 agents + `OrchestratorAgent` + SSE, `backend/cli_test.py <image_path>` | `GET /api/models` fonctionnel + `cli_test.py` exécute le pipeline réel sur une image de test dans le terminal |
| **Phase 2** | Providers réels complets : `ddgs`, Wikipedia/Wikidata, Overpass QL (avec miroirs), Nominatim/Photon, Panoramax STAC, Mapillary v4, Wikimedia Commons, agrégateur 50m -> 150m, crop 360° & boucle complète de comparaison visuelle multimodale | Vérification visuelle réelle sur coordonnées test + liens preuves fonctionnels + fallback satellite propre |
| **Phase 3** | Frontend React 19 + Vite + TS + Tailwind + MapLibre GL v5 Globe 3D style Raven, TopBar & sélecteur modèles dynamique (`localStorage`), visionneuse zoom/pan + BBoxes interactives, Live SSE Feed, Comparateur côte à côte / slider, Export Markdown/JSON | Build TypeScript strict (`tsc --noEmit` + `vite build`) sans erreur + workflow complet E2E dans le navigateur |
| **Phase 4** | Suite `pytest` d'intégration et cas limites : image sans EXIF, absence de couverture Panoramax/Mapillary (fallback satellite), simulation contrôlée HTTP `429` validant le backoff + bascule automatique vers `fallback_model` + événement SSE `model_switched` | Tous les tests passent au vert + vérification manuelle complète |

---

### Points de confirmation avant démarrage de la Phase 1
Tout le plan est prêt et strictement aligné sur la spécification. Merci de confirmer :
1. Que l'architecture, les schémas Pydantic, le contrat REST/SSE (upload `POST /api/investigate` + stream `GET /api/investigations/{id}/stream` avec replay buffer et proxy d'images local) et la stratégie Globe 3D MapLibre v5 style Raven te conviennent.
2. Si tu souhaites ajuster un détail avant que je lance l'implémentation de la **Phase 1**.
