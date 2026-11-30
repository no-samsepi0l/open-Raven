"""Schémas Pydantic v2 de l'état partagé d'une enquête GEOINT."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from backend.schemas.models import ResolvedModelConfig

ClueCategory = Literal[
    "license_plate",
    "road_sign",
    "bollard",
    "utility_pole",
    "street_furniture",
    "drainage_curb",
    "architecture",
    "building_fixture",
    "reflection_interior",
    "road_marking",
    "vehicle",
    "vegetation",
    "soil_geology",
    "sun_shadow",
    "language_script",
    "business_sign",
    "transit",
    "landmark",
    "topography",
    "atmosphere_camera",
    "other",
]

EnvironmentType = Literal["urban", "suburban", "rural_village", "rural_road", "coastal", "mountain", "unknown"]
UrbanScale = Literal[
    "capital_metropolis",
    "secondary_regional_city",
    "small_town",
    "village_hamlet",
    "rural_road",
    "unknown",
]
GeoZoneLevel = Literal["world", "continent", "country", "region", "city", "district", "street"]
InvestigationStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
PhotoProximityRelation = Literal["exact_spot", "within_500m"]
SearchAreaType = Literal["region", "city"]


class BoundingBox(BaseModel):
    """Coordonnées normalisées Gemini [ymin, xmin, ymax, xmax] sur l'échelle explicite [0, 1000]."""

    scale: Literal[1000] = Field(
        default=1000,
        description="Échelle normalisée explicite Gemini [0, 1000] alignée après exif_transpose()",
    )
    ymin: int = Field(ge=0, le=1000)
    xmin: int = Field(ge=0, le=1000)
    ymax: int = Field(ge=0, le=1000)
    xmax: int = Field(ge=0, le=1000)

    @model_validator(mode="after")
    def validate_bounds(self) -> "BoundingBox":
        if self.ymax <= self.ymin or self.xmax <= self.xmin:
            raise ValueError(
                f"BoundingBox invalide (ymax > ymin et xmax > xmin requis sur [0, 1000]): "
                f"[{self.ymin}, {self.xmin}, {self.ymax}, {self.xmax}]"
            )
        return self

    def as_list(self) -> list[int]:
        """Retourne [ymin, xmin, ymax, xmax] normalisé sur [0, 1000]."""
        return [self.ymin, self.xmin, self.ymax, self.xmax]

    @classmethod
    def from_raw_box(cls, raw: list[int | float] | dict[str, int | float] | None) -> "BoundingBox | None":
        """Normalise et sécurise une bounding box issue d'un modèle vers [0, 1000]."""
        if raw is None:
            return None
        if isinstance(raw, dict):
            vals = [raw.get("ymin"), raw.get("xmin"), raw.get("ymax"), raw.get("xmax")]
        elif isinstance(raw, (list, tuple)) and len(raw) == 4:
            vals = list(raw)
        else:
            return None

        if any(v is None for v in vals):
            return None

        nums = [float(v) for v in vals]
        # Si le modèle renvoie [0..1], convertit automatiquement en [0..1000]
        if max(nums) <= 1.0 and min(nums) >= 0.0:
            nums = [n * 1000.0 for n in nums]

        ymin, xmin, ymax, xmax = (max(0, min(1000, int(round(n)))) for n in nums)
        if ymin > ymax:
            ymin, ymax = ymax, ymin
        if xmin > xmax:
            xmin, xmax = xmax, xmin
        if ymax <= ymin or xmax <= xmin:
            return None

        return cls(scale=1000, ymin=ymin, xmin=xmin, ymax=ymax, xmax=xmax)


class ExifMetadata(BaseModel):
    """Métadonnées extraites sur l'image brute avant exif_transpose()."""

    has_exif: bool = False
    width: int
    height: int
    raw_width: int
    raw_height: int
    orientation_applied: bool = False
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


class AdditionalPhotoItem(BaseModel):
    """Photo supplémentaire liée à l'enquête (même endroit exact <= 30 m ou zone < 500 m)."""

    id: str
    filename: str
    image_url: str
    proximity: PhotoProximityRelation = "within_500m"
    exif: ExifMetadata | None = None


class PredefinedSearchArea(BaseModel):
    """Zone géographique prédéfinie (Région ou Ville) sélectionnée avant le lancement d'une recherche spécifique."""

    id: str | None = None
    label: str = Field(min_length=1, max_length=240)
    short_name: str | None = Field(default=None, max_length=160)
    area_type: SearchAreaType = "region"
    country: str | None = None
    region: str | None = None
    city: str | None = None
    lat: float = Field(ge=-90.0, le=90.0)
    lng: float = Field(ge=-180.0, le=180.0)
    radius_m: float = Field(default=25000.0, ge=500.0, le=2_000_000.0)
    bbox: list[float] | None = None
    geojson: dict[str, Any] | None = None


class ClueFootprintZone(BaseModel):
    """Zone géographique dans laquelle un élément observé (flore, sol, poteau, architecture...) est typique."""

    label: str
    center_lat: float = Field(ge=-90.0, le=90.0)
    center_lng: float = Field(ge=-180.0, le=180.0)
    radius_km: float = Field(ge=1.0, le=6000.0)
    specificity_weight: float = Field(default=0.7, ge=0.1, le=1.0)


class ClueConvergenceZone(BaseModel):
    """Zone d'intersection mathématique où le maximum d'indices indépendants convergent simultanément."""

    rank: int = Field(ge=1)
    label: str
    center_lat: float = Field(ge=-90.0, le=90.0)
    center_lng: float = Field(ge=-180.0, le=180.0)
    effective_radius_km: float = Field(ge=1.0)
    convergence_score: float = Field(ge=0.0, le=1.0)
    matched_clues_count: int = Field(ge=0)
    total_zoned_clues: int = Field(ge=0)
    matching_clue_ids: list[str] = Field(default_factory=list)
    matching_clue_labels: list[str] = Field(default_factory=list)
    contradicting_clue_labels: list[str] = Field(default_factory=list)


class ElementEllipseLobe(BaseModel):
    """Zone géographique élémentaire (ellipse orientée) représentant la présence d'un indice dans la zone du Cycle 1."""

    center_lat: float = Field(ge=-90.0, le=90.0)
    center_lng: float = Field(ge=-180.0, le=180.0)
    semi_major_km: float = Field(gt=0.05, le=1200.0)
    semi_minor_km: float = Field(gt=0.05, le=1200.0)
    azimuth_deg: float = Field(default=0.0, ge=0.0, le=360.0)


class ElementSpatialFootprint(BaseModel):
    """Empreinte spatiale d'un élément visuel spécifique à l'intérieur de la zone du Cycle 1."""

    index: int = Field(ge=1)
    clue_id: str | None = None
    label: str
    category: str = "other"
    specificity_weight: float = Field(default=0.8, ge=0.1, le=1.0)
    rationale: str = ""
    lobes: list[ElementEllipseLobe] = Field(default_factory=list)


class IntersectionOverlay(BaseModel):
    """Résultat complet de l'intersection par grille dense 2D (Cycle 2) : zones violettes, recouvrements verts et noyau rouge."""

    cycle: int = 2
    parent_label: str
    parent_lat: float = Field(ge=-90.0, le=90.0)
    parent_lng: float = Field(ge=-180.0, le=180.0)
    parent_radius_m: float = Field(gt=0.0)
    element_count: int = Field(ge=0)
    max_overlap_count: int = Field(ge=0)
    elements: list[ElementSpatialFootprint] = Field(default_factory=list)
    peaks: list[ClueConvergenceZone] = Field(default_factory=list)
    geojson: dict[str, object] = Field(default_factory=dict)


class VisualClue(BaseModel):
    """Indice visuel forensique structuré avec certitude, bounding box et empreintes géographiques."""

    id: str
    category: ClueCategory
    label: str
    description: str
    ocr_text: str | None = None
    geo_implication: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox | None = None
    regional_zones: list[ClueFootprintZone] = Field(default_factory=list)


class ForensicReport(BaseModel):
    """Sortie structurée de ForensicExtractorAgent."""

    summary: str
    environment_type: EnvironmentType = "unknown"
    urban_scale: UrbanScale = "unknown"
    plausible_secondary_cities: list[str] = Field(default_factory=list)
    franchise_or_chain_brands: list[str] = Field(default_factory=list)
    anti_urban_bias_note: str | None = None
    estimated_hemisphere: Literal["north", "south", "unknown"] = "unknown"
    estimated_sun_azimuth_deg: float | None = None
    estimated_camera_heading_deg: float | None = None
    road_azimuth_deg: float | None = None
    road_curve_ahead: Literal["straight", "left", "right", "unknown"] = "unknown"
    horizon_max_angle_deg: float | None = None
    horizon_profile_shape: str | None = None
    driving_side: Literal["left", "right", "unknown"] = "unknown"
    detected_languages: list[str] = Field(default_factory=list)
    ocr_strings: list[str] = Field(default_factory=list)
    clues: list[VisualClue] = Field(default_factory=list)
    convergence_zones: list[ClueConvergenceZone] = Field(default_factory=list)
    initial_region_hints: list[str] = Field(default_factory=list)
    model_used: str


class WebSearchRecord(BaseModel):
    """Trace d'une requête de recherche Web ou d'image inversée OSINT."""

    id: str
    cycle: int
    source: Literal[
        "duckduckgo",
        "wikipedia",
        "wikidata",
        "google_grounding",
        "reverse_image",
        "dem_horizon",
    ]
    query: str
    result_count: int
    snippets: list[dict[str, str]] = Field(default_factory=list)
    duration_ms: int = 0


class OverpassQueryRecord(BaseModel):
    """Trace d'une requête Overpass QL validée et exécutée."""

    id: str
    cycle: int
    purpose: str
    query_ql: str
    endpoint_used: str = ""
    validated: bool = True
    elements_found: int = 0
    extracted_points: list[dict[str, float | str]] = Field(default_factory=list)
    error: str | None = None
    duration_ms: int = 0


class GeoZone(BaseModel):
    """Zone de recherche progressive Macro -> Micro sur la carte."""

    level: GeoZoneLevel
    label: str
    center_lat: float = Field(ge=-90.0, le=90.0)
    center_lng: float = Field(ge=-180.0, le=180.0)
    radius_km: float = Field(gt=0.0)
    bbox: tuple[float, float, float, float] | None = None


class GeoCandidate(BaseModel):
    """Candidat géographique classé produit par GeoHypothesizerAgent."""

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
    source: Literal[
        "exif_gps",
        "overpass",
        "nominatim",
        "web_search",
        "reverse_image_95",
        "zone_intersection",
        "road_geometry",
        "dem_horizon",
        "local_vpr_lightglue",
        "local_crossview",
        "visual_reasoning",
    ] = "visual_reasoning"


class StreetPhoto(BaseModel):
    """Photo street-level ou orthophoto aérienne centrée (servie par ID interne)."""

    id: str
    provider: Literal["panoramax", "kartaview", "mapillary", "wikimedia", "esri_aerial", "google_street_view"]
    image_url: str
    proxy_url: str | None = Field(
        default=None,
        description="Endpoint proxy sécurisé /api/investigations/{id}/photos/{photo_id}",
    )
    viewer_url: str | None = None
    lat: float = Field(ge=-90.0, le=90.0)
    lng: float = Field(ge=-180.0, le=180.0)
    distance_m: float = Field(ge=0.0)
    compass_angle_deg: float | None = None
    azimuth_delta_deg: float | None = None
    is_panorama_360: bool = False
    captured_at: str | None = None
    attribution: str | None = None


class VisualVerificationResult(BaseModel):
    """Résultat de la comparaison géométrique et structurelle pour un candidat."""

    candidate_id: str
    cycle: int
    street_coverage_found: bool
    search_radius_used_m: int = 50
    providers_queried: list[str] = Field(default_factory=list)
    photos_inspected: list[StreetPhoto] = Field(default_factory=list)
    best_photo: StreetPhoto | None = None
    visual_match_score: int = Field(default=0, ge=0, le=100)
    matches: list[str] = Field(default_factory=list)
    mismatches: list[str] = Field(default_factory=list)
    geometric_notes: str = ""
    satellite_fallback_note: str | None = None
    model_used: str


class CycleCritique(BaseModel):
    """Synthèse critique déclenchant un cycle de raffinement ciblé."""

    cycle: int
    best_score: int = Field(ge=0, le=100)
    rejected_candidates: list[str] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)
    refinement_directives: list[str] = Field(default_factory=list)


class ReverseImageSample(BaseModel):
    """Échantillon visuel issu de la recherche inversée, trié par score IA et confirmable par l'utilisateur."""

    id: str
    cycle: int = 1
    source: str
    title: str
    page_url: str
    image_url: str
    proxy_url: str | None = None
    crop_proxy_url: str | None = None
    extracted_location: str | None = None
    lat: float | None = None
    lng: float | None = None
    similarity_score: int = Field(default=0, ge=0, le=100)
    is_exact_match_95: bool = False
    ai_rationale: str = ""
    user_decision: Literal["pending", "confirmed", "rejected"] = "pending"


class ExcludedLocation(BaseModel):
    """Faux résultat explicitement rejeté par l'utilisateur (exclu des cycles suivants)."""

    label: str
    lat: float = Field(ge=-90.0, le=90.0)
    lng: float = Field(ge=-180.0, le=180.0)
    exclusion_radius_m: float = Field(default=600.0, ge=30.0)


class VerificationLinks(BaseModel):
    """Liens directs de vérification manuelle pour l'analyste."""

    google_maps: str
    google_street_view: str
    openstreetmap: str
    panoramax: str
    mapillary: str


class FinalVerdict(BaseModel):
    """Verdict GEOINT final émis par OrchestratorAgent."""

    lat: float = Field(ge=-90.0, le=90.0)
    lng: float = Field(ge=-180.0, le=180.0)
    estimated_error_m: float = Field(gt=0.0)
    confidence_score: int = Field(ge=0, le=100)
    visual_match_score: int = Field(ge=0, le=100)
    location_label: str
    country: str
    region: str | None = None
    city: str | None = None
    address_or_street: str | None = None
    best_candidate_id: str | None = None
    best_evidence_photo: StreetPhoto | None = None
    street_coverage_available: bool = False
    summary: str
    key_evidence: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    verification_links: VerificationLinks


class InvestigationState(BaseModel):
    """État partagé complet d'une enquête multi-agents."""

    investigation_id: str
    status: InvestigationStatus = "queued"
    created_at: datetime
    completed_at: datetime | None = None
    filename: str
    image_url: str
    additional_photos: list[AdditionalPhotoItem] = Field(default_factory=list)
    predefined_area: PredefinedSearchArea | None = None
    config: ResolvedModelConfig
    active_reasoning_model: str
    current_cycle: int = 1
    exif: ExifMetadata | None = None
    forensic_report: ForensicReport | None = None
    intersection_overlay: IntersectionOverlay | None = None
    zone_history: list[GeoZone] = Field(default_factory=list)
    web_searches: list[WebSearchRecord] = Field(default_factory=list)
    overpass_queries: list[OverpassQueryRecord] = Field(default_factory=list)
    candidates: list[GeoCandidate] = Field(default_factory=list)
    verifications: list[VisualVerificationResult] = Field(default_factory=list)
    reverse_image_samples: list[ReverseImageSample] = Field(default_factory=list)
    critiques: list[CycleCritique] = Field(default_factory=list)
    excluded_locations: list[ExcludedLocation] = Field(default_factory=list)
    is_final_locked: bool = False
    verdict: FinalVerdict | None = None
    error_message: str | None = None


class InvestigationStartResponse(BaseModel):
    """Réponse 202 Accepted de POST /api/investigate."""

    investigation_id: str
    status: InvestigationStatus
    stream_url: str
    image_url: str
    cancel_url: str
    resolved_config: ResolvedModelConfig
