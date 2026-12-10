"""Pydantic v2 schemas for the shared state of a GEOINT investigation."""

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
SearchAreaType = Literal["region", "city", "circle"]
ArbiterVerdictKind = Literal["SUPPORT", "REFUTE", "REFINE"]


class BoundingBox(BaseModel):
    """Gemini normalized coordinates [ymin, xmin, ymax, xmax] on the explicit [0, 1000] scale."""

    scale: Literal[1000] = Field(
        default=1000,
        description="Explicit Gemini normalized [0, 1000] scale aligned after exif_transpose()",
    )
    ymin: int = Field(ge=0, le=1000)
    xmin: int = Field(ge=0, le=1000)
    ymax: int = Field(ge=0, le=1000)
    xmax: int = Field(ge=0, le=1000)

    @model_validator(mode="after")
    def validate_bounds(self) -> "BoundingBox":
        if self.ymax <= self.ymin or self.xmax <= self.xmin:
            raise ValueError(
                f"Invalid BoundingBox (requires ymax > ymin and xmax > xmin on [0, 1000]): "
                f"[{self.ymin}, {self.xmin}, {self.ymax}, {self.xmax}]"
            )
        return self

    def as_list(self) -> list[int]:
        """Return [ymin, xmin, ymax, xmax] normalized on [0, 1000]."""
        return [self.ymin, self.xmin, self.ymax, self.xmax]

    @classmethod
    def from_raw_box(cls, raw: list[int | float] | dict[str, int | float] | None) -> "BoundingBox | None":
        """Normalize and safely validate a model-produced bounding box to [0, 1000]."""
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
        # If the model returns [0..1], automatically convert to [0..1000]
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
    """Metadata extracted from the raw image before exif_transpose()."""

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
    """Additional photo linked to the investigation (exact same spot <= 30 m or within < 500 m)."""

    id: str
    filename: str
    image_url: str
    proximity: PhotoProximityRelation = "within_500m"
    exif: ExifMetadata | None = None


class PredefinedSearchArea(BaseModel):
    """Predefined geographic area (Region, City, or Tactical Circle <= 25 km) selected for Specific Search."""

    id: str | None = None
    label: str = Field(min_length=1, max_length=240)
    short_name: str | None = Field(default=None, max_length=160)
    area_type: SearchAreaType = "region"
    country: str | None = None
    region: str | None = None
    city: str | None = None
    lat: float = Field(ge=-90.0, le=90.0)
    lng: float = Field(ge=-180.0, le=180.0)
    radius_m: float = Field(default=25000.0, ge=150.0, le=2_000_000.0)
    bbox: list[float] | None = None
    geojson: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _enforce_tactical_circle_cap(self) -> "PredefinedSearchArea":
        if self.area_type == "circle" and self.radius_m > 25_000.0:
            self.radius_m = 25_000.0
        return self


class ClueFootprintZone(BaseModel):
    """Geographic area where an observed feature (flora, soil, utility pole, architecture, etc.) is typical."""

    label: str
    center_lat: float = Field(ge=-90.0, le=90.0)
    center_lng: float = Field(ge=-180.0, le=180.0)
    radius_km: float = Field(ge=1.0, le=6000.0)
    specificity_weight: float = Field(default=0.7, ge=0.1, le=1.0)


class ClueConvergenceZone(BaseModel):
    """Mathematical intersection zone where the maximum number of independent clues converge simultaneously."""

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
    """Elementary geographic zone (oriented ellipse) representing a clue's presence within the Cycle 1 area."""

    center_lat: float = Field(ge=-90.0, le=90.0)
    center_lng: float = Field(ge=-180.0, le=180.0)
    semi_major_km: float = Field(gt=0.05, le=1200.0)
    semi_minor_km: float = Field(gt=0.05, le=1200.0)
    azimuth_deg: float = Field(default=0.0, ge=0.0, le=360.0)


class ElementSpatialFootprint(BaseModel):
    """Spatial footprint of a specific visual element inside the Cycle 1 zone."""

    index: int = Field(ge=1)
    clue_id: str | None = None
    label: str
    category: str = "other"
    specificity_weight: float = Field(default=0.8, ge=0.1, le=1.0)
    rationale: str = ""
    lobes: list[ElementEllipseLobe] = Field(default_factory=list)


class IntersectionOverlay(BaseModel):
    """Full result of the 2D dense-grid intersection (Cycle 2): dashed element ellipses, overlap zones, and convergence core."""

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


class NeuralGeoCluster(BaseModel):
    """Spatial probability cluster produced by the local neural prior (PLONK S² Flow + GeoCLIP)."""

    rank: int = Field(ge=1)
    label: str
    lat: float = Field(ge=-90.0, le=90.0)
    lng: float = Field(ge=-180.0, le=180.0)
    radius_km: float = Field(gt=0.0)
    probability_mass: float = Field(ge=0.0, le=1.0)
    sample_count: int = Field(default=1, ge=1)
    consensus_models: list[str] = Field(default_factory=list)


class VisualClue(BaseModel):
    """Structured forensic visual clue with confidence, bounding box, and geographic footprints."""

    id: str
    category: ClueCategory
    label: str
    description: str
    ocr_text: str | None = None
    geo_implication: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox | None = None
    regional_zones: list[ClueFootprintZone] = Field(default_factory=list)


class CausalSceneReconstruction(BaseModel):
    """Deep causal and contextual 3D scene reconstruction ('Inhabit / Play the Scene')."""

    camera_platform: Literal[
        "handheld_pedestrian",
        "car_dashboard",
        "streetview_car",
        "bicycle_scooter",
        "elevated_balcony",
        "drone_aerial",
        "indoors_through_window",
        "unknown",
    ] = "unknown"
    photographer_position: str = Field(
        default="",
        description="Where the camera physically stands, eye height, vantage, and what lies just outside/behind the frame.",
    )
    scene_activity_narrative: str = Field(
        default="",
        description="Play the scene in real life: what is happening 30s before/during/after shutter and why this photo was taken here.",
    )
    how_and_why_construction: list[str] = Field(
        default_factory=list,
        description="For major objects/buildings/roads/infrastructure: HOW each is built/manufactured and WHY it exists there (climate, engineering code, regulatory law, local material, economic purpose).",
    )
    time_of_day_cue: str = ""
    season_weather_cue: str = ""
    socioeconomic_era_cue: str = Field(
        default="",
        description="Urban fabric era, zoning context, and maintenance/economic clues.",
    )
    absent_expected_features: list[str] = Field(
        default_factory=list,
        description="Negative evidence: features conspicuously ABSENT that eliminate regions (e.g., no front plates, no snow guards, no EU blue strip, no sidewalks).",
    )
    clue_contradictions_to_resolve: list[str] = Field(
        default_factory=list,
        description="Apparent contradictions across clues (e.g., foreign license plate, ornamental palm in temperate climate, English shop name in non-English country) and how to resolve them.",
    )
    causal_geo_constraints: list[str] = Field(
        default_factory=list,
        description="Hard geographic constraints derived from the lived causal context.",
    )


class ForensicReport(BaseModel):
    """Structured output of ForensicExtractorAgent."""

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
    causal_scene: CausalSceneReconstruction | None = None
    clues: list[VisualClue] = Field(default_factory=list)
    convergence_zones: list[ClueConvergenceZone] = Field(default_factory=list)
    neural_geo_clusters: list[NeuralGeoCluster] = Field(default_factory=list)
    neural_geo_backends: list[str] = Field(default_factory=list)
    initial_region_hints: list[str] = Field(default_factory=list)
    model_used: str


class WebSearchRecord(BaseModel):
    """Record of an OSINT web search or reverse image search query."""

    id: str
    cycle: int
    source: Literal[
        "duckduckgo",
        "wikipedia",
        "wikidata",
        "google_grounding",
        "reverse_image",
        "dem_horizon",
        "zoom_inspect",
        "qlever_osm",
        "overture_places",
        "flora_biogeography",
        "weather_archive",
        "geometa_rag",
        "mapillary_vtp",
        "crossview_osm",
    ]
    query: str
    result_count: int
    snippets: list[dict[str, str]] = Field(default_factory=list)
    duration_ms: int = 0


class OverpassQueryRecord(BaseModel):
    """Record of a validated and executed Overpass QL query."""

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
    """Progressive Macro -> Micro search zone on the map."""

    level: GeoZoneLevel
    label: str
    center_lat: float = Field(ge=-90.0, le=90.0)
    center_lng: float = Field(ge=-180.0, le=180.0)
    radius_km: float = Field(gt=0.0)
    bbox: tuple[float, float, float, float] | None = None


class GeoCandidate(BaseModel):
    """Ranked geographic candidate produced by GeoHypothesizerAgent."""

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
    contradicting_clues: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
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
    """Street-level photo or centered aerial orthophoto (served by internal ID)."""

    id: str
    provider: Literal[
        "panoramax",
        "kartaview",
        "mapillary",
        "wikimedia",
        "esri_aerial",
        "google_street_view",
        "geograph",
        "apple_look_around",
        "mapy_cz",
        "naver_street",
        "kakao_roadview",
    ]
    image_url: str
    proxy_url: str | None = Field(
        default=None,
        description="Secure proxy endpoint /api/investigations/{id}/photos/{photo_id}",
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
    """Result of geometric and structural comparison for a candidate."""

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
    crossview_osm_score: int | None = Field(default=None, ge=0, le=100)
    crossview_osm_notes: str | None = None
    camera_calibration: dict[str, Any] | None = None
    model_used: str


class ProvenanceCheck(BaseModel):
    """Deterministic or LLM-assisted provenance audit entry for a factual claim."""

    claim: str
    status: Literal["verified", "unverified", "contradicted"]
    source_tool: str | None = None
    detail: str


class HypothesisAudit(BaseModel):
    """Analysis of Competing Hypotheses (ACH) falsification audit for a single candidate."""

    candidate_id: str
    candidate_name: str
    verdict: ArbiterVerdictKind
    falsification_score: int = Field(ge=0, le=100)
    supporting_evidence: list[str] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    missing_checks: list[str] = Field(default_factory=list)
    recommended_action: str = ""


class AdversarialAuditReport(BaseModel):
    """Phase 4C ACH / GeoPAVE adversarial audit report for an investigation cycle."""

    cycle: int = Field(ge=1)
    overall_verdict: ArbiterVerdictKind
    lead_candidate_id: str | None = None
    provenance_verified_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    hallucination_flags: list[str] = Field(default_factory=list)
    provenance_checks: list[ProvenanceCheck] = Field(default_factory=list)
    hypothesis_audits: list[HypothesisAudit] = Field(default_factory=list)
    refinement_directives: list[str] = Field(default_factory=list)
    model_used: str = "deterministic"


class CycleCritique(BaseModel):
    """Critical summary triggering a targeted refinement cycle."""

    cycle: int
    best_score: int = Field(ge=0, le=100)
    arbiter_verdict: ArbiterVerdictKind | None = None
    rejected_candidates: list[str] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)
    refinement_directives: list[str] = Field(default_factory=list)


class ReverseImageSample(BaseModel):
    """Visual sample from on-demand Google Lens / Google Web Detection search, confirmable by the user."""

    id: str
    cycle: int = 1
    source: str
    match_type: Literal["exact_match", "visual_match", "knowledge_graph", "web_entity"] = "visual_match"
    source_domain: str | None = None
    title: str
    page_url: str
    image_url: str
    proxy_url: str | None = None
    crop_proxy_url: str | None = None
    extracted_location: str | None = None
    snippet: str | None = None
    lat: float | None = None
    lng: float | None = None
    similarity_score: int = Field(default=0, ge=0, le=100)
    is_exact_match_95: bool = False
    ai_rationale: str = ""
    user_decision: Literal["pending", "confirmed", "rejected"] = "pending"


class ExcludedLocation(BaseModel):
    """False result explicitly rejected by the user (excluded from subsequent cycles)."""

    label: str
    lat: float = Field(ge=-90.0, le=90.0)
    lng: float = Field(ge=-180.0, le=180.0)
    exclusion_radius_m: float = Field(default=600.0, ge=30.0)


class VerificationLinks(BaseModel):
    """Direct manual verification links for the analyst."""

    google_maps: str
    google_street_view: str
    openstreetmap: str
    panoramax: str
    mapillary: str


class FinalVerdict(BaseModel):
    """Final GEOINT verdict issued by OrchestratorAgent."""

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
    ach_verdict: ArbiterVerdictKind | None = None
    provenance_score: int | None = Field(default=None, ge=0, le=100)
    causal_scene_summary: str | None = None
    verification_links: VerificationLinks


class InvestigationState(BaseModel):
    """Complete shared state of a multi-agent investigation."""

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
    adversarial_audits: list[AdversarialAuditReport] = Field(default_factory=list)
    reverse_image_samples: list[ReverseImageSample] = Field(default_factory=list)
    critiques: list[CycleCritique] = Field(default_factory=list)
    excluded_locations: list[ExcludedLocation] = Field(default_factory=list)
    is_final_locked: bool = False
    verdict: FinalVerdict | None = None
    error_message: str | None = None


class InvestigationStartResponse(BaseModel):
    """202 Accepted response for POST /api/investigate."""

    investigation_id: str
    status: InvestigationStatus
    stream_url: str
    image_url: str
    cancel_url: str
    resolved_config: ResolvedModelConfig
