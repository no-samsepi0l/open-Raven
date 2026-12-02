export type ThinkingLevel = "low" | "medium" | "high" | "xhigh";
export type ModelTier = "free" | "paid" | "custom";
export type ModelRole = "reasoning" | "fast" | "fallback";
export type ModelProvider = "gemini" | "openrouter";

export interface ModelInfo {
  id: string;
  display_name: string;
  tier: ModelTier;
  badge_label: "Free" | "Paid" | "Custom";
  provider?: ModelProvider;
  supports_thinking_level: boolean;
  allowed_thinking_levels: ThinkingLevel[];
  disallow_sampling_params: boolean;
  recommended_roles: ModelRole[];
  is_active_reasoning: boolean;
  is_active_fast: boolean;
  is_active_fallback: boolean;
  description: string;
}

export interface ModelConfigOverride {
  reasoning_model?: string;
  fast_model?: string;
  fallback_model?: string;
  thinking_level?: ThinkingLevel;
  max_cycles?: number;
  enable_search_grounding?: boolean;
  time_budget_seconds?: number | null;
  use_paid_api?: boolean;
  api_keys?: string[];
  paid_api_key?: string;
  openrouter_api_keys?: string[];
}

export interface ResolvedModelConfig {
  reasoning_model: string;
  fast_model: string;
  fallback_model: string;
  thinking_level: ThinkingLevel;
  max_cycles: number;
  max_candidates: number;
  enable_search_grounding: boolean;
  time_budget_seconds: number | null;
  use_paid_api?: boolean;
}

export interface DrilldownPayload {
  mode?: "continue_zone" | "retry_exclude";
  target_stage: "city" | "district" | "street";
  focus_label?: string;
  focus_lat?: number;
  focus_lng?: number;
  focus_radius_m?: number;
  exclude_current_candidates?: boolean;
  thinking_level: ThinkingLevel;
  time_budget_seconds: number | null;
  model_config_override?: ModelConfigOverride;
}

export interface ModelsResponse {
  models: ModelInfo[];
  defaults: ResolvedModelConfig;
}

export interface ProviderStatusItem {
  id:
    | "gemini"
    | "openrouter"
    | "duckduckgo"
    | "osm_overpass"
    | "panoramax"
    | "mapillary"
    | "wikimedia"
    | "local_pytorch_vpr";
  name: string;
  status: "ready" | "degraded" | "disabled" | "error";
  requires_key: boolean;
  configured: boolean;
  detail: string;
}

export interface ProvidersStatusResponse {
  providers: ProviderStatusItem[];
}

export type ClueCategory =
  | "license_plate"
  | "road_sign"
  | "bollard"
  | "utility_pole"
  | "street_furniture"
  | "drainage_curb"
  | "architecture"
  | "building_fixture"
  | "reflection_interior"
  | "road_marking"
  | "vehicle"
  | "vegetation"
  | "soil_geology"
  | "sun_shadow"
  | "language_script"
  | "business_sign"
  | "transit"
  | "landmark"
  | "topography"
  | "atmosphere_camera"
  | "other";

export interface BoundingBox {
  scale: 1000;
  ymin: number;
  xmin: number;
  ymax: number;
  xmax: number;
}

export interface ExifMetadata {
  has_exif: boolean;
  width: number;
  height: number;
  raw_width: number;
  raw_height: number;
  orientation_applied: boolean;
  aspect_ratio: number;
  format: string;
  camera_make: string | null;
  camera_model: string | null;
  datetime_original: string | null;
  gps_lat: number | null;
  gps_lng: number | null;
  gps_altitude_m: number | null;
  gps_img_direction_deg: number | null;
  focal_length_mm: number | null;
  raw_tags: Record<string, string>;
}

export type PhotoProximityRelation = "exact_spot" | "within_500m";
export type SearchAreaType = "region" | "city";
export type SearchAreaScope = "all" | "region" | "city";

export interface PredefinedSearchArea {
  id: string;
  label: string;
  short_name: string;
  area_type: SearchAreaType;
  country?: string | null;
  region?: string | null;
  city?: string | null;
  lat: number;
  lng: number;
  radius_m: number;
  bbox: [number, number, number, number];
  geojson: GeoJSON.Polygon | GeoJSON.MultiPolygon;
  source?: string;
}

export interface AdditionalPhotoItem {
  id: string;
  filename: string;
  image_url: string;
  proximity: PhotoProximityRelation;
  exif?: ExifMetadata | null;
}

export interface ClueFootprintZone {
  label: string;
  center_lat: number;
  center_lng: number;
  radius_km: number;
  specificity_weight: number;
}

export interface VisualClue {
  id: string;
  category: ClueCategory;
  label: string;
  description: string;
  ocr_text: string | null;
  geo_implication: string;
  confidence: number;
  bbox: BoundingBox | null;
  regional_zones?: ClueFootprintZone[];
}

export interface WebSearchRecord {
  id: string;
  cycle: number;
  source: "duckduckgo" | "wikipedia" | "wikidata" | "google_grounding" | "reverse_image" | "dem_horizon" | "zoom_inspect";
  query: string;
  result_count: number;
  snippets: Array<{ title?: string; url?: string; snippet?: string }>;
  duration_ms: number;
}

export interface OverpassQueryRecord {
  id: string;
  cycle: number;
  purpose: string;
  query_ql: string;
  endpoint_used: string;
  validated: boolean;
  elements_found: number;
  extracted_points: Array<Record<string, string | number>>;
  error: string | null;
  duration_ms: number;
}

export type GeoZoneLevel = "world" | "continent" | "country" | "region" | "city" | "district" | "street";

export interface GeoZone {
  level: GeoZoneLevel;
  label: string;
  center_lat: number;
  center_lng: number;
  radius_km: number;
  bbox?: [number, number, number, number] | null;
}

export interface GeoCandidate {
  id: string;
  rank: number;
  cycle: number;
  name: string;
  country: string;
  region: string | null;
  city: string | null;
  street_hint: string | null;
  lat: number;
  lng: number;
  uncertainty_radius_m: number;
  prior_confidence: number;
  rationale: string;
  supporting_clues: string[];
  source:
    | "exif_gps"
    | "overpass"
    | "nominatim"
    | "web_search"
    | "reverse_image_95"
    | "zone_intersection"
    | "road_geometry"
    | "dem_horizon"
    | "local_vpr_lightglue"
    | "local_crossview"
    | "visual_reasoning";
}

export interface StreetPhoto {
  id: string;
  provider: "panoramax" | "kartaview" | "mapillary" | "wikimedia" | "esri_aerial" | "google_street_view";
  image_url: string;
  proxy_url: string | null;
  viewer_url: string | null;
  lat: number;
  lng: number;
  distance_m: number;
  compass_angle_deg: number | null;
  azimuth_delta_deg: number | null;
  is_panorama_360: boolean;
  captured_at: string | null;
  attribution: string | null;
}

export interface ReverseImageSample {
  id: string;
  cycle: number;
  source: string;
  title: string;
  page_url: string;
  image_url: string;
  proxy_url: string | null;
  crop_proxy_url: string | null;
  extracted_location: string | null;
  lat: number | null;
  lng: number | null;
  similarity_score: number;
  is_exact_match_95: boolean;
  ai_rationale: string;
  user_decision: "pending" | "confirmed" | "rejected";
}

export interface VisualVerificationResult {
  candidate_id: string;
  cycle: number;
  street_coverage_found: boolean;
  search_radius_used_m: number;
  providers_queried: string[];
  photos_inspected: StreetPhoto[];
  best_photo: StreetPhoto | null;
  visual_match_score: number;
  matches: string[];
  mismatches: string[];
  geometric_notes: string;
  satellite_fallback_note: string | null;
  model_used: string;
}

export interface CycleCritique {
  cycle: number;
  best_score: number;
  rejected_candidates: string[];
  failure_reasons: string[];
  refinement_directives: string[];
}

export interface VerificationLinks {
  google_maps: string;
  google_street_view: string;
  openstreetmap: string;
  panoramax: string;
  mapillary: string;
}

export interface FinalVerdict {
  lat: number;
  lng: number;
  estimated_error_m: number;
  confidence_score: number;
  visual_match_score: number;
  location_label: string;
  country: string;
  region: string | null;
  city: string | null;
  address_or_street: string | null;
  best_candidate_id: string | null;
  best_evidence_photo: StreetPhoto | null;
  street_coverage_available: boolean;
  summary: string;
  key_evidence: string[];
  caveats: string[];
  verification_links: VerificationLinks;
}

export type InvestigationStatus = "idle" | "queued" | "running" | "completed" | "failed" | "cancelled";

export interface InvestigationStartResponse {
  investigation_id: string;
  status: InvestigationStatus;
  stream_url: string;
  image_url: string;
  cancel_url: string;
  resolved_config: ResolvedModelConfig;
}

export interface ElementEllipseLobe {
  center_lat: number;
  center_lng: number;
  semi_major_km: number;
  semi_minor_km: number;
  azimuth_deg: number;
}

export interface ElementSpatialFootprint {
  index: number;
  clue_id: string | null;
  label: string;
  category: string;
  specificity_weight: number;
  rationale: string;
  lobes: ElementEllipseLobe[];
}

export interface IntersectionOverlay {
  cycle: number;
  parent_label: string;
  parent_lat: number;
  parent_lng: number;
  parent_radius_m: number;
  element_count: number;
  max_overlap_count: number;
  elements: ElementSpatialFootprint[];
  geojson: GeoJSON.FeatureCollection;
}

export type SSEEventType =
  | "agent_started"
  | "model_switched"
  | "exif_extracted"
  | "clue_detected"
  | "bbox_ready"
  | "web_search"
  | "reverse_samples_ready"
  | "overpass_query"
  | "intersection_ready"
  | "map_zone_updated"
  | "candidate_verified"
  | "cycle_refined"
  | "final_report"
  | "cancelled"
  | "error"
  | "heartbeat";

export interface SSEEvent<T = Record<string, unknown>> {
  event_id: number;
  type: SSEEventType;
  timestamp: string;
  cycle: number;
  agent: string;
  payload: T;
}
