export type ThinkingLevel = "minimal" | "low" | "medium" | "high" | "xhigh";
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
  custom_circle_aoi?: boolean;
  exclude_current_candidates?: boolean;
  thinking_level: ThinkingLevel;
  time_budget_seconds: number | null;
  model_config_override?: ModelConfigOverride;
}

export interface GlobalPlaceResult {
  id: string;
  name: string;
  label: string;
  sublabel: string;
  kind: string;
  lat: number;
  lng: number;
  bbox: [number, number, number, number] | null;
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
    | "kartaview"
    | "mapillary"
    | "wikimedia"
    | "geograph"
    | "google_lens"
    | "streetlevel_plugin"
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
export type SearchAreaType = "region" | "city" | "circle";
export type SearchAreaScope = "all" | "region" | "city";

export interface TacticalCircleAoi {
  lat: number;
  lng: number;
  radius_km: number;
  bearing_deg?: number;
  label?: string;
}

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

export interface ClueConvergenceZone {
  rank: number;
  label: string;
  center_lat: number;
  center_lng: number;
  effective_radius_km: number;
  convergence_score: number;
  matched_clues_count: number;
  total_zoned_clues: number;
  matching_clue_ids?: string[];
  matching_clue_labels?: string[];
  contradicting_clue_labels?: string[];
}

export type ArbiterVerdictKind = "SUPPORT" | "REFUTE" | "REFINE";

export interface ProvenanceCheck {
  claim: string;
  status: "verified" | "unverified" | "contradicted";
  source_tool?: string | null;
  detail: string;
}

export interface HypothesisAudit {
  candidate_id: string;
  candidate_name: string;
  verdict: ArbiterVerdictKind;
  falsification_score: number;
  supporting_evidence: string[];
  contradicting_evidence: string[];
  missing_checks: string[];
  recommended_action: string;
}

export interface AdversarialAuditReport {
  cycle: number;
  overall_verdict: ArbiterVerdictKind;
  lead_candidate_id?: string | null;
  provenance_verified_ratio: number;
  hallucination_flags: string[];
  provenance_checks: ProvenanceCheck[];
  hypothesis_audits: HypothesisAudit[];
  refinement_directives: string[];
  model_used: string;
}

export interface CausalSceneReconstruction {
  camera_platform: string;
  photographer_position: string;
  scene_activity_narrative: string;
  how_and_why_construction: string[];
  time_of_day_cue: string;
  season_weather_cue: string;
  socioeconomic_era_cue: string;
  absent_expected_features: string[];
  clue_contradictions_to_resolve: string[];
  causal_geo_constraints: string[];
}

export interface CameraCalibrationInfo {
  fov_h_deg?: number;
  fov_v_deg?: number;
  focal_length_px?: number;
  pitch_deg?: number;
  roll_deg?: number;
  horizon_y_norm?: number;
  method?: string;
  confidence?: number;
}

export interface NeuralGeoCluster {
  rank: number;
  label?: string | null;
  lat?: number;
  lng?: number;
  center_lat?: number;
  center_lng?: number;
  radius_km: number;
  probability_mass?: number;
  probability?: number;
  sample_count?: number;
  support_count?: number;
  consensus_models?: string[];
  sources?: string[];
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

export interface ForensicReport {
  summary: string;
  environment_type?: string;
  urban_scale?: string;
  plausible_secondary_cities?: string[];
  franchise_or_chain_brands?: string[];
  anti_urban_bias_note?: string | null;
  estimated_hemisphere?: "north" | "south" | "unknown";
  estimated_sun_azimuth_deg?: number | null;
  estimated_camera_heading_deg?: number | null;
  road_azimuth_deg?: number | null;
  road_curve_ahead?: "straight" | "left" | "right" | "unknown";
  horizon_max_angle_deg?: number | null;
  horizon_profile_shape?: string | null;
  driving_side?: "left" | "right" | "unknown";
  detected_languages?: string[];
  ocr_strings?: string[];
  causal_scene?: CausalSceneReconstruction | null;
  clues: VisualClue[];
  convergence_zones?: ClueConvergenceZone[];
  neural_geo_clusters?: NeuralGeoCluster[];
  neural_geo_backends?: string[];
  initial_region_hints?: string[];
  model_used: string;
}

export interface WebSearchRecord {
  id: string;
  cycle: number;
  source:
    | "duckduckgo"
    | "wikipedia"
    | "wikidata"
    | "google_grounding"
    | "reverse_image"
    | "dem_horizon"
    | "zoom_inspect"
    | "qlever_osm"
    | "overture_places"
    | "flora_biogeography"
    | "weather_archive"
    | "geometa_rag"
    | "mapillary_vtp"
    | "crossview_osm";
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
  convergence?: ClueConvergenceZone | null;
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
  contradicting_clues?: string[];
  evidence_refs?: string[];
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
  provider:
    | "panoramax"
    | "kartaview"
    | "mapillary"
    | "wikimedia"
    | "esri_aerial"
    | "google_street_view"
    | "geograph"
    | "apple_look_around"
    | "mapy_cz"
    | "naver_street"
    | "kakao_roadview";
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
  match_type?: "exact_match" | "visual_match" | "knowledge_graph" | "web_entity";
  source_domain?: string | null;
  title: string;
  page_url: string;
  image_url: string;
  proxy_url: string | null;
  crop_proxy_url: string | null;
  extracted_location: string | null;
  snippet?: string | null;
  lat: number | null;
  lng: number | null;
  similarity_score: number;
  is_exact_match_95: boolean;
  ai_rationale: string;
  user_decision: "pending" | "confirmed" | "rejected";
}

export type GoogleLensSearchType = "all" | "exact_matches" | "visual_matches";
export type GoogleLensEnginePreference = "auto" | "serpapi_lens" | "google_vision";

export interface GoogleLensKnowledgeGraph {
  title: string;
  subtitle?: string | null;
  link?: string | null;
  thumbnail?: string | null;
}

export interface GoogleLensSearchResponse {
  engine_used: "google_lens_serpapi" | "google_cloud_vision" | "unconfigured";
  search_type: GoogleLensSearchType;
  duration_ms: number;
  knowledge_graph: GoogleLensKnowledgeGraph[];
  exact_matches_count: number;
  visual_matches_count: number;
  samples: ReverseImageSample[];
  needs_configuration: boolean;
  message?: string | null;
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
  crossview_osm_score?: number | null;
  crossview_osm_notes?: string | null;
  camera_calibration?: CameraCalibrationInfo | null;
  model_used: string;
}

export interface CycleCritique {
  cycle: number;
  best_score: number;
  arbiter_verdict?: ArbiterVerdictKind | null;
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
  ach_verdict?: ArbiterVerdictKind | null;
  provenance_score?: number | null;
  causal_scene_summary?: string | null;
  verification_links: VerificationLinks;
}

export interface InvestigationState {
  investigation_id: string;
  status: InvestigationStatus;
  created_at: string;
  completed_at?: string | null;
  filename: string;
  image_url: string;
  additional_photos: AdditionalPhotoItem[];
  predefined_area?: PredefinedSearchArea | null;
  config: ResolvedModelConfig;
  active_reasoning_model: string;
  current_cycle: number;
  exif?: ExifMetadata | null;
  forensic_report?: ForensicReport | null;
  intersection_overlay?: IntersectionOverlay | null;
  zone_history: GeoZone[];
  web_searches: WebSearchRecord[];
  overpass_queries: OverpassQueryRecord[];
  candidates: GeoCandidate[];
  verifications: VisualVerificationResult[];
  adversarial_audits?: AdversarialAuditReport[];
  reverse_image_samples: ReverseImageSample[];
  critiques: CycleCritique[];
  is_final_locked: boolean;
  verdict?: FinalVerdict | null;
  error_message?: string | null;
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
  | "adversarial_audit"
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

export type KeyTestStatus = "ok" | "limit_zero" | "quota_429" | "overloaded_503" | "invalid_key" | "error";
export type KeyTestProvider = "gemini_free" | "gemini_paid" | "openrouter";

export interface KeyTestRequest {
  api_keys?: string[];
  paid_api_key?: string;
  openrouter_api_keys?: string[];
  model?: string;
  include_env_keys?: boolean;
}

export interface KeyTestItem {
  index: number;
  provider: KeyTestProvider;
  source: "ui" | "env";
  key_suffix: string;
  status: KeyTestStatus;
  http_status: number | null;
  latency_ms: number;
  detail: string;
  project_number?: string | null;
  quota_location?: string | null;
}

export interface KeyTestResponse {
  model_tested: string;
  total_tested: number;
  active_count: number;
  limit_zero_count: number;
  shared_projects: Record<string, number[]>;
  results: KeyTestItem[];
}
