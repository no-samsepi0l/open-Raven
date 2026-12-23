import { resolveApiUrl } from "../config";
import type {
  AdditionalPhotoItem,
  AdversarialAuditReport,
  CycleCritique,
  DrilldownPayload,
  FinalVerdict,
  GeoCandidate,
  GlobalPlaceResult,
  GoogleLensEnginePreference,
  GoogleLensSearchResponse,
  GoogleLensSearchType,
  IntersectionOverlay,
  InvestigationStartResponse,
  InvestigationState,
  KeyTestRequest,
  KeyTestResponse,
  ModelConfigOverride,
  ModelsResponse,
  OverpassQueryRecord,
  PhotoProximityRelation,
  PredefinedSearchArea,
  ProvidersStatusResponse,
  ReverseImageSample,
  SearchAreaScope,
  VisualVerificationResult,
  WebSearchRecord,
} from "../types/geoint";

export interface RollbackCycleResponse {
  investigation_id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  current_cycle: number;
  is_final_locked: boolean;
  candidates: GeoCandidate[];
  verifications: VisualVerificationResult[];
  adversarial_audits?: AdversarialAuditReport[];
  web_searches: WebSearchRecord[];
  overpass_queries: OverpassQueryRecord[];
  critiques: CycleCritique[];
  reverse_image_samples: ReverseImageSample[];
  intersection_overlay: IntersectionOverlay | null;
  verdict: FinalVerdict | null;
  error_message: string | null;
}

function formatApiErrorDetail(raw: unknown, status: number): string {
  if (typeof raw === "string" && raw.trim()) {
    return raw.trim();
  }
  if (Array.isArray(raw) && raw.length > 0) {
    const parts = raw
      .map((item) => {
        if (typeof item === "string") return item;
        if (item && typeof item === "object") {
          const obj = item as { loc?: unknown[]; msg?: unknown; message?: unknown; detail?: unknown };
          const loc = Array.isArray(obj.loc)
            ? obj.loc
                .filter((seg) => seg !== "body")
                .map((seg) => String(seg))
                .join(".")
            : "";
          const msg =
            typeof obj.msg === "string"
              ? obj.msg
              : typeof obj.message === "string"
                ? obj.message
                : typeof obj.detail === "string"
                  ? obj.detail
                  : JSON.stringify(item);
          return loc ? `${loc}: ${msg}` : msg;
        }
        return String(item);
      })
      .filter(Boolean);
    if (parts.length > 0) {
      return `HTTP ${status} — ${parts.join(" | ")}`;
    }
  }
  if (raw && typeof raw === "object") {
    const obj = raw as { message?: unknown; msg?: unknown; error?: unknown };
    if (typeof obj.message === "string" && obj.message.trim()) return obj.message.trim();
    if (typeof obj.msg === "string" && obj.msg.trim()) return obj.msg.trim();
    if (typeof obj.error === "string" && obj.error.trim()) return obj.error.trim();
    try {
      return `HTTP ${status} — ${JSON.stringify(raw)}`;
    } catch {
      return `HTTP ${status}`;
    }
  }
  return `HTTP ${status}`;
}

async function handleJson<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const body = (await resp.json()) as { detail?: unknown; message?: unknown };
      if (body.detail !== undefined && body.detail !== null) {
        detail = formatApiErrorDetail(body.detail, resp.status);
      } else if (body.message !== undefined && body.message !== null) {
        detail = formatApiErrorDetail(body.message, resp.status);
      }
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export async function fetchModels(): Promise<ModelsResponse> {
  const resp = await fetch(resolveApiUrl("/api/models"));
  return handleJson<ModelsResponse>(resp);
}

export async function fetchOpenRouterModels(refresh = false): Promise<ModelsResponse> {
  const resp = await fetch(resolveApiUrl(`/api/openrouter/models?refresh=${refresh ? "true" : "false"}`));
  return handleJson<ModelsResponse>(resp);
}

export async function fetchProvidersStatus(): Promise<ProvidersStatusResponse> {
  const resp = await fetch(resolveApiUrl("/api/providers/status"));
  return handleJson<ProvidersStatusResponse>(resp);
}

export async function testApiKeys(payload: KeyTestRequest): Promise<KeyTestResponse> {
  const resp = await fetch(resolveApiUrl("/api/keys/test"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleJson<KeyTestResponse>(resp);
}

export async function searchGlobalPlaces(
  query: string,
  limit = 6,
  signal?: AbortSignal
): Promise<GlobalPlaceResult[]> {
  const params = new URLSearchParams({ q: query, limit: String(limit) });
  const resp = await fetch(resolveApiUrl(`/api/geo/search-global?${params.toString()}`), { signal });
  const data = await handleJson<{ results: GlobalPlaceResult[] }>(resp);
  return data.results ?? [];
}

export async function searchGeoAreas(
  query: string,
  scope: SearchAreaScope = "all",
  signal?: AbortSignal
): Promise<PredefinedSearchArea[]> {
  const params = new URLSearchParams({ q: query, scope, limit: "6" });
  const resp = await fetch(resolveApiUrl(`/api/geo/search-areas?${params.toString()}`), { signal });
  const data = await handleJson<{ areas: PredefinedSearchArea[] }>(resp);
  return data.areas ?? [];
}

export async function resolveGeoAreaAt(
  lat: number,
  lng: number,
  scope: "region" | "city" = "region",
  zoom = 5,
  signal?: AbortSignal
): Promise<PredefinedSearchArea | null> {
  const params = new URLSearchParams({
    lat: lat.toFixed(5),
    lng: lng.toFixed(5),
    scope,
    zoom: zoom.toFixed(2),
  });
  const resp = await fetch(resolveApiUrl(`/api/geo/area-at?${params.toString()}`), { signal });
  const data = await handleJson<{ area: PredefinedSearchArea | null }>(resp);
  return data.area ?? null;
}

export async function startInvestigation(
  file: File,
  modelConfig: ModelConfigOverride,
  extraPhotos: Array<{ file: File; proximity: PhotoProximityRelation }> = [],
  predefinedArea?: PredefinedSearchArea | null
): Promise<InvestigationStartResponse> {
  const form = new FormData();
  form.append("image", file);
  form.append("model_config", JSON.stringify(modelConfig));
  if (extraPhotos.length > 0) {
    for (const extra of extraPhotos.slice(0, 4)) {
      form.append("extra_images", extra.file);
    }
    form.append(
      "extra_proximities",
      JSON.stringify(extraPhotos.slice(0, 4).map((e) => e.proximity))
    );
  }
  if (predefinedArea) {
    form.append("predefined_area", JSON.stringify(predefinedArea));
  }

  const resp = await fetch(resolveApiUrl("/api/investigate"), {
    method: "POST",
    body: form,
  });
  return handleJson<InvestigationStartResponse>(resp);
}

export async function addExtraPhoto(
  investigationId: string,
  file: File,
  proximity: PhotoProximityRelation
): Promise<AdditionalPhotoItem> {
  const form = new FormData();
  form.append("image", file);
  form.append("proximity", proximity);
  const resp = await fetch(resolveApiUrl(`/api/investigations/${investigationId}/extra-photos`), {
    method: "POST",
    body: form,
  });
  return handleJson<AdditionalPhotoItem>(resp);
}

export async function updateExtraPhotoProximity(
  investigationId: string,
  photoId: string,
  proximity: PhotoProximityRelation
): Promise<AdditionalPhotoItem> {
  const resp = await fetch(
    resolveApiUrl(`/api/investigations/${investigationId}/extra-photos/${photoId}`),
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ proximity }),
    }
  );
  return handleJson<AdditionalPhotoItem>(resp);
}

export async function removeExtraPhoto(
  investigationId: string,
  photoId: string
): Promise<void> {
  const resp = await fetch(
    resolveApiUrl(`/api/investigations/${investigationId}/extra-photos/${photoId}`),
    { method: "DELETE" }
  );
  if (!resp.ok && resp.status !== 404) {
    throw new Error(`Failed to remove additional photo (HTTP ${resp.status})`);
  }
}

export async function cancelInvestigation(investigationId: string): Promise<void> {
  const resp = await fetch(resolveApiUrl(`/api/investigations/${investigationId}/cancel`), {
    method: "POST",
  });
  if (!resp.ok && resp.status !== 404) {
    throw new Error(`Failed to cancel investigation (HTTP ${resp.status})`);
  }
}

export async function drilldownInvestigation(
  investigationId: string,
  payload: DrilldownPayload
): Promise<InvestigationStartResponse> {
  const resp = await fetch(resolveApiUrl(`/api/investigations/${investigationId}/drilldown`), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleJson<InvestigationStartResponse>(resp);
}

export async function finalizeInvestigation(
  investigationId: string,
  candidateId?: string | null
): Promise<void> {
  const resp = await fetch(resolveApiUrl(`/api/investigations/${investigationId}/finalize`), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ candidate_id: candidateId ?? null }),
  });
  if (!resp.ok) {
    throw new Error(`Failed to lock final verdict (HTTP ${resp.status})`);
  }
}

export async function rollbackInvestigationCycle(
  investigationId: string
): Promise<RollbackCycleResponse> {
  const resp = await fetch(
    resolveApiUrl(`/api/investigations/${investigationId}/rollback-cycle`),
    { method: "POST" }
  );
  return handleJson<RollbackCycleResponse>(resp);
}

export async function runGoogleLensSearch(options: {
  image?: File | Blob | null;
  investigationId?: string | null;
  cropBbox?: [number, number, number, number] | null;
  searchType?: GoogleLensSearchType;
  engine?: GoogleLensEnginePreference;
  serpapiApiKey?: string;
  googleVisionApiKey?: string;
}): Promise<GoogleLensSearchResponse> {
  const form = new FormData();
  if (options.image) {
    const filename = options.image instanceof File ? options.image.name : "lens-crop.jpg";
    form.append("image", options.image, filename);
  }
  if (options.investigationId) {
    form.append("investigation_id", options.investigationId);
  }
  if (options.cropBbox && options.cropBbox.length === 4) {
    form.append("crop_bbox", JSON.stringify(options.cropBbox));
  }
  form.append("search_type", options.searchType ?? "all");
  form.append("engine", options.engine ?? "auto");
  if (options.serpapiApiKey?.trim()) {
    form.append("serpapi_api_key", options.serpapiApiKey.trim());
  }
  if (options.googleVisionApiKey?.trim()) {
    form.append("google_vision_api_key", options.googleVisionApiKey.trim());
  }

  const resp = await fetch(resolveApiUrl("/api/reverse-image/google-lens"), {
    method: "POST",
    body: form,
  });
  return handleJson<GoogleLensSearchResponse>(resp);
}

export async function decideReverseSample(
  investigationId: string,
  sampleId: string,
  decision: "pending" | "confirmed" | "rejected"
): Promise<ReverseImageSample> {
  const resp = await fetch(
    resolveApiUrl(`/api/investigations/${investigationId}/reverse-samples/${sampleId}`),
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision }),
    }
  );
  return handleJson<ReverseImageSample>(resp);
}

export async function fetchInvestigationState(
  investigationId: string
): Promise<InvestigationState> {
  const resp = await fetch(resolveApiUrl(`/api/investigations/${investigationId}`));
  return handleJson<InvestigationState>(resp);
}

export function getExportUrl(investigationId: string, format: "markdown" | "json"): string {
  return resolveApiUrl(`/api/investigations/${investigationId}/export?format=${format}`);
}
