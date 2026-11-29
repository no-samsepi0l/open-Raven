import { resolveApiUrl } from "../config";
import type {
  CycleCritique,
  DrilldownPayload,
  FinalVerdict,
  GeoCandidate,
  IntersectionOverlay,
  InvestigationStartResponse,
  ModelConfigOverride,
  ModelsResponse,
  OverpassQueryRecord,
  ProvidersStatusResponse,
  ReverseImageSample,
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
  web_searches: WebSearchRecord[];
  overpass_queries: OverpassQueryRecord[];
  critiques: CycleCritique[];
  reverse_image_samples: ReverseImageSample[];
  intersection_overlay: IntersectionOverlay | null;
  verdict: FinalVerdict | null;
  error_message: string | null;
}

async function handleJson<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const body = (await resp.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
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

export async function fetchProvidersStatus(): Promise<ProvidersStatusResponse> {
  const resp = await fetch(resolveApiUrl("/api/providers/status"));
  return handleJson<ProvidersStatusResponse>(resp);
}

export async function startInvestigation(
  file: File,
  modelConfig: ModelConfigOverride
): Promise<InvestigationStartResponse> {
  const form = new FormData();
  form.append("image", file);
  form.append("model_config", JSON.stringify(modelConfig));

  const resp = await fetch(resolveApiUrl("/api/investigate"), {
    method: "POST",
    body: form,
  });
  return handleJson<InvestigationStartResponse>(resp);
}

export async function cancelInvestigation(investigationId: string): Promise<void> {
  const resp = await fetch(resolveApiUrl(`/api/investigations/${investigationId}/cancel`), {
    method: "POST",
  });
  if (!resp.ok && resp.status !== 404) {
    throw new Error(`Échec d'annulation (HTTP ${resp.status})`);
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
    throw new Error(`Échec de validation finale (HTTP ${resp.status})`);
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

export function getExportUrl(investigationId: string, format: "markdown" | "json"): string {
  return resolveApiUrl(`/api/investigations/${investigationId}/export?format=${format}`);
}
