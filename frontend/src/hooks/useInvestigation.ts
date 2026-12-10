import { useCallback, useEffect, useRef, useState } from "react";
import { resolveApiUrl } from "../config";
import {
  addExtraPhoto,
  cancelInvestigation,
  decideReverseSample,
  drilldownInvestigation,
  fetchInvestigationState,
  finalizeInvestigation,
  removeExtraPhoto,
  rollbackInvestigationCycle,
  startInvestigation,
  updateExtraPhotoProximity,
} from "../services/api";
import type {
  AdditionalPhotoItem,
  AdversarialAuditReport,
  CausalSceneReconstruction,
  ClueConvergenceZone,
  CycleCritique,
  DrilldownPayload,
  ExifMetadata,
  FinalVerdict,
  GeoCandidate,
  GeoZone,
  IntersectionOverlay,
  InvestigationState,
  InvestigationStatus,
  ModelConfigOverride,
  NeuralGeoCluster,
  OverpassQueryRecord,
  PhotoProximityRelation,
  PredefinedSearchArea,
  ReverseImageSample,
  SSEEvent,
  SSEEventType,
  VisualClue,
  VisualVerificationResult,
  WebSearchRecord,
} from "../types/geoint";

interface StagedExtraPhoto {
  localId: string;
  file: File;
  previewUrl: string;
  proximity: PhotoProximityRelation;
}

export interface ActiveInvestigation {
  investigationId: string | null;
  status: InvestigationStatus;
  isFinalLocked: boolean;
  excludedCount: number;
  filename: string | null;
  imageUrl: string | null;
  additionalPhotos: AdditionalPhotoItem[];
  activeModel: string | null;
  activeAgent: string | null;
  activeStep: string | null;
  currentCycle: number;
  startedAtMs: number | null;
  timeBudgetSeconds: number | null;
  exif: ExifMetadata | null;
  clues: VisualClue[];
  bboxReady: boolean;
  causalScene: CausalSceneReconstruction | null;
  neuralGeoClusters: NeuralGeoCluster[];
  convergenceSummary: ClueConvergenceZone | null;
  intersectionOverlay: IntersectionOverlay | null;
  zoneHistory: GeoZone[];
  candidates: GeoCandidate[];
  verifications: VisualVerificationResult[];
  adversarialAudits: AdversarialAuditReport[];
  reverseSamples: ReverseImageSample[];
  webSearches: WebSearchRecord[];
  overpassQueries: OverpassQueryRecord[];
  critiques: CycleCritique[];
  verdict: FinalVerdict | null;
  feedEvents: SSEEvent[];
  errorMessage: string | null;
}

const INITIAL_STATE: ActiveInvestigation = {
  investigationId: null,
  status: "idle",
  isFinalLocked: false,
  excludedCount: 0,
  filename: null,
  imageUrl: null,
  additionalPhotos: [],
  activeModel: null,
  activeAgent: null,
  activeStep: null,
  currentCycle: 1,
  startedAtMs: null,
  timeBudgetSeconds: null,
  exif: null,
  clues: [],
  bboxReady: false,
  causalScene: null,
  neuralGeoClusters: [],
  convergenceSummary: null,
  intersectionOverlay: null,
  zoneHistory: [],
  candidates: [],
  verifications: [],
  adversarialAudits: [],
  reverseSamples: [],
  webSearches: [],
  overpassQueries: [],
  critiques: [],
  verdict: null,
  feedEvents: [],
  errorMessage: null,
};

const SUBSCRIBED_EVENTS: SSEEventType[] = [
  "agent_started",
  "model_switched",
  "exif_extracted",
  "clue_detected",
  "bbox_ready",
  "web_search",
  "reverse_samples_ready",
  "overpass_query",
  "intersection_ready",
  "map_zone_updated",
  "candidate_verified",
  "adversarial_audit",
  "cycle_refined",
  "final_report",
  "cancelled",
  "error",
];

function extractAuditReport(payload: Record<string, unknown>): AdversarialAuditReport | null {
  const candidate =
    typeof payload.overall_verdict === "string"
      ? payload
      : typeof payload.audit === "object" && payload.audit !== null
        ? (payload.audit as Record<string, unknown>)
        : typeof payload.report === "object" && payload.report !== null
          ? (payload.report as Record<string, unknown>)
          : null;
  if (!candidate || typeof candidate.overall_verdict !== "string") return null;
  return candidate as unknown as AdversarialAuditReport;
}

function upsertAuditByCycle(
  prev: AdversarialAuditReport[],
  report: AdversarialAuditReport
): AdversarialAuditReport[] {
  return [...prev.filter((a) => a.cycle !== report.cycle), report].sort(
    (a, b) => a.cycle - b.cycle
  );
}

function mergeHydratedFields(
  prev: ActiveInvestigation,
  snap: Partial<InvestigationState>
): Partial<ActiveInvestigation> {
  const report = snap.forensic_report;
  const causalScene = report?.causal_scene ?? prev.causalScene;
  const neuralGeoClusters =
    Array.isArray(report?.neural_geo_clusters) && report.neural_geo_clusters.length > 0
      ? report.neural_geo_clusters
      : prev.neuralGeoClusters;
  const convergenceSummary =
    Array.isArray(report?.convergence_zones) && report.convergence_zones.length > 0
      ? report.convergence_zones[0]
      : prev.convergenceSummary;
  const adversarialAudits =
    Array.isArray(snap.adversarial_audits) && snap.adversarial_audits.length > 0
      ? snap.adversarial_audits
      : prev.adversarialAudits;

  return {
    causalScene,
    neuralGeoClusters,
    convergenceSummary,
    adversarialAudits,
  };
}

export function useInvestigation() {
  const [state, setState] = useState<ActiveInvestigation>(INITIAL_STATE);
  const [pendingFile, setPendingFile] = useState<File | null>(null);
  const [specificSearchMode, setSpecificSearchMode] = useState<boolean>(false);
  const [predefinedArea, setPredefinedArea] = useState<PredefinedSearchArea | null>(null);
  const [selectedClueId, setSelectedClueId] = useState<string | null>(null);
  const [selectedCandidateId, setSelectedCandidateId] = useState<string | null>(null);

  const eventSourceRef = useRef<EventSource | null>(null);
  const blobUrlRef = useRef<string | null>(null);
  const lastFileRef = useRef<File | null>(null);
  const stagedExtrasRef = useRef<StagedExtraPhoto[]>([]);
  const lastEventIdRef = useRef<number>(0);
  const activeInvIdRef = useRef<string | null>(null);

  useEffect(() => {
    activeInvIdRef.current = state.investigationId;
  }, [state.investigationId]);

  const hydrateFromServer = useCallback((invId: string) => {
    void fetchInvestigationState(invId)
      .then((snap) => {
        setState((prev) => {
          if (prev.investigationId !== invId) return prev;
          return {
            ...prev,
            ...mergeHydratedFields(prev, snap),
          };
        });
      })
      .catch(() => {
        // ignore transient hydration error
      });
  }, []);

  const revokeStagedExtras = useCallback(() => {
    for (const ex of stagedExtrasRef.current) {
      URL.revokeObjectURL(ex.previewUrl);
    }
    stagedExtrasRef.current = [];
  }, []);

  const closeStream = useCallback(() => {
    if (eventSourceRef.current) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      closeStream();
      if (blobUrlRef.current) {
        URL.revokeObjectURL(blobUrlRef.current);
      }
      revokeStagedExtras();
    };
  }, [closeStream, revokeStagedExtras]);

  // Step 1: Drop a photo or stack (1..5 images) -> preview + time budget / area selection for Cycle 1
  const stageFilesForCycle1 = useCallback(
    (files: File[], defaultProximity: PhotoProximityRelation = "exact_spot") => {
      if (files.length === 0) return;
      const primary = files[0];
      const extras = files.slice(1, 5);

      closeStream();
      setSelectedClueId(null);
      setSelectedCandidateId(null);
      lastEventIdRef.current = 0;

      if (blobUrlRef.current) {
        URL.revokeObjectURL(blobUrlRef.current);
      }
      revokeStagedExtras();
      const localPreviewUrl = URL.createObjectURL(primary);
      blobUrlRef.current = localPreviewUrl;
      lastFileRef.current = primary;

      const stagedList: StagedExtraPhoto[] = extras.map((exFile, idx) => ({
        localId: `staged_${Date.now()}_${idx}_${Math.random().toString(36).slice(2, 5)}`,
        file: exFile,
        previewUrl: URL.createObjectURL(exFile),
        proximity: defaultProximity,
      }));
      stagedExtrasRef.current = stagedList;

      setPendingFile(primary);
      setState({
        ...INITIAL_STATE,
        status: "idle",
        filename: primary.name,
        imageUrl: localPreviewUrl,
        additionalPhotos: stagedList.map((s) => ({
          id: s.localId,
          filename: s.file.name,
          image_url: s.previewUrl,
          proximity: s.proximity,
        })),
      });
    },
    [closeStream, revokeStagedExtras]
  );

  // Add / update / remove additional photos (before Cycle 1 OR between cycles)
  const addAdditionalPhoto = useCallback(
    async (file: File, proximity: PhotoProximityRelation) => {
      const invId = state.investigationId;
      if (!invId) {
        if (stagedExtrasRef.current.length >= 4) return;
        const localId = `staged_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
        const previewUrl = URL.createObjectURL(file);
        const staged: StagedExtraPhoto = { localId, file, previewUrl, proximity };
        stagedExtrasRef.current = [...stagedExtrasRef.current, staged];
        setState((prev) => ({
          ...prev,
          additionalPhotos: [
            ...prev.additionalPhotos,
            { id: localId, filename: file.name, image_url: previewUrl, proximity },
          ],
        }));
        return;
      }

      try {
        const saved = await addExtraPhoto(invId, file, proximity);
        const resolved: AdditionalPhotoItem = {
          ...saved,
          image_url: resolveApiUrl(saved.image_url),
        };
        setState((prev) => ({
          ...prev,
          additionalPhotos: [...prev.additionalPhotos, resolved],
        }));
      } catch (err) {
        const message = err instanceof Error ? err.message : "Unable to add additional photo.";
        setState((prev) => ({ ...prev, errorMessage: message }));
      }
    },
    [state.investigationId]
  );

  const setAdditionalPhotoProximity = useCallback(
    async (photoId: string, proximity: PhotoProximityRelation) => {
      const invId = state.investigationId;
      stagedExtrasRef.current = stagedExtrasRef.current.map((e) =>
        e.localId === photoId ? { ...e, proximity } : e
      );
      setState((prev) => ({
        ...prev,
        additionalPhotos: prev.additionalPhotos.map((p) =>
          p.id === photoId ? { ...p, proximity } : p
        ),
      }));
      if (!invId || photoId.startsWith("staged_")) return;
      try {
        await updateExtraPhotoProximity(invId, photoId, proximity);
      } catch {
        // keep optimistic update
      }
    },
    [state.investigationId]
  );

  const deleteAdditionalPhoto = useCallback(
    async (photoId: string) => {
      const invId = state.investigationId;
      const foundStaged = stagedExtrasRef.current.find((e) => e.localId === photoId);
      if (foundStaged) {
        URL.revokeObjectURL(foundStaged.previewUrl);
        stagedExtrasRef.current = stagedExtrasRef.current.filter((e) => e.localId !== photoId);
      }
      setState((prev) => ({
        ...prev,
        additionalPhotos: prev.additionalPhotos.filter((p) => p.id !== photoId),
      }));
      if (!invId || photoId.startsWith("staged_")) return;
      try {
        await removeExtraPhoto(invId, photoId);
      } catch {
        // ignore
      }
    },
    [state.investigationId]
  );

  const handleIncomingEvent = useCallback(
    (event: SSEEvent) => {
      if (event.event_id > 0) {
        lastEventIdRef.current = Math.max(lastEventIdRef.current, event.event_id);
      }
      setState((prev) => {
        if (event.event_id > 0 && prev.feedEvents.some((e) => e.event_id === event.event_id)) {
          return prev;
        }

        const next: ActiveInvestigation = {
          ...prev,
          currentCycle: event.cycle > 0 ? event.cycle : prev.currentCycle,
          feedEvents: event.type === "heartbeat" ? prev.feedEvents : [...prev.feedEvents, event],
        };

        switch (event.type) {
          case "agent_started": {
            next.status = "running";
            next.activeAgent = event.agent;
            next.activeStep = (event.payload.step as string) || null;
            const model = event.payload.model as string | undefined;
            if (model) next.activeModel = model;
            const clusters = (event.payload.neural_geo_clusters ?? event.payload.clusters) as
              | NeuralGeoCluster[]
              | undefined;
            if (Array.isArray(clusters) && clusters.length > 0) {
              next.neuralGeoClusters = clusters;
            }
            break;
          }
          case "model_switched": {
            const toModel = event.payload.to_model as string | undefined;
            if (toModel) next.activeModel = toModel;
            break;
          }
          case "exif_extracted": {
            next.exif = event.payload as unknown as ExifMetadata;
            break;
          }
          case "clue_detected": {
            const clue = event.payload as unknown as VisualClue;
            if (!next.clues.some((c) => c.id === clue.id)) {
              next.clues = [...prev.clues, clue];
            }
            break;
          }
          case "bbox_ready": {
            next.bboxReady = true;
            const clues = event.payload.clues as VisualClue[] | undefined;
            if (Array.isArray(clues) && clues.length > 0) {
              const byId = new Map(prev.clues.map((c) => [c.id, c]));
              for (const c of clues) byId.set(c.id, c);
              next.clues = Array.from(byId.values());
            }
            const causalScene = event.payload.causal_scene as
              | CausalSceneReconstruction
              | null
              | undefined;
            if (causalScene) {
              next.causalScene = causalScene;
            }
            const neuralClusters = event.payload.neural_geo_clusters as
              | NeuralGeoCluster[]
              | undefined;
            if (Array.isArray(neuralClusters) && neuralClusters.length > 0) {
              next.neuralGeoClusters = neuralClusters;
            }
            break;
          }
          case "web_search": {
            const rec = event.payload as unknown as WebSearchRecord;
            next.webSearches = [...prev.webSearches, rec];
            break;
          }
          case "reverse_samples_ready": {
            const samples = event.payload.samples as ReverseImageSample[] | undefined;
            if (Array.isArray(samples)) {
              next.reverseSamples = samples;
            }
            break;
          }
          case "overpass_query": {
            const ovp = event.payload as unknown as OverpassQueryRecord;
            next.overpassQueries = [...prev.overpassQueries, ovp];
            break;
          }
          case "intersection_ready": {
            next.intersectionOverlay = event.payload as unknown as IntersectionOverlay;
            break;
          }
          case "map_zone_updated": {
            const zone = event.payload.zone as GeoZone | undefined;
            const convergence = event.payload.convergence as ClueConvergenceZone | undefined;
            const cands = event.payload.candidates as GeoCandidate[] | undefined;
            if (convergence) {
              next.convergenceSummary = convergence;
            }
            if (zone) {
              const enrichedZone: GeoZone = convergence ? { ...zone, convergence } : zone;
              next.zoneHistory = [...prev.zoneHistory, enrichedZone];
            }
            if (Array.isArray(cands) && cands.length > 0) {
              const map = new Map(prev.candidates.map((c) => [c.id, c]));
              for (const c of cands) map.set(c.id, c);
              next.candidates = Array.from(map.values());
            }
            break;
          }
          case "candidate_verified": {
            const verif = event.payload as unknown as VisualVerificationResult;
            next.verifications = [
              ...prev.verifications.filter((v) => v.candidate_id !== verif.candidate_id),
              verif,
            ];
            break;
          }
          case "adversarial_audit": {
            const audit = extractAuditReport(event.payload);
            if (audit) {
              next.adversarialAudits = upsertAuditByCycle(prev.adversarialAudits, audit);
            }
            break;
          }
          case "cycle_refined": {
            const crit = event.payload as unknown as CycleCritique;
            next.critiques = [...prev.critiques, crit];
            break;
          }
          case "final_report": {
            const verdict = event.payload.verdict as FinalVerdict | undefined;
            if (verdict) {
              next.verdict = verdict;
              // Select the top candidate from the cycle that just finished to zoom into it
              const maxC = Math.max(0, ...next.candidates.map((c) => c.cycle));
              const firstOfCycle = next.candidates
                .filter((c) => c.cycle === maxC)
                .sort((a, b) => a.rank - b.rank)[0];
              setSelectedCandidateId(firstOfCycle?.id ?? verdict.best_candidate_id ?? null);
            }
            next.status = "completed";
            next.activeAgent = null;
            next.activeStep = null;
            closeStream();
            break;
          }
          case "cancelled": {
            next.status = "cancelled";
            next.activeAgent = null;
            next.activeStep = null;
            const rawReason = event.payload.reason;
            next.errorMessage =
              typeof rawReason === "string" && rawReason.trim()
                ? rawReason
                : rawReason
                  ? JSON.stringify(rawReason)
                  : "Cycle interrupted.";
            closeStream();
            break;
          }
          case "error": {
            next.status = "failed";
            next.activeAgent = null;
            next.activeStep = null;
            const rawMsg = event.payload.message;
            next.errorMessage =
              typeof rawMsg === "string" && rawMsg.trim()
                ? rawMsg
                : rawMsg
                  ? JSON.stringify(rawMsg)
                  : "Unknown pipeline error.";
            closeStream();
            break;
          }
          default:
            break;
        }
        return next;
      });
      if (event.type === "final_report" && activeInvIdRef.current) {
        hydrateFromServer(activeInvIdRef.current);
      }
    },
    [closeStream, hydrateFromServer]
  );

  const openStream = useCallback(
    (streamUrl: string, fromEventId = 0, invIdForFallback?: string) => {
      closeStream();
      if (invIdForFallback) {
        activeInvIdRef.current = invIdForFallback;
      }
      const sep = streamUrl.includes("?") ? "&" : "?";
      const fullUrl =
        fromEventId > 0 ? resolveApiUrl(`${streamUrl}${sep}last_event_id=${fromEventId}`) : resolveApiUrl(streamUrl);
      const es = new EventSource(fullUrl);
      eventSourceRef.current = es;

      for (const eventName of SUBSCRIBED_EVENTS) {
        es.addEventListener(eventName, (raw) => {
          try {
            const parsed = JSON.parse((raw as MessageEvent<string>).data) as SSEEvent;
            handleIncomingEvent(parsed);
          } catch {
            // ignore malformed chunk
          }
        });
      }

      es.onerror = () => {
        setState((prev) => {
          if (prev.status === "completed" || prev.status === "cancelled" || prev.status === "failed") {
            es.close();
            return prev;
          }
          return prev;
        });
        const targetId = invIdForFallback;
        if (targetId) {
          window.setTimeout(() => {
            void fetchInvestigationState(targetId)
              .then((snap) => {
                if (!snap) return;
                const st = snap.status as InvestigationStatus | undefined;
                if (st === "completed" || st === "failed" || st === "cancelled") {
                  closeStream();
                  setState((prev) => {
                    if (prev.investigationId !== targetId) return prev;
                    const hydrated = mergeHydratedFields(prev, snap);
                    if (prev.status === st) {
                      return { ...prev, ...hydrated };
                    }
                    const snapCandidates = snap.candidates ?? prev.candidates;
                    const snapVerifications = snap.verifications ?? prev.verifications;
                    const snapCritiques = snap.critiques ?? prev.critiques;
                    const snapVerdict = snap.verdict ?? prev.verdict;
                    return {
                      ...prev,
                      ...hydrated,
                      status: st,
                      activeAgent: null,
                      activeStep: null,
                      candidates: snapCandidates,
                      verifications: snapVerifications,
                      critiques: snapCritiques,
                      verdict: snapVerdict,
                      errorMessage:
                        snap.error_message ??
                        (st === "failed" ? "Pipeline error during cycle." : prev.errorMessage),
                    };
                  });
                }
              })
              .catch(() => {
                // ignore transient network check error
              });
          }, 1500);
        }
      };
    },
    [closeStream, handleIncomingEvent]
  );

  // Step 2: Launch Cycle 1 after choosing the time budget
  const launchCycle1 = useCallback(
    async (modelConfig: ModelConfigOverride) => {
      const file = pendingFile ?? lastFileRef.current;
      if (!file) return;
      setPendingFile(null);
      closeStream();

      const singleCycleConfig: ModelConfigOverride = {
        ...modelConfig,
        max_cycles: 1,
      };

      const activeArea = specificSearchMode ? predefinedArea : null;
      setState((prev) => ({
        ...INITIAL_STATE,
        filename: prev.filename ?? file.name,
        imageUrl: blobUrlRef.current ?? prev.imageUrl,
        additionalPhotos: prev.additionalPhotos,
        status: "queued",
        currentCycle: activeArea ? 2 : 1,
        isFinalLocked: false,
        activeModel: singleCycleConfig.reasoning_model ?? null,
        activeAgent: "ForensicExtractorAgent",
        activeStep: activeArea
          ? `Cycle 2 · Targeting within ${activeArea.short_name}...`
          : "EXIF normalization & HD OCR zoom preparation...",
        startedAtMs: Date.now(),
        timeBudgetSeconds: singleCycleConfig.time_budget_seconds ?? null,
        errorMessage: null,
      }));

      try {
        const extraPayload = stagedExtrasRef.current.map((e) => ({
          file: e.file,
          proximity: e.proximity,
        }));
        const res = await startInvestigation(file, singleCycleConfig, extraPayload, activeArea);
        const transposedImageUrl = resolveApiUrl(res.image_url);

        // Sync real server IDs for additional photos if present
        let serverExtras: AdditionalPhotoItem[] | null = null;
        if (extraPayload.length > 0) {
          try {
            const snapResp = await fetch(resolveApiUrl(`/api/investigations/${res.investigation_id}`));
            if (snapResp.ok) {
              const snap = (await snapResp.json()) as { additional_photos?: AdditionalPhotoItem[] };
              if (Array.isArray(snap.additional_photos)) {
                serverExtras = snap.additional_photos.map((p) => ({
                  ...p,
                  image_url: resolveApiUrl(p.image_url),
                }));
                revokeStagedExtras();
              }
            }
          } catch {
            // keep local preview
          }
        }

        setState((prev) => ({
          ...prev,
          investigationId: res.investigation_id,
          status: "running",
          imageUrl: transposedImageUrl,
          additionalPhotos: serverExtras ?? prev.additionalPhotos,
          activeModel: res.resolved_config.reasoning_model,
          timeBudgetSeconds: res.resolved_config.time_budget_seconds ?? null,
        }));

        openStream(res.stream_url, 0, res.investigation_id);
      } catch (err) {
        const message = err instanceof Error ? err.message : "Failed to connect to backend.";
        setState((prev) => ({
          ...prev,
          status: "failed",
          activeAgent: null,
          activeStep: null,
          errorMessage: message,
        }));
      }
    },
    [closeStream, openStream, pendingFile, predefinedArea, revokeStagedExtras, specificSearchMode]
  );

  // Step 3: Continue to the next cycle in the area OR retry the cycle excluding false positives
  const runNextCycle = useCallback(
    async (payload: DrilldownPayload) => {
      const invId = state.investigationId;
      if (!invId) return;

      closeStream();
      const isRetry = payload.mode === "retry_exclude";
      setState((prev) => ({
        ...prev,
        status: "running",
        isFinalLocked: false,
        excludedCount: isRetry ? prev.excludedCount + 3 : prev.excludedCount,
        activeAgent: "GeoHypothesizerAgent",
        activeStep: isRetry
          ? "Excluding false positives & running a new search..."
          : `Next cycle → Refining within ${payload.focus_label || "selected area"}`,
        startedAtMs: Date.now(),
        timeBudgetSeconds: payload.time_budget_seconds,
        errorMessage: null,
      }));

      try {
        const res = await drilldownInvestigation(invId, payload);
        openStream(res.stream_url, lastEventIdRef.current, invId);
      } catch (err) {
        const message = err instanceof Error ? err.message : "Failed to start next cycle.";
        setState((prev) => ({
          ...prev,
          status: "failed",
          activeAgent: null,
          activeStep: null,
          errorMessage: message,
        }));
      }
    },
    [closeStream, openStream, state.investigationId]
  );

  // Step 4: Lock as Final Result -> uncertainty radius disappears
  const lockFinalResult = useCallback(
    async (candidateId?: string | null) => {
      const invId = state.investigationId;
      const chosenId = candidateId ?? selectedCandidateId;
      if (invId) {
        try {
          await finalizeInvestigation(invId, chosenId);
        } catch {
          // ignore network hiccup, still lock UI
        }
      }
      setState((prev) => {
        const chosen = chosenId ? prev.candidates.find((c) => c.id === chosenId) : null;
        const updatedVerdict: FinalVerdict | null =
          prev.verdict && chosen
            ? {
                ...prev.verdict,
                lat: chosen.lat,
                lng: chosen.lng,
                estimated_error_m: chosen.uncertainty_radius_m,
                location_label: chosen.name,
                country: chosen.country,
                city: chosen.city,
                address_or_street: chosen.street_hint,
                best_candidate_id: chosen.id,
              }
            : prev.verdict;
        return {
          ...prev,
          isFinalLocked: true,
          verdict: updatedVerdict,
        };
      });
    },
    [selectedCandidateId, state.investigationId]
  );

  const cancel = useCallback(async () => {
    if (pendingFile) {
      setPendingFile(null);
      revokeStagedExtras();
      setState(INITIAL_STATE);
      return;
    }
    const invId = state.investigationId;
    if (!invId) return;
    try {
      await cancelInvestigation(invId);
    } finally {
      closeStream();
      setState((prev) => ({
        ...prev,
        status: "cancelled",
        activeAgent: null,
        activeStep: null,
        errorMessage: "Cycle cancelled by user.",
      }));
    }
  }, [closeStream, pendingFile, revokeStagedExtras, state.investigationId]);

  const retryCycle = useCallback(
    async (override: ModelConfigOverride) => {
      // If forensic extraction and at least one candidate already exist, retry via drilldown on the active session
      if (state.investigationId && state.clues.length > 0 && state.candidates.length > 0) {
        const latestCycle = Math.max(...state.candidates.map((c) => c.cycle));
        const latestCands = state.candidates
          .filter((c) => c.cycle === latestCycle)
          .sort((a, b) => a.rank - b.rank);
        const topCand = latestCands[0] ?? state.candidates[0];
        const safeRad = Number.isFinite(topCand.uncertainty_radius_m)
          ? topCand.uncertainty_radius_m
          : 12000;
        const targetStage: "district" | "street" =
          latestCycle <= 1 && safeRad > 3500 ? "district" : "street";
        const clampedRad =
          targetStage === "district"
            ? Math.max(4000, Math.min(180000, safeRad))
            : Math.max(500, Math.min(6000, safeRad));
        await runNextCycle({
          mode: "continue_zone",
          target_stage: targetStage,
          focus_label: (topCand.name || "Target zone").slice(0, 190),
          focus_lat: topCand.lat,
          focus_lng: topCand.lng,
          focus_radius_m: clampedRad,
          thinking_level: override.thinking_level ?? "medium",
          time_budget_seconds: override.time_budget_seconds ?? null,
          model_config_override: override,
        });
        return;
      }
      await launchCycle1(override);
    },
    [launchCycle1, runNextCycle, state.candidates, state.clues.length, state.investigationId]
  );

  const dismissWorkflowError = useCallback(() => {
    setState((prev) => {
      // If a previous cycle already succeeded, restore its result card instead of clearing everything
      if (prev.candidates.length > 0 || prev.verdict !== null) {
        return {
          ...prev,
          status: "completed",
          errorMessage: null,
          activeAgent: null,
          activeStep: null,
        };
      }
      if (lastFileRef.current) {
        setPendingFile(lastFileRef.current);
        return {
          ...INITIAL_STATE,
          status: "idle",
          filename: prev.filename ?? lastFileRef.current.name,
          imageUrl: blobUrlRef.current ?? prev.imageUrl,
          additionalPhotos: prev.additionalPhotos,
        };
      }
      return INITIAL_STATE;
    });
  }, []);

  const stepBackCycle = useCallback(async () => {
    const invId = state.investigationId;
    const minCycle = specificSearchMode && predefinedArea ? 2 : 1;
    if (!invId || state.currentCycle <= minCycle) return;
    closeStream();
    try {
      const rolled = await rollbackInvestigationCycle(invId);
      const restoredCycle = rolled.current_cycle;
      const topRestored = rolled.candidates
        .filter((c) => c.cycle === restoredCycle)
        .sort((a, b) => a.rank - b.rank)[0];

      setState((prev) => ({
        ...prev,
        status: "completed",
        currentCycle: restoredCycle,
        isFinalLocked: false,
        activeAgent: null,
        activeStep: null,
        errorMessage: null,
        candidates: rolled.candidates,
        verifications: rolled.verifications,
        adversarialAudits:
          rolled.adversarial_audits ??
          prev.adversarialAudits.filter((a) => a.cycle <= restoredCycle),
        webSearches: rolled.web_searches,
        overpassQueries: rolled.overpass_queries,
        critiques: rolled.critiques,
        reverseSamples: rolled.reverse_image_samples,
        intersectionOverlay: rolled.intersection_overlay ?? null,
        verdict: rolled.verdict,
      }));
      setSelectedCandidateId(topRestored?.id ?? null);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Unable to roll back to previous cycle.";
      setState((prev) => ({ ...prev, errorMessage: message }));
    }
  }, [closeStream, predefinedArea, specificSearchMode, state.currentCycle, state.investigationId]);

  const mergeReverseSamples = useCallback((incoming: ReverseImageSample[]) => {
    if (!incoming || incoming.length === 0) return;
    setState((prev) => {
      const byUrl = new Map(prev.reverseSamples.map((s) => [s.page_url, s]));
      const merged = [...prev.reverseSamples];
      for (const sample of incoming) {
        if (!byUrl.has(sample.page_url)) {
          merged.push(sample);
          byUrl.set(sample.page_url, sample);
        }
      }
      return { ...prev, reverseSamples: merged.slice(0, 15) };
    });
  }, []);

  const setReverseSampleDecision = useCallback(
    async (sampleId: string, decision: "pending" | "confirmed" | "rejected") => {
      const invId = state.investigationId;
      setState((prev) => ({
        ...prev,
        reverseSamples: prev.reverseSamples.map((s) =>
          s.id === sampleId ? { ...s, user_decision: decision } : s
        ),
      }));
      if (!invId) return;
      try {
        const updated = await decideReverseSample(invId, sampleId, decision);
        setState((prev) => {
          const exists = prev.reverseSamples.some((s) => s.id === sampleId);
          return {
            ...prev,
            reverseSamples: exists
              ? prev.reverseSamples.map((s) => (s.id === sampleId ? updated : s))
              : [updated, ...prev.reverseSamples],
          };
        });
      } catch {
        // keep optimistic UI decision
      }
    },
    [state.investigationId]
  );

  return {
    state,
    pendingFile,
    specificSearchMode,
    setSpecificSearchMode,
    predefinedArea,
    setPredefinedArea,
    stageFilesForCycle1,
    addAdditionalPhoto,
    setAdditionalPhotoProximity,
    deleteAdditionalPhoto,
    launchCycle1,
    runNextCycle,
    stepBackCycle,
    retryCycle,
    dismissWorkflowError,
    mergeReverseSamples,
    setReverseSampleDecision,
    lockFinalResult,
    cancel,
    selectedClueId,
    setSelectedClueId,
    selectedCandidateId,
    setSelectedCandidateId,
  };
}
