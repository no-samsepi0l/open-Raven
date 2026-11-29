import { useCallback, useEffect, useRef, useState } from "react";
import { resolveApiUrl } from "../config";
import {
  cancelInvestigation,
  decideReverseSample,
  drilldownInvestigation,
  finalizeInvestigation,
  rollbackInvestigationCycle,
  startInvestigation,
} from "../services/api";
import type {
  CycleCritique,
  DrilldownPayload,
  ExifMetadata,
  FinalVerdict,
  GeoCandidate,
  GeoZone,
  IntersectionOverlay,
  InvestigationStatus,
  ModelConfigOverride,
  OverpassQueryRecord,
  ReverseImageSample,
  SSEEvent,
  SSEEventType,
  VisualClue,
  VisualVerificationResult,
  WebSearchRecord,
} from "../types/geoint";

export interface ActiveInvestigation {
  investigationId: string | null;
  status: InvestigationStatus;
  isFinalLocked: boolean;
  excludedCount: number;
  filename: string | null;
  imageUrl: string | null;
  activeModel: string | null;
  activeAgent: string | null;
  activeStep: string | null;
  currentCycle: number;
  startedAtMs: number | null;
  timeBudgetSeconds: number | null;
  exif: ExifMetadata | null;
  clues: VisualClue[];
  bboxReady: boolean;
  intersectionOverlay: IntersectionOverlay | null;
  zoneHistory: GeoZone[];
  candidates: GeoCandidate[];
  verifications: VisualVerificationResult[];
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
  activeModel: null,
  activeAgent: null,
  activeStep: null,
  currentCycle: 1,
  startedAtMs: null,
  timeBudgetSeconds: null,
  exif: null,
  clues: [],
  bboxReady: false,
  intersectionOverlay: null,
  zoneHistory: [],
  candidates: [],
  verifications: [],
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
  "cycle_refined",
  "final_report",
  "cancelled",
  "error",
];

export function useInvestigation() {
  const [state, setState] = useState<ActiveInvestigation>(INITIAL_STATE);
  const [pendingFile, setPendingFile] = useState<File | null>(null);
  const [selectedClueId, setSelectedClueId] = useState<string | null>(null);
  const [selectedCandidateId, setSelectedCandidateId] = useState<string | null>(null);

  const eventSourceRef = useRef<EventSource | null>(null);
  const blobUrlRef = useRef<string | null>(null);
  const lastFileRef = useRef<File | null>(null);
  const lastEventIdRef = useRef<number>(0);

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
    };
  }, [closeStream]);

  // Étape 1 : Dépôt de la photo -> affiche l'aperçu et ouvre le choix du temps imparti pour le Cycle 1
  const stageFileForCycle1 = useCallback(
    (file: File) => {
      closeStream();
      setSelectedClueId(null);
      setSelectedCandidateId(null);
      lastEventIdRef.current = 0;

      if (blobUrlRef.current) {
        URL.revokeObjectURL(blobUrlRef.current);
      }
      const localPreviewUrl = URL.createObjectURL(file);
      blobUrlRef.current = localPreviewUrl;
      lastFileRef.current = file;

      setPendingFile(file);
      setState({
        ...INITIAL_STATE,
        status: "idle",
        filename: file.name,
        imageUrl: localPreviewUrl,
      });
    },
    [closeStream]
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
            const cands = event.payload.candidates as GeoCandidate[] | undefined;
            if (zone) next.zoneHistory = [...prev.zoneHistory, zone];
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
          case "cycle_refined": {
            const crit = event.payload as unknown as CycleCritique;
            next.critiques = [...prev.critiques, crit];
            break;
          }
          case "final_report": {
            const verdict = event.payload.verdict as FinalVerdict | undefined;
            if (verdict) {
              next.verdict = verdict;
              // Sélectionne le 1er candidat du cycle qui vient de se terminer pour zoomer dessus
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
            next.errorMessage = (event.payload.reason as string) || "Cycle interrompu.";
            closeStream();
            break;
          }
          case "error": {
            next.status = "failed";
            next.activeAgent = null;
            next.activeStep = null;
            next.errorMessage = (event.payload.message as string) || "Erreur inconnue du pipeline.";
            closeStream();
            break;
          }
          default:
            break;
        }
        return next;
      });
    },
    [closeStream]
  );

  const openStream = useCallback(
    (streamUrl: string, fromEventId = 0, invIdForFallback?: string) => {
      closeStream();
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
            void fetch(resolveApiUrl(`/api/investigations/${targetId}`))
              .then((r) => (r.ok ? r.json() : null))
              .then((snap: Record<string, unknown> | null) => {
                if (!snap) return;
                const st = snap.status as InvestigationStatus | undefined;
                if (st === "completed" || st === "failed" || st === "cancelled") {
                  closeStream();
                  setState((prev) => {
                    if (prev.investigationId !== targetId || prev.status === st) return prev;
                    const snapCandidates = (snap.candidates as GeoCandidate[] | undefined) ?? prev.candidates;
                    const snapVerdict = (snap.verdict as FinalVerdict | null | undefined) ?? prev.verdict;
                    return {
                      ...prev,
                      status: st,
                      activeAgent: null,
                      activeStep: null,
                      candidates: snapCandidates,
                      verdict: snapVerdict,
                      errorMessage:
                        (snap.error_message as string | null | undefined) ??
                        (st === "failed" ? "Erreur du pipeline lors du cycle." : prev.errorMessage),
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

  // Étape 2 : Lancement effectif du Cycle 1 après choix du temps imparti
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

      setState((prev) => ({
        ...INITIAL_STATE,
        filename: prev.filename ?? file.name,
        imageUrl: blobUrlRef.current ?? prev.imageUrl,
        status: "queued",
        isFinalLocked: false,
        activeModel: singleCycleConfig.reasoning_model ?? null,
        activeAgent: "ForensicExtractorAgent",
        activeStep: "Normalisation EXIF & préparation Zoom OCR HD...",
        startedAtMs: Date.now(),
        timeBudgetSeconds: singleCycleConfig.time_budget_seconds ?? null,
        errorMessage: null,
      }));

      try {
        const res = await startInvestigation(file, singleCycleConfig);
        const transposedImageUrl = resolveApiUrl(res.image_url);

        setState((prev) => ({
          ...prev,
          investigationId: res.investigation_id,
          status: "running",
          imageUrl: transposedImageUrl,
          activeModel: res.resolved_config.reasoning_model,
          timeBudgetSeconds: res.resolved_config.time_budget_seconds ?? null,
        }));

        openStream(res.stream_url, 0, res.investigation_id);
      } catch (err) {
        const message = err instanceof Error ? err.message : "Échec de connexion au backend.";
        setState((prev) => ({
          ...prev,
          status: "failed",
          activeAgent: null,
          activeStep: null,
          errorMessage: message,
        }));
      }
    },
    [closeStream, openStream, pendingFile]
  );

  // Étape 3 : Continuer au prochain cycle dans la zone OU Refaire le cycle en excluant les faux résultats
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
          ? "Exclusion des faux résultats & nouvelle recherche..."
          : `Cycle suivant → Affinage dans ${payload.focus_label || "la zone retenue"}`,
        startedAtMs: Date.now(),
        timeBudgetSeconds: payload.time_budget_seconds,
        errorMessage: null,
      }));

      try {
        const res = await drilldownInvestigation(invId, payload);
        openStream(res.stream_url, lastEventIdRef.current, invId);
      } catch (err) {
        const message = err instanceof Error ? err.message : "Échec du lancement du cycle suivant.";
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

  // Étape 4 : Verrouiller comme Résultat Final -> le rayon d'incertitude disparaît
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
        errorMessage: "Cycle interrompu par l'utilisateur.",
      }));
    }
  }, [closeStream, pendingFile, state.investigationId]);

  const retryCycle = useCallback(
    async (override: ModelConfigOverride) => {
      // Si l'extraction forensique et au moins un candidat existent déjà, relance un drilldown sur la session active
      if (state.investigationId && state.clues.length > 0 && state.candidates.length > 0) {
        const topCand = state.candidates[0];
        await runNextCycle({
          mode: "continue_zone",
          target_stage: topCand.uncertainty_radius_m > 1200 ? "district" : "street",
          focus_label: topCand.name,
          focus_lat: topCand.lat,
          focus_lng: topCand.lng,
          focus_radius_m: Math.max(500, Math.min(8000, topCand.uncertainty_radius_m)),
          thinking_level: override.thinking_level ?? "medium",
          time_budget_seconds: override.time_budget_seconds ?? 120,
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
      // Si un cycle précédent avait déjà abouti, restaure sa carte de résultat au lieu de tout effacer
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
        };
      }
      return INITIAL_STATE;
    });
  }, []);

  const stepBackCycle = useCallback(async () => {
    const invId = state.investigationId;
    if (!invId || state.currentCycle <= 1) return;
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
        webSearches: rolled.web_searches,
        overpassQueries: rolled.overpass_queries,
        critiques: rolled.critiques,
        reverseSamples: rolled.reverse_image_samples,
        intersectionOverlay: rolled.intersection_overlay ?? null,
        verdict: rolled.verdict,
      }));
      setSelectedCandidateId(topRestored?.id ?? null);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Impossible de revenir au cycle précédent.";
      setState((prev) => ({ ...prev, errorMessage: message }));
    }
  }, [closeStream, state.currentCycle, state.investigationId]);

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
        setState((prev) => ({
          ...prev,
          reverseSamples: prev.reverseSamples.map((s) => (s.id === sampleId ? updated : s)),
        }));
      } catch {
        // garde la décision optimiste côté UI
      }
    },
    [state.investigationId]
  );

  return {
    state,
    pendingFile,
    stageFileForCycle1,
    launchCycle1,
    runNextCycle,
    stepBackCycle,
    retryCycle,
    dismissWorkflowError,
    setReverseSampleDecision,
    lockFinalResult,
    cancel,
    selectedClueId,
    setSelectedClueId,
    selectedCandidateId,
    setSelectedCandidateId,
  };
}
