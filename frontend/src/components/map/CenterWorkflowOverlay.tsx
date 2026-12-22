import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  Ban,
  Check,
  CheckCircle2,
  Clock,
  Cpu,
  Crosshair,
  ExternalLink,
  Hand,
  Images,
  Layers,
  Loader2,
  Lock,
  Map as MapIcon,
  MapPin,
  Play,
  Radar,
  RotateCcw,
  ScanSearch,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  X,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { resolveApiUrl } from "../../config";
import type {
  AdversarialAuditReport,
  ArbiterVerdictKind,
  CausalSceneReconstruction,
  DrilldownPayload,
  FinalVerdict,
  GeoCandidate,
  InvestigationStatus,
  ModelConfigOverride,
  NeuralGeoCluster,
  PredefinedSearchArea,
  ReverseImageSample,
  TacticalCircleAoi,
  ThinkingLevel,
  VisualVerificationResult,
} from "../../types/geoint";
import {
  TACTICAL_CIRCLE_MAX_KM,
  TACTICAL_CIRCLE_MIN_KM,
  formatCoordPair,
  formatTacticalRadius,
} from "./mapStyles";

const SECTOR_RADIUS_PRESETS_KM = [1, 5, 10, 25] as const;

interface CenterWorkflowOverlayProps {
  hasPendingFile: boolean;
  filename: string | null;
  photoCount: number;
  specificSearchMode: boolean;
  predefinedArea: PredefinedSearchArea | null;
  status: InvestigationStatus;
  isFinalLocked: boolean;
  excludedCount: number;
  currentCycle: number;
  activeAgent: string | null;
  activeStep: string | null;
  activeModel: string | null;
  startedAtMs: number | null;
  activeTimeBudget: number | null;
  errorMessage: string | null;
  candidates: GeoCandidate[];
  verifications: VisualVerificationResult[];
  adversarialAudits: AdversarialAuditReport[];
  causalScene: CausalSceneReconstruction | null;
  neuralGeoClusters: NeuralGeoCluster[];
  reverseSamples: ReverseImageSample[];
  verdict: FinalVerdict | null;
  selectedCandidateId: string | null;
  defaultThinking: ThinkingLevel;
  defaultTimeBudget: number | null;
  baseOverride: ModelConfigOverride;
  canDrawBetweenCycles: boolean;
  betweenCycleCircleMode: boolean;
  betweenCycleCircle: TacticalCircleAoi | null;
  isCircleDrawArmed: boolean;
  onToggleBetweenCycleCircleMode: (enabled: boolean) => void;
  onSetCircleDrawArmed: (armed: boolean) => void;
  onUpdateBetweenCycleRadiusKm: (radiusKm: number) => void;
  onClearBetweenCycleCircle: () => void;
  onToggleSpecificSearchMode: (enabled: boolean) => void;
  onSelectCandidate: (id: string) => void;
  onDecideReverseSample: (sampleId: string, decision: "pending" | "confirmed" | "rejected") => void;
  onStartCycle1: (override: ModelConfigOverride) => void;
  onRunNextCycle: (payload: DrilldownPayload) => void;
  onStepBackCycle: () => void;
  onRetryCycle: (override: ModelConfigOverride) => void;
  onDismissError: () => void;
  onLockFinal: (candidateId?: string | null) => void;
  onCancel: () => void;
  onOpenGoogleLens?: () => void;
}

const TIME_CHOICES: Array<{ value: number | null; label: string }> = [
  { value: 30, label: "30s" },
  { value: 60, label: "1 min" },
  { value: 120, label: "2 min" },
  { value: 180, label: "3 min" },
  { value: null, label: "No limit" },
];

const THINKING_CHOICES: Array<{ value: ThinkingLevel; label: string }> = [
  { value: "minimal", label: "Min" },
  { value: "low", label: "Low" },
  { value: "medium", label: "Medium" },
  { value: "high", label: "High" },
  { value: "xhigh", label: "XHigh" },
];

const PIPELINE_STEPS = [
  { id: "ForensicExtractorAgent", label: "Forensic Extraction, Neural Prior & Causal Scene" },
  { id: "GeoHypothesizerAgent", label: "OSINT Triangulation (DDG · OSM · Wikidata · Local VPR)" },
  { id: "StreetImageryVerifierAgent", label: "Multi-Angle Street Scout & Cross-View OSM BEV" },
  { id: "AdversarialArbiterAgent", label: "Adversarial ACH Falsification & Provenance Audit" },
  { id: "OrchestratorAgent", label: "Cycle Arbitration & Radius Estimation" },
] as const;

const AGENT_STEP_INDEX: Record<string, number> = {
  ForensicExtractorAgent: 0,
  NeuralGeoPrior: 0,
  GeoHypothesizerAgent: 1,
  PyTorchLocalVision: 1,
  CrossViewOSMMatcher: 2,
  StreetImageryVerifierAgent: 2,
  AdversarialArbiterAgent: 3,
  OrchestratorAgent: 4,
};

function achBadgeClasses(verdict: ArbiterVerdictKind): string {
  if (verdict === "SUPPORT") {
    return "border-emerald-400/45 bg-emerald-500/15 text-emerald-300";
  }
  if (verdict === "REFUTE") {
    return "border-red-400/45 bg-red-500/15 text-red-300";
  }
  return "border-amber-400/45 bg-amber-500/15 text-amber-200";
}

function formatTimer(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.max(0, Math.floor(sec % 60));
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function formatRadius(meters: number): string {
  if (meters >= 1000) {
    const km = meters / 1000;
    return `±${km >= 10 ? Math.round(km) : km.toFixed(1)} km`;
  }
  return `±${Math.round(meters)} m`;
}

const FUNNEL_STAGES = [
  { cycle: 1, short: "1. Region / City" },
  { cycle: 2, short: "2. District / Zone" },
  { cycle: 3, short: "3. Exact Road / Street" },
] as const;

export function CenterWorkflowOverlay({
  hasPendingFile,
  filename,
  photoCount,
  specificSearchMode,
  predefinedArea,
  status,
  isFinalLocked,
  excludedCount,
  currentCycle,
  activeAgent,
  activeStep,
  activeModel,
  startedAtMs,
  activeTimeBudget,
  errorMessage,
  candidates,
  verifications,
  adversarialAudits,
  reverseSamples,
  verdict,
  selectedCandidateId,
  defaultThinking,
  defaultTimeBudget,
  baseOverride,
  canDrawBetweenCycles,
  betweenCycleCircleMode,
  betweenCycleCircle,
  isCircleDrawArmed,
  onToggleBetweenCycleCircleMode,
  onSetCircleDrawArmed,
  onUpdateBetweenCycleRadiusKm,
  onClearBetweenCycleCircle,
  onToggleSpecificSearchMode,
  onSelectCandidate,
  onDecideReverseSample,
  onStartCycle1,
  onRunNextCycle,
  onStepBackCycle,
  onRetryCycle,
  onDismissError,
  onLockFinal,
  onCancel,
  onOpenGoogleLens,
}: CenterWorkflowOverlayProps) {
  const [chosenBudget, setChosenBudget] = useState<number | null>(defaultTimeBudget);
  const [chosenThinking, setChosenThinking] = useState<ThinkingLevel>(defaultThinking);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [highWaterStep, setHighWaterStep] = useState(0);

  useEffect(() => {
    setChosenBudget(defaultTimeBudget);
  }, [defaultTimeBudget]);

  useEffect(() => {
    if (status !== "running" && status !== "queued") {
      setHighWaterStep(0);
      return;
    }
    const id = window.setInterval(() => setNowMs(Date.now()), 400);
    return () => window.clearInterval(id);
  }, [status]);

  useEffect(() => {
    setHighWaterStep(0);
  }, [currentCycle, startedAtMs]);

  const mappedStepIdx =
    activeAgent && activeAgent in AGENT_STEP_INDEX ? AGENT_STEP_INDEX[activeAgent] : -1;

  useEffect(() => {
    if ((status === "running" || status === "queued") && mappedStepIdx >= 0) {
      setHighWaterStep((prev) => Math.max(prev, mappedStepIdx));
    }
  }, [status, mappedStepIdx]);

  const latestAudit = useMemo(() => {
    if (adversarialAudits.length === 0) return null;
    return (
      adversarialAudits.find((a) => a.cycle === currentCycle) ??
      adversarialAudits[adversarialAudits.length - 1] ??
      null
    );
  }, [adversarialAudits, currentCycle]);

  const latestCandidates = useMemo(() => {
    if (candidates.length === 0) return [];
    const maxC = Math.max(...candidates.map((c) => c.cycle));
    return candidates.filter((c) => c.cycle === maxC).sort((a, b) => a.rank - b.rank);
  }, [candidates]);

  const focusedCandidate =
    latestCandidates.find((c) => c.id === selectedCandidateId) ?? latestCandidates[0] ?? null;

  const focusedVerif = useMemo(() => {
    if (!focusedCandidate) return null;
    return verifications.find((v) => v.candidate_id === focusedCandidate.id) ?? null;
  }, [focusedCandidate, verifications]);

  // 1. AFTER PHOTO / STACK UPLOAD:
  // - In Global Search mode: classic centered card + shortcut to Specific Search
  // - In Specific Search mode: compact bottom-anchored bar leaving the whole map free for hovering
  if (hasPendingFile && status === "idle") {
    const canLaunchSpecific = !specificSearchMode || predefinedArea !== null;
    const launchLabel = specificSearchMode
      ? predefinedArea
        ? predefinedArea.area_type === "circle"
          ? `Launch Cycle 2 · Scan Sector (${predefinedArea.short_name})`
          : `Launch Cycle 2 · District / Zone in ${predefinedArea.short_name}`
        : "Select a region, city or draw a ≤ 25 km sector on the map"
      : "Launch Cycle 1 · Region / City";

    if (specificSearchMode) {
      return (
        <div className="pointer-events-auto absolute bottom-4 left-1/2 z-30 w-[590px] max-w-[calc(100%-24px)] -translate-x-1/2 rounded-2xl raven-glass border border-sky-400/25 p-3.5 text-zinc-100 shadow-2xl">
          <div className="flex items-center justify-between gap-3 border-b border-white/10 pb-2.5">
            <div className="flex items-center gap-2 min-w-0">
              <div
                className={`flex h-7 w-7 items-center justify-center rounded-lg border shrink-0 ${
                  predefinedArea?.area_type === "circle"
                    ? "border-emerald-400/45 bg-emerald-500/15 text-emerald-300"
                    : "border-sky-400/35 bg-sky-500/15 text-sky-200"
                }`}
              >
                {predefinedArea?.area_type === "circle" ? (
                  <Radar className="h-3.5 w-3.5" />
                ) : predefinedArea?.area_type === "city" ? (
                  <MapPin className="h-3.5 w-3.5" />
                ) : (
                  <MapIcon className="h-3.5 w-3.5" />
                )}
              </div>
              <div className="min-w-0">
                <div className="flex items-center gap-1.5">
                  <span className="text-xs font-semibold text-white truncate max-w-[230px]">
                    {filename || "Loaded image"}
                  </span>
                  {photoCount > 1 && (
                    <span className="inline-flex items-center gap-1 rounded bg-white/12 px-1.5 py-0.5 font-mono text-[9px] text-zinc-200 shrink-0">
                      <Layers className="h-2.5 w-2.5" />
                      Stack · {photoCount} photos
                    </span>
                  )}
                </div>
                <div className="mt-0.5 text-[10px] truncate">
                  {predefinedArea ? (
                    <span className="text-emerald-300 font-medium">
                      Locked{" "}
                      {predefinedArea.area_type === "circle"
                        ? "tactical sector"
                        : predefinedArea.area_type === "city"
                          ? "city"
                          : "region"}
                      : {predefinedArea.label}
                    </span>
                  ) : (
                    <span className="text-sky-200/85">
                      Select a region/city or switch to Sector ≤25km at the top to draw a tactical circle.
                    </span>
                  )}
                </div>
              </div>
            </div>
            <button
              type="button"
              onClick={onCancel}
              className="rounded-lg p-1 text-zinc-400 hover:bg-white/10 hover:text-zinc-100 cursor-pointer shrink-0"
              title="Cancel"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-1">
              <Clock className="h-3 w-3 text-zinc-400 mr-0.5" />
              {TIME_CHOICES.map((opt) => (
                <button
                  key={String(opt.value)}
                  type="button"
                  onClick={() => setChosenBudget(opt.value)}
                  className={`rounded-md border px-2 py-1 font-mono text-[10px] transition-all cursor-pointer ${
                    chosenBudget === opt.value
                      ? "border-white/45 bg-white/15 text-white font-semibold"
                      : "border-white/10 bg-black/40 text-zinc-400 hover:border-white/25 hover:text-zinc-200"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-1">
              <Sparkles className="h-3 w-3 text-zinc-400 mr-0.5" />
              {THINKING_CHOICES.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => setChosenThinking(opt.value)}
                  className={`rounded-md border px-2 py-1 font-mono text-[10px] transition-all cursor-pointer ${
                    chosenThinking === opt.value
                      ? "border-white/45 bg-white/15 text-white font-semibold"
                      : "border-white/10 bg-black/40 text-zinc-400 hover:border-white/25 hover:text-zinc-200"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <button
            type="button"
            disabled={!canLaunchSpecific}
            onClick={() =>
              onStartCycle1({
                ...baseOverride,
                thinking_level: chosenThinking,
                time_budget_seconds: chosenBudget,
                max_cycles: 1,
              })
            }
            className={`mt-3 flex w-full items-center justify-center gap-2 rounded-xl py-2.5 text-xs font-semibold transition-all shadow-lg ${
              canLaunchSpecific
                ? "bg-emerald-400 text-zinc-950 hover:bg-emerald-300 cursor-pointer"
                : "bg-white/10 text-zinc-400 border border-white/10 cursor-not-allowed"
            }`}
          >
            <Play className="h-3.5 w-3.5 fill-current" />
            <span className="truncate px-2">{launchLabel}</span>
          </button>
        </div>
      );
    }

    return (
      <div className="pointer-events-auto absolute left-1/2 top-1/2 z-30 w-[430px] max-w-[calc(100%-32px)] -translate-x-1/2 -translate-y-1/2 rounded-2xl raven-glass p-5 text-zinc-100">
        <div className="flex items-start justify-between gap-3 border-b border-white/10 pb-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.2em] text-zinc-400">
              <span>Configuration · Cycle 1</span>
              {photoCount > 1 && (
                <span className="inline-flex items-center gap-1 rounded bg-white/12 px-1.5 py-0.5 text-[9px] tracking-normal text-zinc-200">
                  <Layers className="h-2.5 w-2.5" />
                  Stack · {photoCount}
                </span>
              )}
            </div>
            <h2 className="mt-0.5 text-sm font-semibold text-zinc-100 truncate max-w-[320px]">
              {filename || "Loaded image"}
            </h2>
          </div>
          <button
            type="button"
            onClick={onCancel}
            className="rounded-lg p-1 text-zinc-400 hover:bg-white/10 hover:text-zinc-100 cursor-pointer"
            title="Cancel"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-3.5 space-y-4">
          {/* Direct shortcut to Specific Search mode (predefined Region or City) */}
          <button
            type="button"
            onClick={() => onToggleSpecificSearchMode(true)}
            className="flex w-full items-center justify-between gap-2 rounded-xl border border-sky-400/25 bg-sky-500/10 px-3 py-2 text-left text-[11px] text-sky-100 hover:border-sky-400/50 hover:bg-sky-500/16 transition-all cursor-pointer"
          >
            <div className="flex items-center gap-2 min-w-0">
              <Crosshair className="h-3.5 w-3.5 text-sky-300 shrink-0" />
              <div className="min-w-0">
                <div className="font-medium text-white">Specific Search (Region or City)</div>
                <div className="text-[10px] text-sky-200/80 truncate">
                  {predefinedArea
                    ? `Saved area: ${predefinedArea.label}`
                    : "Hover the map or search for a predefined area"}
                </div>
              </div>
            </div>
            <ArrowRight className="h-3.5 w-3.5 text-sky-300 shrink-0" />
          </button>

          <div>
            <label className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-zinc-300">
              <Clock className="h-3.5 w-3.5 text-zinc-400" />
              <span>Search time budget for this cycle</span>
            </label>
            <div className="grid grid-cols-5 gap-1.5">
              {TIME_CHOICES.map((opt) => {
                const active = chosenBudget === opt.value;
                return (
                  <button
                    key={String(opt.value)}
                    type="button"
                    onClick={() => setChosenBudget(opt.value)}
                    className={`rounded-lg border py-2 font-mono text-[11px] transition-all cursor-pointer ${
                      active
                        ? "border-white/45 bg-white/15 text-white font-semibold shadow-sm"
                        : "border-white/10 bg-black/40 text-zinc-400 hover:border-white/25 hover:text-zinc-200"
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <label className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-zinc-300">
              <Sparkles className="h-3.5 w-3.5 text-zinc-400" />
              <span>Reasoning depth</span>
            </label>
            <div className="grid grid-cols-5 gap-1">
              {THINKING_CHOICES.map((opt) => {
                const active = chosenThinking === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => setChosenThinking(opt.value)}
                    className={`rounded-lg border py-1.5 font-mono text-[11px] transition-all cursor-pointer ${
                      active
                        ? "border-white/45 bg-white/15 text-white font-semibold"
                        : "border-white/10 bg-black/40 text-zinc-400 hover:border-white/25 hover:text-zinc-200"
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>

          <button
            type="button"
            onClick={() =>
              onStartCycle1({
                ...baseOverride,
                thinking_level: chosenThinking,
                time_budget_seconds: chosenBudget,
                max_cycles: 1,
              })
            }
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-zinc-100 py-2.5 text-xs font-semibold text-zinc-950 hover:bg-white transition-colors shadow-lg cursor-pointer"
          >
            <Play className="h-3.5 w-3.5 fill-current" />
            <span>{launchLabel}</span>
          </button>
        </div>
      </div>
    );
  }

  // 2. DURING A CYCLE: Centered loading overlay showing pipeline stages
  if (status === "running" || status === "queued") {
    const elapsedS = startedAtMs ? Math.max(0, (nowMs - startedAtMs) / 1000) : 0;
    const remainingS = activeTimeBudget ? Math.max(0, activeTimeBudget - elapsedS) : null;
    const activeIdx =
      mappedStepIdx >= 0 ? Math.max(highWaterStep, mappedStepIdx) : highWaterStep;

    return (
      <div className="pointer-events-auto absolute left-1/2 top-1/2 z-30 w-[440px] max-w-[calc(100%-32px)] -translate-x-1/2 -translate-y-1/2 rounded-2xl raven-glass p-5 text-zinc-100">
        <div className="flex items-center justify-between border-b border-white/10 pb-3">
          <div className="flex items-center gap-2.5">
            <div className="relative flex h-8 w-10 items-center justify-center rounded-lg border border-white/15 bg-black/80 px-1.5">
              <img
                src="/open-raven-mark.png"
                alt="Open-Raven"
                className="h-4.5 w-auto object-contain animate-pulse select-none"
                draggable={false}
              />
              <Loader2 className="absolute -bottom-1 -right-1 h-3 w-3 rounded-full bg-zinc-950 text-zinc-200 animate-spin" />
            </div>
            <div>
              <div className="font-mono text-[10px] uppercase tracking-[0.2em] text-zinc-400">
                Cycle #{currentCycle} running
              </div>
              <div className="text-xs font-semibold text-zinc-100">
                Multi-Agent GEOINT Analysis
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span className="rounded-lg border border-white/15 bg-white/8 px-2.5 py-1 font-mono text-[11px] text-zinc-200">
              {remainingS !== null
                ? remainingS <= 1
                  ? "Finalizing..."
                  : `${formatTimer(remainingS)} left`
                : formatTimer(elapsedS)}
            </span>
          </div>
        </div>

        {/* Clear list of investigation pipeline steps */}
        <div className="mt-4 space-y-2">
          {PIPELINE_STEPS.map((step, idx) => {
            const done = idx < activeIdx;
            const current = idx === activeIdx;
            return (
              <div
                key={step.id}
                className={`flex items-center gap-2.5 rounded-xl border px-3 py-2 text-xs transition-all ${
                  current
                    ? "border-white/30 bg-white/10 text-white"
                    : done
                      ? "border-white/8 bg-white/[0.03] text-zinc-300"
                      : "border-transparent bg-transparent text-zinc-500"
                }`}
              >
                {done ? (
                  <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                ) : current ? (
                  <span className="h-2 w-2 rounded-full bg-white animate-ping shrink-0 mx-0.5" />
                ) : (
                  <span className="h-1.5 w-1.5 rounded-full bg-zinc-600 shrink-0 mx-1" />
                )}
                <span className="truncate">{step.label}</span>
              </div>
            );
          })}
        </div>

        <div className="mt-3.5 flex items-center justify-between border-t border-white/10 pt-3 text-[11px]">
          <div className="min-w-0 pr-3">
            <div className="truncate text-zinc-300">{activeStep || "Processing..."}</div>
            {activeModel && (
              <div className="mt-0.5 flex items-center gap-1 font-mono text-[10px] text-zinc-500">
                <Cpu className="h-3 w-3" />
                <span className="truncate">{activeModel}</span>
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={onCancel}
            className="shrink-0 rounded-lg border border-white/15 bg-white/5 px-2.5 py-1 text-[11px] text-zinc-300 hover:bg-white/12 cursor-pointer"
          >
            Stop
          </button>
        </div>
      </div>
    );
  }

  // 3. CYCLE ERROR OR INTERRUPTION: Keep the centered modal open and offer immediate retry
  if (status === "failed" || status === "cancelled") {
    const isCancelled = status === "cancelled";
    return (
      <div className="pointer-events-auto absolute left-1/2 top-1/2 z-30 w-[450px] max-w-[calc(100%-32px)] -translate-x-1/2 -translate-y-1/2 rounded-2xl raven-glass p-5 text-zinc-100">
        <div className="flex items-start justify-between gap-3 border-b border-white/10 pb-3">
          <div className="flex items-start gap-2.5 min-w-0">
            <AlertTriangle className="mt-0.5 h-4 w-4 text-amber-400 shrink-0" />
            <div className="min-w-0">
              <div className="font-mono text-[10px] uppercase tracking-[0.2em] text-zinc-400">
                {isCancelled ? `Cycle #${currentCycle} interrupted` : `Issue · Cycle #${currentCycle}`}
              </div>
              <div className="mt-0.5 text-sm font-semibold text-zinc-100">
                {isCancelled ? "Investigation paused" : "The cycle could not be completed"}
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={onDismissError}
            className="rounded-lg p-1 text-zinc-400 hover:bg-white/10 hover:text-zinc-100 cursor-pointer"
            title="Go back"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-3 rounded-xl border border-white/10 bg-black/45 px-3 py-2.5 font-mono text-[11px] leading-relaxed text-zinc-300 break-words">
          {errorMessage || "Response interrupted or timed out with the AI provider."}
        </div>

        <div className="mt-3.5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <div className="flex items-center gap-1">
              <span className="font-mono text-[10px] text-zinc-400 mr-1">Duration:</span>
              {TIME_CHOICES.map((opt) => (
                <button
                  key={String(opt.value)}
                  type="button"
                  onClick={() => setChosenBudget(opt.value)}
                  className={`rounded-md border px-2 py-0.5 font-mono text-[10px] transition-colors cursor-pointer ${
                    chosenBudget === opt.value
                      ? "border-white/45 bg-white/15 text-white"
                      : "border-white/10 bg-black/40 text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-1">
              {THINKING_CHOICES.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => setChosenThinking(opt.value)}
                  className={`rounded-md border px-1.5 py-0.5 font-mono text-[10px] transition-colors cursor-pointer ${
                    chosenThinking === opt.value
                      ? "border-white/45 bg-white/15 text-white"
                      : "border-white/10 bg-black/40 text-zinc-500 hover:text-zinc-300"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() =>
                onRetryCycle({
                  ...baseOverride,
                  thinking_level: chosenThinking,
                  time_budget_seconds: chosenBudget,
                  max_cycles: 1,
                })
              }
              className="flex flex-1 items-center justify-center gap-2 rounded-xl bg-zinc-100 py-2.5 text-xs font-semibold text-zinc-950 hover:bg-white transition-colors cursor-pointer"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span>Retry Cycle #{currentCycle}</span>
            </button>
            {currentCycle > (specificSearchMode && predefinedArea ? 2 : 1) && (
              <button
                type="button"
                onClick={onStepBackCycle}
                className="flex items-center gap-1 rounded-xl border border-white/15 bg-white/[0.06] px-3 py-2.5 text-xs text-zinc-200 hover:bg-white/[0.12] transition-colors cursor-pointer"
                title={`Go back to Cycle #${currentCycle - 1}`}
              >
                <ArrowLeft className="h-3.5 w-3.5" />
                <span>Cycle {currentCycle - 1}</span>
              </button>
            )}
            <button
              type="button"
              onClick={onDismissError}
              className="rounded-xl border border-white/15 bg-white/[0.06] px-3.5 py-2.5 text-xs text-zinc-300 hover:bg-white/[0.12] transition-colors cursor-pointer"
            >
              Back
            </button>
          </div>
        </div>
      </div>
    );
  }

  // 4. END OF CYCLE (UNLOCKED): Options to Continue (with new time budget), Exclude & Retry, or Lock Final Result
  if (status === "completed" && !isFinalLocked) {
    if (!focusedCandidate && !verdict) {
      return (
        <div className="pointer-events-auto absolute left-1/2 top-1/2 z-30 w-[420px] max-w-[calc(100%-32px)] -translate-x-1/2 -translate-y-1/2 rounded-2xl raven-glass p-5 text-zinc-100">
          <div className="font-mono text-[10px] uppercase tracking-[0.2em] text-zinc-400">
            Cycle #{currentCycle} returned no candidates
          </div>
          <p className="mt-1.5 text-xs text-zinc-300">
            No actionable geographic location could be consolidated in this cycle. You can retry with a longer time budget.
          </p>
          <button
            type="button"
            onClick={() =>
              onRetryCycle({
                ...baseOverride,
                thinking_level: chosenThinking,
                time_budget_seconds: chosenBudget,
                max_cycles: 1,
              })
            }
            className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-zinc-100 py-2.5 text-xs font-semibold text-zinc-950 hover:bg-white transition-colors cursor-pointer"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span>Retry Cycle #{currentCycle}</span>
          </button>
        </div>
      );
    }
    const radiusM = focusedCandidate?.uncertainty_radius_m ?? verdict?.estimated_error_m ?? 12000;
    // In Specific Search mode, the investigation starts natively at Cycle 2 (District / Zone + Venn),
    // then advances directly to Cycle 3 (Exact Road / Street + PyTorch Street Hunter).
    const minCycle = specificSearchMode && predefinedArea ? 2 : 1;
    const effectiveStageIndex = currentCycle;
    const currentStageKey: "city" | "district" | "street" =
      effectiveStageIndex <= 1 ? "city" : effectiveStageIndex === 2 ? "district" : "street";
    const nextStage: "district" | "street" = effectiveStageIndex <= 1 ? "district" : "street";
    const nextCycleNum = currentCycle + 1;
    const nextStageLabel =
      nextStage === "district"
        ? `Cycle ${nextCycleNum} · District / Zone`
        : `Cycle ${nextCycleNum} · Exact Road / Street`;
    const currentStageBadge =
      effectiveStageIndex <= 1
        ? "Stage 1/3 · Region / City"
        : effectiveStageIndex === 2
          ? specificSearchMode && predefinedArea
            ? `Stage 2/3 · District / Zone (${predefinedArea.short_name})`
            : "Stage 2/3 · District / Sub-zone"
          : "Stage 3/3 · Exact Road / Location";

    const confirmedSample = reverseSamples.find((s) => s.user_decision === "confirmed");
    const displayAchVerdict: ArbiterVerdictKind | null =
      latestAudit?.overall_verdict ?? verdict?.ach_verdict ?? null;
    const displayProvenancePct: number | null =
      latestAudit !== null
        ? Math.round(latestAudit.provenance_verified_ratio * 100)
        : verdict?.provenance_score ?? null;

    const triggerContinue = () => {
      if (confirmedSample && confirmedSample.lat !== null && confirmedSample.lng !== null) {
        const sampleLabel = (confirmedSample.extracted_location || confirmedSample.title || "Confirmed sample")
          .trim()
          .slice(0, 190);
        onRunNextCycle({
          mode: "continue_zone",
          target_stage: "street",
          focus_label: sampleLabel,
          focus_lat: confirmedSample.lat,
          focus_lng: confirmedSample.lng,
          focus_radius_m: 450,
          thinking_level: chosenThinking,
          time_budget_seconds: chosenBudget,
          model_config_override: baseOverride,
        });
        return;
      }

      const lat = Number.isFinite(focusedCandidate?.lat)
        ? (focusedCandidate!.lat as number)
        : Number.isFinite(verdict?.lat)
          ? (verdict!.lat as number)
          : 0;
      const lng = Number.isFinite(focusedCandidate?.lng)
        ? (focusedCandidate!.lng as number)
        : Number.isFinite(verdict?.lng)
          ? (verdict!.lng as number)
          : 0;
      const rawLabelParts = focusedCandidate
        ? [focusedCandidate.street_hint, focusedCandidate.name, focusedCandidate.city, focusedCandidate.region, focusedCandidate.country]
            .filter((p): p is string => Boolean(p && p.trim()))
            .map((p) => p.trim())
        : [verdict?.location_label || "Target zone"];
      const dedupParts: string[] = [];
      for (const part of rawLabelParts) {
        if (!dedupParts.some((existing) => existing.toLowerCase().includes(part.toLowerCase()))) {
          dedupParts.push(part);
        }
      }
      const label = (dedupParts.join(", ") || "Target zone").slice(0, 190);
      const safeRadius = Number.isFinite(radiusM) ? radiusM : 12000;

      onRunNextCycle({
        mode: "continue_zone",
        target_stage: nextStage,
        focus_label: label,
        focus_lat: lat,
        focus_lng: lng,
        focus_radius_m:
          nextStage === "district"
            ? Math.max(4000, Math.min(180000, safeRadius))
            : Math.max(500, Math.min(6000, safeRadius)),
        thinking_level: chosenThinking,
        time_budget_seconds: chosenBudget,
        model_config_override: baseOverride,
      });
    };

    const triggerRetryExclude = () => {
      onRunNextCycle({
        mode: "retry_exclude",
        target_stage: currentStageKey,
        exclude_current_candidates: true,
        thinking_level: chosenThinking,
        time_budget_seconds: chosenBudget,
        model_config_override: baseOverride,
      });
    };

    const triggerLaunchInSector = () => {
      if (!betweenCycleCircle || !canDrawBetweenCycles) return;
      const clampedKm = Math.max(
        TACTICAL_CIRCLE_MIN_KM,
        Math.min(TACTICAL_CIRCLE_MAX_KM, betweenCycleCircle.radius_km)
      );
      const radLabel = formatTacticalRadius(clampedKm);
      onRunNextCycle({
        mode: "continue_zone",
        target_stage: nextStage,
        focus_label: `Tactical Sector · ${radLabel} (${formatCoordPair(betweenCycleCircle.lat, betweenCycleCircle.lng)})`,
        focus_lat: betweenCycleCircle.lat,
        focus_lng: betweenCycleCircle.lng,
        focus_radius_m: Math.round(clampedKm * 1000),
        custom_circle_aoi: true,
        thinking_level: chosenThinking,
        time_budget_seconds: chosenBudget,
        model_config_override: baseOverride,
      });
      onToggleBetweenCycleCircleMode(false);
    };

    // Compact GeoSpy-style Tactical AOI Draw Bar between Cycles 1->2 and 2->3
    if (canDrawBetweenCycles && betweenCycleCircleMode) {
      const radKm = betweenCycleCircle
        ? Math.max(TACTICAL_CIRCLE_MIN_KM, Math.min(TACTICAL_CIRCLE_MAX_KM, betweenCycleCircle.radius_km))
        : null;
      const areaKm2 = radKm !== null ? Math.PI * radKm * radKm : null;

      return (
        <div className="pointer-events-auto absolute bottom-4 left-1/2 z-30 w-[560px] max-w-[calc(100%-24px)] -translate-x-1/2 rounded-2xl raven-glass border border-emerald-400/40 p-3.5 text-zinc-100 shadow-[0_0_32px_rgba(16,185,129,0.18)]">
          <div className="flex items-center justify-between gap-2 border-b border-white/10 pb-2">
            <div className="flex items-center gap-2 min-w-0">
              <div className="flex h-7 w-7 items-center justify-center rounded-lg border border-emerald-400/45 bg-emerald-500/15 text-emerald-300 shrink-0">
                <Radar className="h-4 w-4" />
              </div>
              <div className="min-w-0 font-mono">
                <div className="flex items-center gap-1.5 text-[10px] uppercase tracking-[0.16em] text-emerald-300 font-semibold">
                  <span>TACTICAL SECTOR AOI · CYCLE {currentCycle} → {nextCycleNum}</span>
                  <span className="rounded border border-emerald-400/35 bg-emerald-500/15 px-1.5 py-0.5 text-[9px] text-emerald-200">
                    MAX 25 KM
                  </span>
                </div>
                <div className="mt-0.5 text-[10px] text-zinc-300 truncate">
                  {betweenCycleCircle
                    ? `CTR ${formatCoordPair(betweenCycleCircle.lat, betweenCycleCircle.lng)} · AREA ${areaKm2 && areaKm2 >= 100 ? Math.round(areaKm2) : areaKm2?.toFixed(1)} KM²`
                    : isCircleDrawArmed
                      ? "CLICK & DRAG ON GLOBE TO DRAW SEARCH SECTOR · SHIFT+DRAG TO PAN"
                      : "NAVIGATE MODE · CLICK 'DRAW ARMED' TO PULL SECTOR"}
                </div>
              </div>
            </div>

            <div className="flex items-center gap-1 shrink-0">
              <button
                type="button"
                onClick={() => onSetCircleDrawArmed(!isCircleDrawArmed)}
                className={`flex items-center gap-1 rounded-lg border px-2 py-1 font-mono text-[10px] uppercase tracking-wider transition-all cursor-pointer ${
                  isCircleDrawArmed
                    ? "border-emerald-400/55 bg-emerald-500/20 text-emerald-200"
                    : "border-white/15 bg-black/50 text-zinc-300 hover:border-emerald-400/40 hover:text-emerald-200"
                }`}
              >
                {isCircleDrawArmed ? (
                  <>
                    <Crosshair className="h-3 w-3 animate-pulse" />
                    <span>Draw</span>
                  </>
                ) : (
                  <>
                    <Hand className="h-3 w-3" />
                    <span>Pan</span>
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={() => {
                  onClearBetweenCycleCircle();
                  onToggleBetweenCycleCircleMode(false);
                }}
                className="rounded-lg border border-white/12 bg-white/[0.04] p-1 text-zinc-400 hover:bg-white/12 hover:text-white cursor-pointer"
                title="Cancel sector drawing and return to cycle summary"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {betweenCycleCircle && radKm !== null ? (
            <div className="mt-2.5 space-y-2.5 font-mono">
              <div className="flex items-center gap-2.5">
                <span className="text-[10px] uppercase tracking-wider text-zinc-400 shrink-0">
                  RADIUS
                </span>
                <input
                  type="range"
                  min={0.2}
                  max={TACTICAL_CIRCLE_MAX_KM}
                  step={0.1}
                  value={Number(radKm.toFixed(2))}
                  onChange={(e) => onUpdateBetweenCycleRadiusKm(parseFloat(e.target.value))}
                  className="h-1 flex-1 accent-emerald-400 cursor-pointer"
                />
                <span className="w-[70px] text-right text-xs font-semibold text-emerald-200 shrink-0">
                  {formatTacticalRadius(radKm)}
                </span>
              </div>

              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1">
                  {SECTOR_RADIUS_PRESETS_KM.map((preset) => {
                    const active = Math.abs(radKm - preset) < 0.15;
                    return (
                      <button
                        key={preset}
                        type="button"
                        onClick={() => onUpdateBetweenCycleRadiusKm(preset)}
                        className={`rounded border px-2 py-0.5 text-[10px] uppercase transition-colors cursor-pointer ${
                          active
                            ? "border-emerald-400/60 bg-emerald-500/25 text-emerald-100 font-semibold"
                            : "border-white/10 bg-black/45 text-zinc-400 hover:border-emerald-400/40 hover:text-emerald-200"
                        }`}
                      >
                        {preset} km
                      </button>
                    );
                  })}
                </div>

                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => onSetCircleDrawArmed(true)}
                    className="flex items-center gap-1 rounded border border-emerald-400/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] uppercase text-emerald-200 hover:bg-emerald-500/20 cursor-pointer"
                  >
                    <RotateCcw className="h-2.5 w-2.5" />
                    <span>Redraw</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      onClearBetweenCycleCircle();
                      onSetCircleDrawArmed(true);
                    }}
                    className="rounded border border-white/12 bg-white/[0.04] px-2 py-0.5 text-[10px] uppercase text-zinc-300 hover:bg-white/12 hover:text-white cursor-pointer"
                  >
                    Clear
                  </button>
                </div>
              </div>

              <button
                type="button"
                onClick={triggerLaunchInSector}
                className="flex w-full items-center justify-center gap-2 rounded-xl border border-emerald-300/60 bg-emerald-500/90 px-4 py-2 font-sans text-xs font-semibold text-zinc-950 shadow-[0_0_20px_rgba(16,185,129,0.35)] hover:bg-emerald-400 transition-all cursor-pointer"
              >
                <Radar className="h-3.5 w-3.5" />
                <span>
                  Launch Cycle {nextCycleNum} in Sector ({formatTacticalRadius(radKm)})
                </span>
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>
          ) : (
            <div className="mt-2.5 flex items-center justify-between gap-2 rounded-xl border border-emerald-400/20 bg-black/55 px-3 py-2 font-mono text-[10px] text-emerald-200/90">
              <div className="flex items-center gap-2">
                <span className="h-2 w-2 rounded-full bg-emerald-400 animate-ping shrink-0" />
                <span>Press &amp; drag anywhere on the globe to lock a tactical search circle (≤ 25 km).</span>
              </div>
              <button
                type="button"
                onClick={() => onToggleBetweenCycleCircleMode(false)}
                className="rounded border border-white/15 bg-white/[0.06] px-2 py-0.5 text-[9px] uppercase text-zinc-300 hover:bg-white/15 hover:text-white cursor-pointer shrink-0"
              >
                Back
              </button>
            </div>
          )}
        </div>
      );
    }

    return (
      <div className="pointer-events-auto absolute bottom-4 left-1/2 z-30 w-[590px] max-w-[calc(100%-24px)] -translate-x-1/2 rounded-2xl raven-glass p-4 text-zinc-100">
        {/* 3-cycle progress bar: 1. Region/City -> 2. District -> 3. Exact Road/Street */}
        <div className="mb-2.5 grid grid-cols-3 gap-1.5">
          {FUNNEL_STAGES.map((st) => {
            const completed = st.cycle <= effectiveStageIndex;
            const isNext = st.cycle === effectiveStageIndex + 1;
            return (
              <div
                key={st.cycle}
                className={`flex items-center justify-center gap-1 rounded-lg border px-2 py-1 font-mono text-[10px] transition-all ${
                  completed
                    ? "border-white/30 bg-white/12 text-white"
                    : isNext
                      ? "border-white/15 bg-white/[0.04] text-zinc-300"
                      : "border-white/[0.06] bg-black/30 text-zinc-500"
                }`}
              >
                {completed && <CheckCircle2 className="h-3 w-3 text-emerald-400 shrink-0" />}
                <span className="truncate">{st.short}</span>
              </div>
            );
          })}
        </div>

        {/* Cycle result header + candidate #1/#2/#3 selector */}
        <div className="flex items-start justify-between gap-3 border-b border-white/10 pb-2.5">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
              <span>{currentStageBadge}</span>
              {excludedCount > 0 && <span>· {excludedCount} false locations excluded</span>}
              {displayAchVerdict && (
                <span
                  className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.2 text-[9px] font-semibold tracking-normal normal-case ${achBadgeClasses(
                    displayAchVerdict
                  )}`}
                  title={
                    latestAudit?.hallucination_flags.length
                      ? `Flags: ${latestAudit.hallucination_flags.join(" | ")}`
                      : "Adversarial ACH audit verdict & provenance ratio"
                  }
                >
                  {displayAchVerdict === "SUPPORT" ? (
                    <ShieldCheck className="h-2.5 w-2.5 shrink-0" />
                  ) : (
                    <ShieldAlert className="h-2.5 w-2.5 shrink-0" />
                  )}
                  <span>ACH {displayAchVerdict}</span>
                  {displayProvenancePct !== null && <span>· {displayProvenancePct}% prov</span>}
                </span>
              )}
            </div>
            <div className="mt-0.5 text-sm font-semibold text-white truncate">
              {focusedCandidate ? focusedCandidate.name : verdict?.location_label}
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-zinc-400">
              Uncertainty radius: {formatRadius(radiusM)}
              {focusedVerif && focusedVerif.street_coverage_found
                ? ` · Visual match ${focusedVerif.visual_match_score}%`
                : focusedCandidate
                  ? ` · Confidence ${Math.round(focusedCandidate.prior_confidence * 100)}%`
                  : ""}
              {focusedVerif &&
              focusedVerif.crossview_osm_score !== null &&
              focusedVerif.crossview_osm_score !== undefined
                ? ` · OSM BEV ${focusedVerif.crossview_osm_score}/100`
                : ""}
            </div>
          </div>

          <div className="flex items-center gap-1 shrink-0">
            {onOpenGoogleLens && (
              <button
                type="button"
                onClick={onOpenGoogleLens}
                className="flex items-center gap-1 rounded-lg border border-sky-400/35 bg-sky-500/12 px-2 py-1 font-mono text-[10px] text-sky-200 hover:border-sky-300/60 hover:bg-sky-500/22 transition-all cursor-pointer mr-1"
                title="Run on-demand Google Lens reverse image search"
              >
                <ScanSearch className="h-3 w-3" />
                <span>Lens</span>
              </button>
            )}
            {currentCycle > minCycle && (
              <button
                type="button"
                onClick={onStepBackCycle}
                className="flex items-center gap-1 rounded-lg border border-white/15 bg-white/[0.05] px-2 py-1 font-mono text-[10px] text-zinc-200 hover:border-white/35 hover:bg-white/12 transition-all cursor-pointer mr-1"
                title={`Step back to Cycle #${currentCycle - 1}`}
              >
                <ArrowLeft className="h-3 w-3" />
                <span>Cycle {currentCycle - 1}</span>
              </button>
            )}
            {latestCandidates.length > 1 &&
              latestCandidates.slice(0, 3).map((c) => {
                const isSel = c.id === focusedCandidate?.id;
                return (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() => onSelectCandidate(c.id)}
                    className={`rounded-lg border px-2 py-1 font-mono text-[11px] transition-all cursor-pointer ${
                      isSel
                        ? "border-white/50 bg-white/20 text-white font-semibold"
                        : "border-white/10 bg-black/40 text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    #{c.rank}
                  </button>
                );
              })}
          </div>
        </div>

        {/* Duration + reasoning depth selector for the next cycle */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <div className="flex items-center gap-1">
            <span className="font-mono text-[10px] text-zinc-400 mr-1">Next cycle duration:</span>
            {TIME_CHOICES.map((opt) => (
              <button
                key={String(opt.value)}
                type="button"
                onClick={() => setChosenBudget(opt.value)}
                className={`rounded-md border px-2 py-0.5 font-mono text-[10px] transition-colors cursor-pointer ${
                  chosenBudget === opt.value
                    ? "border-white/45 bg-white/15 text-white"
                    : "border-white/10 bg-black/40 text-zinc-400 hover:text-zinc-200"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1">
            {THINKING_CHOICES.map((opt) => (
              <button
                key={opt.value}
                type="button"
                onClick={() => setChosenThinking(opt.value)}
                className={`rounded-md border px-1.5 py-0.5 font-mono text-[10px] transition-colors cursor-pointer ${
                  chosenThinking === opt.value
                    ? "border-white/45 bg-white/15 text-white"
                    : "border-white/10 bg-black/40 text-zinc-500 hover:text-zinc-300"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {/* User-triggered Google Lens results (confirmable / rejectable by user) */}
        {reverseSamples.length > 0 && (
          <div className="mt-3 rounded-xl border border-sky-400/20 bg-black/50 p-2.5">
            <div className="mb-1.5 flex items-center justify-between text-[10px]">
              <span className="flex items-center gap-1.5 font-mono uppercase tracking-wider text-sky-200">
                <Images className="h-3 w-3 text-sky-300" />
                <span>Google Lens · On-Demand Results ({reverseSamples.length})</span>
              </span>
              <span className="font-mono text-[9px] text-zinc-400">Manual Match Confirmation</span>
            </div>

            <div className="flex gap-2 overflow-x-auto pb-1">
              {reverseSamples.slice(0, 5).map((sample) => {
                const imgSrc = resolveApiUrl(sample.proxy_url || sample.image_url);
                const isConf = sample.user_decision === "confirmed";
                const isRej = sample.user_decision === "rejected";
                return (
                  <div
                    key={sample.id}
                    className={`w-[188px] shrink-0 rounded-lg border p-1.5 transition-all ${
                      isConf
                        ? "border-emerald-400/55 bg-emerald-500/10"
                        : isRej
                          ? "border-white/5 bg-black/40 opacity-45"
                          : "border-white/12 bg-white/[0.03]"
                    }`}
                  >
                    <div className="relative h-20 w-full overflow-hidden rounded bg-black">
                      <img src={imgSrc} alt={sample.title} className="h-full w-full object-cover" />
                      <span
                        className={`absolute right-1 top-1 rounded px-1.5 py-0.5 font-mono text-[9px] font-semibold ${
                          sample.similarity_score >= 95 || isConf
                            ? "bg-emerald-500/90 text-black"
                            : "bg-black/85 text-zinc-200 border border-white/15"
                        }`}
                      >
                        {sample.similarity_score}%
                      </span>
                    </div>

                    <div className="mt-1 flex items-center justify-between gap-1">
                      <span
                        className="truncate text-[10px] font-medium text-zinc-200"
                        title={sample.extracted_location || sample.title}
                      >
                        {sample.extracted_location || sample.title}
                      </span>
                      {sample.page_url && (
                        <a
                          href={sample.page_url}
                          target="_blank"
                          rel="noreferrer"
                          className="shrink-0 text-zinc-400 hover:text-white"
                          title="Open web source"
                        >
                          <ExternalLink className="h-2.5 w-2.5" />
                        </a>
                      )}
                    </div>

                    <div className="mt-1.5 grid grid-cols-2 gap-1">
                      <button
                        type="button"
                        onClick={() =>
                          onDecideReverseSample(sample.id, isConf ? "pending" : "confirmed")
                        }
                        className={`flex items-center justify-center gap-0.5 rounded border py-0.5 font-mono text-[9px] cursor-pointer ${
                          isConf
                            ? "border-emerald-400/60 bg-emerald-500/25 text-emerald-200 font-semibold"
                            : "border-white/15 bg-white/[0.05] text-zinc-200 hover:bg-white/12"
                        }`}
                        title="Confirm this photo shows the exact same location"
                      >
                        <Check className="h-2.5 w-2.5" />
                        <span>Match</span>
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          onDecideReverseSample(sample.id, isRej ? "pending" : "rejected")
                        }
                        className={`flex items-center justify-center gap-0.5 rounded border py-0.5 font-mono text-[9px] cursor-pointer ${
                          isRej
                            ? "border-white/25 bg-white/15 text-zinc-200"
                            : "border-white/10 bg-black/50 text-zinc-400 hover:text-zinc-200"
                        }`}
                        title="Dismiss this false match"
                      >
                        <X className="h-2.5 w-2.5" />
                        <span>Ignore</span>
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Actions: Continue in this zone / Tactical Sector <=25km (Cycles 1->2 & 2->3 only) / Exclude & Retry / Lock Final */}
        <div
          className={`mt-3 grid grid-cols-1 gap-2 ${
            canDrawBetweenCycles ? "sm:grid-cols-2 lg:grid-cols-4" : "sm:grid-cols-3"
          }`}
        >
          <button
            type="button"
            onClick={triggerContinue}
            className="flex items-center justify-center gap-1.5 rounded-xl bg-zinc-100 px-3 py-2 text-xs font-semibold text-zinc-950 hover:bg-white transition-colors cursor-pointer"
          >
            <span className="truncate">
              {confirmedSample
                ? `Target confirmed sample`
                : nextStageLabel}
            </span>
            <ArrowRight className="h-3.5 w-3.5 shrink-0" />
          </button>

          {canDrawBetweenCycles && (
            <button
              type="button"
              onClick={() => onToggleBetweenCycleCircleMode(true)}
              className="flex items-center justify-center gap-1.5 rounded-xl border border-emerald-400/45 bg-emerald-500/15 px-3 py-2 text-xs font-semibold text-emerald-200 hover:bg-emerald-500/25 hover:border-emerald-300/65 shadow-[0_0_16px_rgba(16,185,129,0.16)] transition-all cursor-pointer"
              title="Draw a tactical circle (max 25 km) on the globe to lock the next cycle strictly inside it"
            >
              <Radar className="h-3.5 w-3.5 text-emerald-300 shrink-0" />
              <span className="truncate">Draw Sector ≤25km</span>
            </button>
          )}

          <button
            type="button"
            onClick={triggerRetryExclude}
            className="flex items-center justify-center gap-1.5 rounded-xl border border-white/15 bg-white/[0.06] px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-white/[0.12] transition-colors cursor-pointer"
            title="Excludes current candidates and reruns this cycle for new results"
          >
            <Ban className="h-3.5 w-3.5 text-zinc-400 shrink-0" />
            <span className="truncate">Exclude &amp; Retry</span>
          </button>

          <button
            type="button"
            onClick={() => onLockFinal(focusedCandidate?.id ?? null)}
            className="flex items-center justify-center gap-1.5 rounded-xl border border-white/20 bg-white/[0.08] px-3 py-2 text-xs font-medium text-zinc-100 hover:bg-white/[0.15] transition-colors cursor-pointer"
            title="Permanently confirm this location (hides the uncertainty radius)"
          >
            <Lock className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
            <span className="truncate">Final Result</span>
          </button>
        </div>
      </div>
    );
  }

  return null;
}
