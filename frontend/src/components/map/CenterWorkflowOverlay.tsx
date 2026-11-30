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
  Images,
  Layers,
  Loader2,
  Lock,
  Map as MapIcon,
  MapPin,
  Play,
  RotateCcw,
  Sparkles,
  X,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { resolveApiUrl } from "../../config";
import type {
  DrilldownPayload,
  FinalVerdict,
  GeoCandidate,
  InvestigationStatus,
  ModelConfigOverride,
  PredefinedSearchArea,
  ReverseImageSample,
  ThinkingLevel,
  VisualVerificationResult,
} from "../../types/geoint";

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
  reverseSamples: ReverseImageSample[];
  verdict: FinalVerdict | null;
  selectedCandidateId: string | null;
  defaultThinking: ThinkingLevel;
  defaultTimeBudget: number | null;
  baseOverride: ModelConfigOverride;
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
}

const TIME_CHOICES: Array<{ value: number | null; label: string }> = [
  { value: 30, label: "30s" },
  { value: 60, label: "1 min" },
  { value: 120, label: "2 min" },
  { value: 180, label: "3 min" },
  { value: null, label: "Libre" },
];

const THINKING_CHOICES: Array<{ value: ThinkingLevel; label: string }> = [
  { value: "low", label: "Low" },
  { value: "medium", label: "Medium" },
  { value: "high", label: "High" },
  { value: "xhigh", label: "XHigh" },
];

const PIPELINE_STEPS = [
  { id: "ForensicExtractorAgent", label: "Extraction Forensique & Zoom OCR Multi-Crops HD" },
  { id: "GeoHypothesizerAgent", label: "Triangulation OSINT (DDG · Bellingcat OSM · Wikidata)" },
  { id: "StreetImageryVerifierAgent", label: "Street Scout Multi-Angles (Panoramax · Mapillary)" },
  { id: "OrchestratorAgent", label: "Arbitrage du Cycle & Estimation du Rayon" },
] as const;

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
  { cycle: 1, short: "1. Région / Ville" },
  { cycle: 2, short: "2. Quartier / Zone" },
  { cycle: 3, short: "3. Route / Rue exacte" },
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
  reverseSamples,
  verdict,
  selectedCandidateId,
  defaultThinking,
  defaultTimeBudget,
  baseOverride,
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
}: CenterWorkflowOverlayProps) {
  const [chosenBudget, setChosenBudget] = useState<number | null>(defaultTimeBudget);
  const [chosenThinking, setChosenThinking] = useState<ThinkingLevel>(defaultThinking);
  const [nowMs, setNowMs] = useState(() => Date.now());

  useEffect(() => {
    setChosenBudget(defaultTimeBudget);
  }, [defaultTimeBudget]);

  useEffect(() => {
    if (status !== "running" && status !== "queued") return;
    const id = window.setInterval(() => setNowMs(Date.now()), 400);
    return () => window.clearInterval(id);
  }, [status]);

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

  // 1. APRÈS DÉPÔT PHOTO / PILE :
  // - En mode Recherche mondiale : carte centrale classique + raccourci vers Recherche spécifique
  // - En mode Recherche spécifique : barre compacte ancrée en bas pour laisser toute la carte libre au survol !
  if (hasPendingFile && status === "idle") {
    const canLaunchSpecific = !specificSearchMode || predefinedArea !== null;
    const launchLabel = specificSearchMode
      ? predefinedArea
        ? `Lancer le Cycle 2 · Quartier / Zone dans ${predefinedArea.short_name}`
        : "Sélectionne une région ou une ville sur la carte"
      : "Lancer le Cycle 1 · Région / Ville";

    if (specificSearchMode) {
      return (
        <div className="pointer-events-auto absolute bottom-4 left-1/2 z-30 w-[590px] max-w-[calc(100%-24px)] -translate-x-1/2 rounded-2xl ocean-glass border border-sky-400/25 p-3.5 text-zinc-100 shadow-2xl">
          <div className="flex items-center justify-between gap-3 border-b border-white/10 pb-2.5">
            <div className="flex items-center gap-2 min-w-0">
              <div className="flex h-7 w-7 items-center justify-center rounded-lg border border-sky-400/35 bg-sky-500/15 text-sky-200 shrink-0">
                {predefinedArea?.area_type === "city" ? (
                  <MapPin className="h-3.5 w-3.5" />
                ) : (
                  <MapIcon className="h-3.5 w-3.5" />
                )}
              </div>
              <div className="min-w-0">
                <div className="flex items-center gap-1.5">
                  <span className="text-xs font-semibold text-white truncate max-w-[230px]">
                    {filename || "Image chargée"}
                  </span>
                  {photoCount > 1 && (
                    <span className="inline-flex items-center gap-1 rounded bg-white/12 px-1.5 py-0.5 font-mono text-[9px] text-zinc-200 shrink-0">
                      <Layers className="h-2.5 w-2.5" />
                      Pile · {photoCount} photos
                    </span>
                  )}
                </div>
                <div className="mt-0.5 text-[10px] truncate">
                  {predefinedArea ? (
                    <span className="text-emerald-300 font-medium">
                      Zone verrouillée : {predefinedArea.label} (
                      {predefinedArea.area_type === "city" ? "Ville" : "Région"})
                    </span>
                  ) : (
                    <span className="text-sky-200/85">
                      Survole et clique une région/ville sur la carte, ou utilise la barre de recherche en haut.
                    </span>
                  )}
                </div>
              </div>
            </div>
            <button
              type="button"
              onClick={onCancel}
              className="rounded-lg p-1 text-zinc-400 hover:bg-white/10 hover:text-zinc-100 cursor-pointer shrink-0"
              title="Annuler"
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
      <div className="pointer-events-auto absolute left-1/2 top-1/2 z-30 w-[430px] max-w-[calc(100%-32px)] -translate-x-1/2 -translate-y-1/2 rounded-2xl ocean-glass p-5 text-zinc-100">
        <div className="flex items-start justify-between gap-3 border-b border-white/10 pb-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.2em] text-zinc-400">
              <span>Configuration · Cycle 1</span>
              {photoCount > 1 && (
                <span className="inline-flex items-center gap-1 rounded bg-white/12 px-1.5 py-0.5 text-[9px] tracking-normal text-zinc-200">
                  <Layers className="h-2.5 w-2.5" />
                  Pile · {photoCount}
                </span>
              )}
            </div>
            <h2 className="mt-0.5 text-sm font-semibold text-zinc-100 truncate max-w-[320px]">
              {filename || "Image chargée"}
            </h2>
          </div>
          <button
            type="button"
            onClick={onCancel}
            className="rounded-lg p-1 text-zinc-400 hover:bg-white/10 hover:text-zinc-100 cursor-pointer"
            title="Annuler"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-3.5 space-y-4">
          {/* Accès direct vers le mode Recherche Spécifique (Région ou Ville prédéfinie) */}
          <button
            type="button"
            onClick={() => onToggleSpecificSearchMode(true)}
            className="flex w-full items-center justify-between gap-2 rounded-xl border border-sky-400/25 bg-sky-500/10 px-3 py-2 text-left text-[11px] text-sky-100 hover:border-sky-400/50 hover:bg-sky-500/16 transition-all cursor-pointer"
          >
            <div className="flex items-center gap-2 min-w-0">
              <Crosshair className="h-3.5 w-3.5 text-sky-300 shrink-0" />
              <div className="min-w-0">
                <div className="font-medium text-white">Recherche spécifique (Région ou Ville)</div>
                <div className="text-[10px] text-sky-200/80 truncate">
                  {predefinedArea
                    ? `Zone mémorisée : ${predefinedArea.label}`
                    : "Survoler la carte ou rechercher un lieu prédéfini"}
                </div>
              </div>
            </div>
            <ArrowRight className="h-3.5 w-3.5 text-sky-300 shrink-0" />
          </button>

          <div>
            <label className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-zinc-300">
              <Clock className="h-3.5 w-3.5 text-zinc-400" />
              <span>Temps de recherche pour ce cycle</span>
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
              <span>Profondeur de réflexion</span>
            </label>
            <div className="grid grid-cols-4 gap-1.5">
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

  // 2. PENDANT UN CYCLE : Fenêtre de chargement AU MILIEU DE L'ÉCRAN avec les étapes
  if (status === "running" || status === "queued") {
    const elapsedS = startedAtMs ? Math.max(0, (nowMs - startedAtMs) / 1000) : 0;
    const remainingS = activeTimeBudget ? Math.max(0, activeTimeBudget - elapsedS) : null;
    const activeIdx = Math.max(
      0,
      PIPELINE_STEPS.findIndex((s) => s.id === activeAgent)
    );

    return (
      <div className="pointer-events-auto absolute left-1/2 top-1/2 z-30 w-[440px] max-w-[calc(100%-32px)] -translate-x-1/2 -translate-y-1/2 rounded-2xl ocean-glass p-5 text-zinc-100">
        <div className="flex items-center justify-between border-b border-white/10 pb-3">
          <div className="flex items-center gap-2.5">
            <Loader2 className="h-4 w-4 text-zinc-200 animate-spin" />
            <div>
              <div className="font-mono text-[10px] uppercase tracking-[0.2em] text-zinc-400">
                Cycle #{currentCycle} en cours
              </div>
              <div className="text-xs font-semibold text-zinc-100">
                Analyse Multi-Agents GEOINT
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span className="rounded-lg border border-white/15 bg-white/8 px-2.5 py-1 font-mono text-[11px] text-zinc-200">
              {remainingS !== null
                ? remainingS <= 1
                  ? "Finalisation..."
                  : `${formatTimer(remainingS)} rest.`
                : formatTimer(elapsedS)}
            </span>
          </div>
        </div>

        {/* Liste claire des étapes de recherche */}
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
            <div className="truncate text-zinc-300">{activeStep || "Traitement..."}</div>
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

  // 3. ERREUR OU INTERRUPTION DU CYCLE : La fenêtre centrale NE SE FERME PAS et propose de relancer immédiatement
  if (status === "failed" || status === "cancelled") {
    const isCancelled = status === "cancelled";
    return (
      <div className="pointer-events-auto absolute left-1/2 top-1/2 z-30 w-[450px] max-w-[calc(100%-32px)] -translate-x-1/2 -translate-y-1/2 rounded-2xl ocean-glass p-5 text-zinc-100">
        <div className="flex items-start justify-between gap-3 border-b border-white/10 pb-3">
          <div className="flex items-start gap-2.5 min-w-0">
            <AlertTriangle className="mt-0.5 h-4 w-4 text-amber-400 shrink-0" />
            <div className="min-w-0">
              <div className="font-mono text-[10px] uppercase tracking-[0.2em] text-zinc-400">
                {isCancelled ? `Cycle #${currentCycle} interrompu` : `Incident · Cycle #${currentCycle}`}
              </div>
              <div className="mt-0.5 text-sm font-semibold text-zinc-100">
                {isCancelled ? "Recherche mise en pause" : "Le cycle n'a pas pu aller à son terme"}
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={onDismissError}
            className="rounded-lg p-1 text-zinc-400 hover:bg-white/10 hover:text-zinc-100 cursor-pointer"
            title="Revenir"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-3 rounded-xl border border-white/10 bg-black/45 px-3 py-2.5 font-mono text-[11px] leading-relaxed text-zinc-300 break-words">
          {errorMessage || "Réponse interrompue ou délai dépassé auprès du fournisseur IA."}
        </div>

        <div className="mt-3.5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <div className="flex items-center gap-1">
              <span className="font-mono text-[10px] text-zinc-400 mr-1">Durée :</span>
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
              <span>Relancer le Cycle #{currentCycle}</span>
            </button>
            {currentCycle > (specificSearchMode && predefinedArea ? 2 : 1) && (
              <button
                type="button"
                onClick={onStepBackCycle}
                className="flex items-center gap-1 rounded-xl border border-white/15 bg-white/[0.06] px-3 py-2.5 text-xs text-zinc-200 hover:bg-white/[0.12] transition-colors cursor-pointer"
                title={`Revenir au Cycle #${currentCycle - 1}`}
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
              Retour
            </button>
          </div>
        </div>
      </div>
    );
  }

  // 4. FIN D'UN CYCLE (NON VERROUILLÉ) : Options pour Continuer (avec nouveau temps), Exclure & Refaire, ou Verrouiller Final
  if (status === "completed" && !isFinalLocked) {
    if (!focusedCandidate && !verdict) {
      return (
        <div className="pointer-events-auto absolute left-1/2 top-1/2 z-30 w-[420px] max-w-[calc(100%-32px)] -translate-x-1/2 -translate-y-1/2 rounded-2xl ocean-glass p-5 text-zinc-100">
          <div className="font-mono text-[10px] uppercase tracking-[0.2em] text-zinc-400">
            Cycle #{currentCycle} sans candidat retenu
          </div>
          <p className="mt-1.5 text-xs text-zinc-300">
            Aucun point géographique exploitable n&apos;a été consolidé sur ce cycle. Vous pouvez relancer avec davantage de temps.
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
            <span>Relancer le Cycle #{currentCycle}</span>
          </button>
        </div>
      );
    }
    const radiusM = focusedCandidate?.uncertainty_radius_m ?? verdict?.estimated_error_m ?? 12000;
    // En Recherche Spécifique, l'enquête démarre nativement au Cycle 2 (Quartier / Zone + Venn),
    // puis le cycle suivant passe directement au Cycle 3 (Route / Rue exacte + PyTorch Street Hunter).
    const minCycle = specificSearchMode && predefinedArea ? 2 : 1;
    const effectiveStageIndex = currentCycle;
    const currentStageKey: "city" | "district" | "street" =
      effectiveStageIndex <= 1 ? "city" : effectiveStageIndex === 2 ? "district" : "street";
    const nextStage: "district" | "street" = effectiveStageIndex <= 1 ? "district" : "street";
    const nextCycleNum = currentCycle + 1;
    const nextStageLabel =
      nextStage === "district"
        ? `Cycle ${nextCycleNum} · Quartier / Zone`
        : `Cycle ${nextCycleNum} · Route / Rue exacte`;
    const currentStageBadge =
      effectiveStageIndex <= 1
        ? "Étape 1/3 · Région / Ville"
        : effectiveStageIndex === 2
          ? specificSearchMode && predefinedArea
            ? `Étape 2/3 · Quartier / Zone (${predefinedArea.short_name})`
            : "Étape 2/3 · Quartier / Sous-zone"
          : "Étape 3/3 · Route / Emplacement exact";

    const confirmedSample = reverseSamples.find((s) => s.user_decision === "confirmed");

    const triggerContinue = () => {
      if (confirmedSample && confirmedSample.lat !== null && confirmedSample.lng !== null) {
        onRunNextCycle({
          mode: "continue_zone",
          target_stage: "street",
          focus_label: confirmedSample.extracted_location || confirmedSample.title,
          focus_lat: confirmedSample.lat,
          focus_lng: confirmedSample.lng,
          focus_radius_m: 450,
          thinking_level: chosenThinking,
          time_budget_seconds: chosenBudget,
          model_config_override: baseOverride,
        });
        return;
      }

      const lat = focusedCandidate?.lat ?? verdict?.lat ?? 0;
      const lng = focusedCandidate?.lng ?? verdict?.lng ?? 0;
      const label = focusedCandidate
        ? [focusedCandidate.street_hint, focusedCandidate.name, focusedCandidate.city, focusedCandidate.region, focusedCandidate.country]
            .filter(Boolean)
            .join(", ")
        : verdict?.location_label || "Zone cible";

      onRunNextCycle({
        mode: "continue_zone",
        target_stage: nextStage,
        focus_label: label,
        focus_lat: lat,
        focus_lng: lng,
        focus_radius_m:
          nextStage === "district"
            ? Math.max(4000, Math.min(120000, radiusM))
            : Math.max(500, Math.min(6000, radiusM)),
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

    return (
      <div className="pointer-events-auto absolute bottom-4 left-1/2 z-30 w-[590px] max-w-[calc(100%-24px)] -translate-x-1/2 rounded-2xl ocean-glass p-4 text-zinc-100">
        {/* Barre de progression 3 cycles : 1. Région/Ville -> 2. Quartier -> 3. Route/Rue exacte */}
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

        {/* En-tête résultat du cycle + sélecteur candidats #1/#2/#3 */}
        <div className="flex items-start justify-between gap-3 border-b border-white/10 pb-2.5">
          <div className="min-w-0">
            <div className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
              <span>{currentStageBadge}</span>
              {excludedCount > 0 && <span>· {excludedCount} faux lieux exclus</span>}
            </div>
            <div className="mt-0.5 text-sm font-semibold text-white truncate">
              {focusedCandidate ? focusedCandidate.name : verdict?.location_label}
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-zinc-400">
              Rayon d&apos;incertitude : {formatRadius(radiusM)}
              {focusedVerif && focusedVerif.street_coverage_found
                ? ` · Match visuel ${focusedVerif.visual_match_score}%`
                : focusedCandidate
                  ? ` · Confiance ${Math.round(focusedCandidate.prior_confidence * 100)}%`
                  : ""}
            </div>
          </div>

          <div className="flex items-center gap-1 shrink-0">
            {currentCycle > minCycle && (
              <button
                type="button"
                onClick={onStepBackCycle}
                className="flex items-center gap-1 rounded-lg border border-white/15 bg-white/[0.05] px-2 py-1 font-mono text-[10px] text-zinc-200 hover:border-white/35 hover:bg-white/12 transition-all cursor-pointer mr-1"
                title={`Revenir en arrière au Cycle #${currentCycle - 1}`}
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

        {/* Sélecteur de durée + réflexion pour le prochain cycle */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <div className="flex items-center gap-1">
            <span className="font-mono text-[10px] text-zinc-400 mr-1">Durée prochain cycle :</span>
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

        {/* Échantillons de recherche d'image inversée triés par IA (confirmables / rejetables par l'utilisateur) */}
        {reverseSamples.length > 0 && (
          <div className="mt-3 rounded-xl border border-white/10 bg-black/50 p-2.5">
            <div className="mb-1.5 flex items-center justify-between text-[10px]">
              <span className="flex items-center gap-1.5 font-mono uppercase tracking-wider text-zinc-300">
                <Images className="h-3 w-3 text-zinc-400" />
                <span>Recherche Inversée · Échantillons triés par IA ({reverseSamples.length})</span>
              </span>
              <span className="font-mono text-[9px] text-zinc-500">Seuil auto IA &ge; 95%</span>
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
                          title="Ouvrir la source Web"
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
                        title="Confirmer que cette photo montre exactement le même lieu"
                      >
                        <Check className="h-2.5 w-2.5" />
                        <span>Identique</span>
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
                        title="Écarter ce faux sosie"
                      >
                        <X className="h-2.5 w-2.5" />
                        <span>Ignorer</span>
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* 3 Actions : Continuer dans cette zone / Refaire en excluant / Verrouiller résultat final */}
        <div className="mt-3 grid grid-cols-1 sm:grid-cols-3 gap-2">
          <button
            type="button"
            onClick={triggerContinue}
            className="flex items-center justify-center gap-1.5 rounded-xl bg-zinc-100 px-3 py-2 text-xs font-semibold text-zinc-950 hover:bg-white transition-colors cursor-pointer"
          >
            <span className="truncate">
              {confirmedSample
                ? `Cibler l'échantillon confirmé`
                : nextStageLabel}
            </span>
            <ArrowRight className="h-3.5 w-3.5 shrink-0" />
          </button>

          <button
            type="button"
            onClick={triggerRetryExclude}
            className="flex items-center justify-center gap-1.5 rounded-xl border border-white/15 bg-white/[0.06] px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-white/[0.12] transition-colors cursor-pointer"
            title="Exclut les candidats actuels et relance ce cycle vers un nouveau résultat"
          >
            <Ban className="h-3.5 w-3.5 text-zinc-400 shrink-0" />
            <span className="truncate">Exclure &amp; Refaire</span>
          </button>

          <button
            type="button"
            onClick={() => onLockFinal(focusedCandidate?.id ?? null)}
            className="flex items-center justify-center gap-1.5 rounded-xl border border-white/20 bg-white/[0.08] px-3 py-2 text-xs font-medium text-zinc-100 hover:bg-white/[0.15] transition-colors cursor-pointer"
            title="Valider définitivement ce lieu (masque le rayon d'incertitude)"
          >
            <Lock className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
            <span className="truncate">Résultat Final</span>
          </button>
        </div>
      </div>
    );
  }

  return null;
}
