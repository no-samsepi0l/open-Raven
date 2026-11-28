import {
  ArrowRight,
  Check,
  Copy,
  Crosshair,
  MapPin,
  Navigation,
  ShieldAlert,
  Timer,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type {
  DrilldownPayload,
  FinalVerdict,
  GeoCandidate,
  InvestigationStatus,
  ModelConfigOverride,
  ThinkingLevel,
  VisualVerificationResult,
} from "../../types/geoint";

interface ResultsPanelProps {
  status: InvestigationStatus;
  verdict: FinalVerdict | null;
  candidates: GeoCandidate[];
  verifications: VisualVerificationResult[];
  selectedCandidateId: string | null;
  defaultThinking: ThinkingLevel;
  defaultTimeBudget: number | null;
  modelOverride: ModelConfigOverride;
  onSelectCandidate: (candidateId: string) => void;
  onOpenComparator: (candidateId: string) => void;
  onDrilldown: (payload: DrilldownPayload) => void;
}

const THINKING_OPTIONS: ThinkingLevel[] = ["low", "medium", "high", "xhigh"];
const BUDGET_OPTIONS: Array<{ value: number | null; label: string }> = [
  { value: null, label: "Libre" },
  { value: 30, label: "30s" },
  { value: 60, label: "1m" },
  { value: 120, label: "2m" },
  { value: 300, label: "5m" },
];

export function ResultsPanel({
  status,
  verdict,
  candidates,
  verifications,
  selectedCandidateId,
  defaultThinking,
  defaultTimeBudget,
  modelOverride,
  onSelectCandidate,
  onOpenComparator,
  onDrilldown,
}: ResultsPanelProps) {
  const [copied, setCopied] = useState(false);
  const [targetStage, setTargetStage] = useState<"district" | "street">("district");
  const [thinking, setThinking] = useState<ThinkingLevel>(defaultThinking === "low" ? "high" : defaultThinking);
  const [timeBudget, setTimeBudget] = useState<number | null>(defaultTimeBudget);

  // Déduit automatiquement le palier suivant (Ville -> Quartier -> Rue exacte)
  useEffect(() => {
    if (!verdict) return;
    setTargetStage(verdict.estimated_error_m > 1200 ? "district" : "street");
  }, [verdict]);

  const latestCycleCandidates = useMemo(() => {
    if (candidates.length === 0) return [];
    const maxC = Math.max(...candidates.map((c) => c.cycle));
    return candidates.filter((c) => c.cycle === maxC).sort((a, b) => a.rank - b.rank);
  }, [candidates]);

  const verifByCand = useMemo(() => {
    const m = new Map<string, VisualVerificationResult>();
    for (const v of verifications) m.set(v.candidate_id, v);
    return m;
  }, [verifications]);

  const focusCand =
    latestCycleCandidates.find((c) => c.id === selectedCandidateId) ??
    latestCycleCandidates[0] ??
    null;

  const isRunning = status === "running" || status === "queued";

  if (!verdict && latestCycleCandidates.length === 0) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center p-6 text-center text-zinc-500">
        <Crosshair className="mb-2.5 h-8 w-8 text-zinc-800" />
        <p className="text-xs font-medium text-zinc-400">Aucun résultat pour l&apos;instant</p>
        <p className="mt-1 text-[11px] text-zinc-600 max-w-[260px]">
          Les coordonnées estimées, le classement des 3 candidats et les options d&apos;approfondissement
          (Ville → Quartier → Rue exacte) apparaîtront ici clairement.
        </p>
      </div>
    );
  }

  const handleCopyCoords = () => {
    if (!verdict) return;
    void navigator.clipboard.writeText(`${verdict.lat.toFixed(6)}, ${verdict.lng.toFixed(6)}`);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  const handleLaunchDrilldown = () => {
    const lat = focusCand?.lat ?? verdict?.lat;
    const lng = focusCand?.lng ?? verdict?.lng;
    const label =
      focusCand
        ? [focusCand.street_hint, focusCand.name, focusCand.city, focusCand.country].filter(Boolean).join(", ")
        : verdict?.location_label || "Zone sélectionnée";
    if (lat === undefined || lng === undefined) return;

    const radiusM =
      targetStage === "district"
        ? Math.max(1500, Math.min(12000, verdict?.estimated_error_m ?? 4500))
        : Math.max(400, Math.min(2000, focusCand?.uncertainty_radius_m ?? 1200));

    onDrilldown({
      target_stage: targetStage,
      focus_label: label,
      focus_lat: lat,
      focus_lng: lng,
      focus_radius_m: radiusM,
      thinking_level: thinking,
      time_budget_seconds: timeBudget,
      model_config_override: modelOverride,
    });
  };

  const confColor = (score: number) =>
    score >= 75
      ? "text-emerald-400 border-emerald-500/40 bg-emerald-500/12"
      : score >= 45
        ? "text-orange-400 border-orange-500/40 bg-orange-500/12"
        : "text-red-400 border-red-500/40 bg-red-500/12";

  return (
    <div className="flex-1 overflow-y-auto p-3 space-y-3">
      {/* 1. VERDICT CLAIR & HIÉRARCHISÉ */}
      {verdict && (
        <div className="rounded-xl border border-white/10 bg-black p-3.5 space-y-3">
          {/* Fil d'Ariane Pays -> Ville -> Rue */}
          <div className="flex flex-wrap items-center gap-1 font-mono text-[10px] text-zinc-500">
            <span className="text-zinc-300">{verdict.country}</span>
            {verdict.region && (
              <>
                <span>›</span>
                <span>{verdict.region}</span>
              </>
            )}
            {verdict.city && (
              <>
                <span>›</span>
                <span className="text-orange-400">{verdict.city}</span>
              </>
            )}
            {verdict.address_or_street && (
              <>
                <span>›</span>
                <span className="text-emerald-400 font-semibold">{verdict.address_or_street}</span>
              </>
            )}
          </div>

          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <h2 className="text-sm font-semibold text-zinc-100 leading-snug">
                {verdict.location_label}
              </h2>
              {verdict.address_or_street && (
                <div className="mt-0.5 flex items-center gap-1 text-xs text-emerald-400 font-medium">
                  <MapPin className="h-3.5 w-3.5 shrink-0" />
                  <span>{verdict.address_or_street}</span>
                </div>
              )}
            </div>
          </div>

          {/* 3 indicateurs lisibles côte à côte */}
          <div className="grid grid-cols-3 gap-1.5 font-mono">
            <div className={`rounded-lg border px-2 py-1.5 text-center ${confColor(verdict.confidence_score)}`}>
              <div className="text-[9px] uppercase opacity-75">Confiance</div>
              <div className="text-sm font-bold">{verdict.confidence_score}%</div>
            </div>
            <div className={`rounded-lg border px-2 py-1.5 text-center ${confColor(verdict.visual_match_score)}`}>
              <div className="text-[9px] uppercase opacity-75">Visuel</div>
              <div className="text-sm font-bold">{verdict.visual_match_score}/100</div>
            </div>
            <div className="rounded-lg border border-white/10 bg-[#08080a] px-2 py-1.5 text-center text-zinc-200">
              <div className="text-[9px] uppercase text-zinc-500">Précision</div>
              <div className="text-sm font-bold">±{Math.round(verdict.estimated_error_m)}m</div>
            </div>
          </div>

          {/* Coordonnées copiables */}
          <div className="flex items-center justify-between rounded-lg border border-white/8 bg-[#08080a] px-2.5 py-1.5 font-mono text-[11px]">
            <span className="text-zinc-200">
              {verdict.lat.toFixed(6)}, {verdict.lng.toFixed(6)}
            </span>
            <button
              type="button"
              onClick={handleCopyCoords}
              className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-zinc-400 hover:bg-white/10 hover:text-emerald-400 cursor-pointer"
            >
              {copied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
              <span>{copied ? "Copié" : "Copier"}</span>
            </button>
          </div>

          <p className="text-[11px] text-zinc-300 leading-relaxed">{verdict.summary}</p>

          {verdict.caveats.length > 0 && (
            <div className="rounded-lg border border-red-500/30 bg-red-500/8 px-2.5 py-2 text-[10px] text-red-300 space-y-1">
              {verdict.caveats.slice(0, 2).map((c, i) => (
                <div key={i} className="flex items-start gap-1.5">
                  <ShieldAlert className="h-3.5 w-3.5 shrink-0 mt-0.5 text-red-400" />
                  <span>{c}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* 2. PANNEAU POST-RÉSULTAT : APPROFONDIR DANS UNE RÉGION (VILLE -> QUARTIER -> RUE EXACTE) */}
      {verdict && (
        <div className="rounded-xl border border-orange-500/35 bg-[#080605] p-3.5 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-orange-400">
              <Navigation className="h-3.5 w-3.5" />
              <span>Continuer &amp; Affiner cette zone</span>
            </div>
            <span className="font-mono text-[9px] text-zinc-500">Contexte conservé</span>
          </div>

          <div className="rounded-md border border-white/8 bg-black px-2.5 py-1.5 text-[11px]">
            <span className="text-zinc-500">Zone ciblée : </span>
            <span className="font-medium text-zinc-100">
              {focusCand ? `#${focusCand.rank} ${focusCand.name}` : verdict.location_label}
            </span>
          </div>

          {/* Étape cible : Quartier vs Rue exacte */}
          <div className="grid grid-cols-2 gap-1.5 text-[11px]">
            <button
              type="button"
              onClick={() => setTargetStage("district")}
              className={`rounded-lg border px-2 py-2 text-left transition-colors cursor-pointer ${
                targetStage === "district"
                  ? "border-orange-500 bg-orange-500/18 text-orange-200"
                  : "border-white/10 bg-black text-zinc-400 hover:text-zinc-200"
              }`}
            >
              <div className="font-semibold">1. Trouver le Quartier</div>
              <div className="text-[10px] opacity-75">Cible la ville / région</div>
            </button>
            <button
              type="button"
              onClick={() => setTargetStage("street")}
              className={`rounded-lg border px-2 py-2 text-left transition-colors cursor-pointer ${
                targetStage === "street"
                  ? "border-emerald-500 bg-emerald-500/18 text-emerald-200"
                  : "border-white/10 bg-black text-zinc-400 hover:text-zinc-200"
              }`}
            >
              <div className="font-semibold">2. Trouver la Rue</div>
              <div className="text-[10px] opacity-75">Overpass + Street Scout</div>
            </button>
          </div>

          {/* Choix niveau de réflexion post-résultat */}
          <div>
            <div className="mb-1 text-[10px] font-medium text-zinc-400">Niveau de réflexion</div>
            <div className="grid grid-cols-4 gap-1">
              {THINKING_OPTIONS.map((lvl) => (
                <button
                  key={lvl}
                  type="button"
                  onClick={() => setThinking(lvl)}
                  className={`rounded border py-1 font-mono text-[10px] uppercase transition-colors cursor-pointer ${
                    thinking === lvl
                      ? "border-orange-500/65 bg-orange-500/20 text-orange-200"
                      : "border-white/10 bg-black text-zinc-500 hover:text-zinc-200"
                  }`}
                >
                  {lvl}
                </button>
              ))}
            </div>
          </div>

          {/* Choix temps imparti post-résultat */}
          <div>
            <div className="mb-1 flex items-center gap-1 text-[10px] font-medium text-zinc-400">
              <Timer className="h-3 w-3 text-orange-400" />
              <span>Temps imparti</span>
            </div>
            <div className="grid grid-cols-5 gap-1">
              {BUDGET_OPTIONS.map((opt) => (
                <button
                  key={String(opt.value)}
                  type="button"
                  onClick={() => setTimeBudget(opt.value)}
                  className={`rounded border py-1 font-mono text-[10px] transition-colors cursor-pointer ${
                    timeBudget === opt.value
                      ? "border-emerald-500/60 bg-emerald-500/20 text-emerald-300"
                      : "border-white/10 bg-black text-zinc-500 hover:text-zinc-200"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <button
            type="button"
            disabled={isRunning}
            onClick={handleLaunchDrilldown}
            className="flex w-full items-center justify-center gap-2 rounded-lg border border-emerald-500/50 bg-emerald-600 px-3 py-2 text-xs font-semibold text-black hover:bg-emerald-500 disabled:opacity-40 transition-colors cursor-pointer"
          >
            <span>
              {targetStage === "district"
                ? "Continuer dans cette région → Quartier"
                : "Rechercher la rue & l'adresse exacte"}
            </span>
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* 3. TOP CANDIDATS CLASSÉS */}
      {latestCycleCandidates.length > 0 && (
        <div className="space-y-2">
          <div className="text-[10px] font-semibold uppercase tracking-widest text-zinc-500 px-0.5">
            Candidats retenus (Clique pour cibler)
          </div>
          {latestCycleCandidates.map((cand) => {
            const v = verifByCand.get(cand.id);
            const isSelected = cand.id === (focusCand?.id ?? selectedCandidateId);
            const confirmed = (v?.visual_match_score ?? 0) >= 80;
            return (
              <div
                key={cand.id}
                onClick={() => onSelectCandidate(cand.id)}
                className={`rounded-lg border p-2.5 transition-colors cursor-pointer ${
                  isSelected
                    ? "border-orange-500/55 bg-[#0d0907]"
                    : "border-white/8 bg-black hover:border-white/20"
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <span
                      className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-full font-mono text-[10px] font-bold ${
                        confirmed
                          ? "bg-emerald-500 text-black"
                          : cand.rank === 1
                            ? "bg-red-500 text-white"
                            : "bg-orange-500 text-black"
                      }`}
                    >
                      {cand.rank}
                    </span>
                    <div className="min-w-0">
                      <div className="text-xs font-medium text-zinc-100 truncate">{cand.name}</div>
                      {cand.street_hint && (
                        <div className="font-mono text-[10px] text-orange-400 truncate">{cand.street_hint}</div>
                      )}
                    </div>
                  </div>
                  <span className="font-mono text-[10px] text-zinc-400 shrink-0">
                    ±{Math.round(cand.uncertainty_radius_m)}m
                  </span>
                </div>

                <div className="mt-1.5 flex items-center justify-between font-mono text-[10px] text-zinc-500">
                  <span>
                    {cand.lat.toFixed(5)}, {cand.lng.toFixed(5)} · {cand.source}
                  </span>
                  {v && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onOpenComparator(cand.id);
                      }}
                      className={`rounded px-1.5 py-0.5 cursor-pointer ${
                        confirmed
                          ? "bg-emerald-500/20 text-emerald-400"
                          : "bg-orange-500/15 text-orange-300 hover:bg-orange-500/25"
                      }`}
                    >
                      {v.street_coverage_found ? `Visuel ${v.visual_match_score}%` : "Voir Satellite"}
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
