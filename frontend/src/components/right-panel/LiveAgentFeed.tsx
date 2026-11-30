import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  Crosshair,
  MapPin,
  RefreshCcw,
  Sparkles,
  Zap,
} from "lucide-react";
import { useEffect, useRef } from "react";
import type {
  CycleCritique,
  GeoZone,
  OverpassQueryRecord,
  SSEEvent,
  VisualClue,
  VisualVerificationResult,
  WebSearchRecord,
} from "../../types/geoint";
import { OverpassAccordion, WebSearchAccordion } from "./QueryAccordion";

interface LiveAgentFeedProps {
  events: SSEEvent[];
  selectedClueId: string | null;
  onSelectClue: (clueId: string) => void;
  onSelectCandidate: (candidateId: string) => void;
}

function formatTime(iso: string): string {
  try {
    return new Date(iso).toLocaleTimeString("fr-FR", {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return "";
  }
}

export function LiveAgentFeed({
  events,
  selectedClueId,
  onSelectClue,
  onSelectCandidate,
}: LiveAgentFeedProps) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [events.length]);

  if (events.length === 0) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center p-6 text-center text-zinc-500">
        <Bot className="mb-2.5 h-8 w-8 text-zinc-800" />
        <p className="text-xs font-medium text-zinc-400">Flux Multi-Agents en attente</p>
        <p className="mt-1 text-[11px] text-zinc-600 max-w-[260px]">
          Importe une photo à gauche pour suivre chaque étape en direct.
        </p>
      </div>
    );
  }

  return (
    <div className="flex-1 overflow-y-auto p-3 space-y-2">
      {events.map((ev) => {
        const ts = formatTime(ev.timestamp);

        if (ev.type === "agent_started") {
          return (
            <div
              key={ev.event_id}
              className="rounded-xl border border-white/15 bg-white/[0.04] px-2.5 py-2 text-xs"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 font-semibold text-zinc-100">
                  <Sparkles className="h-3.5 w-3.5 text-zinc-300" />
                  <span>{ev.agent}</span>
                </div>
                <span className="font-mono text-[9px] text-zinc-500">
                  C{ev.cycle} · {ts}
                </span>
              </div>
              <div className="mt-0.5 text-[11px] font-medium text-zinc-200">
                {String(ev.payload.step || "")}
              </div>
              <div className="mt-1 flex flex-wrap gap-1.5 font-mono text-[9px]">
                {Boolean(ev.payload.model) && (
                  <span className="rounded bg-black/70 px-1.5 py-0.5 text-zinc-200 border border-white/15">
                    {String(ev.payload.model)}
                  </span>
                )}
                {Boolean(ev.payload.thinking_level) && (
                  <span className="rounded bg-black/70 px-1.5 py-0.5 text-zinc-400 border border-white/10">
                    thinking:{String(ev.payload.thinking_level)}
                  </span>
                )}
              </div>
            </div>
          );
        }

        if (ev.type === "model_switched") {
          const rawReason = String(ev.payload.reason ?? "");
          const reasonLabels: Record<string, string> = {
            "429_key_rotated": "Quota 429 → bascule horizontale sur la clé suivante (même modèle)",
            "429_model_tier_downgrade": "Plus de clé disponible sur ce modèle → palier inférieur",
            "429_daily_quota_exhausted": "Quota journalier 429 atteint → palier inférieur",
            "503_key_rotated": "Surcharge 503 → bascule horizontale sur la clé suivante (même modèle)",
            "503_model_overloaded_skip": "Surcharge serveur 503 persistante → pause 60s et relais vers palier sain",
            "503_hedged_race_winner": "Course anti-503 → relais parallèle plus rapide retenu",
            timeout_temporary_fallback: "Timeout → saut direct au modèle suivant (quota clé préservé)",
            empty_response_fallback: "Réponse vide → bascule sur le relais suivant",
            circuit_breaker_relay: "Modèle en cooldown quota → relais actif",
            http_402_insufficient_credits: "Crédit OpenRouter insuffisant (402) → bascule vers modèle Vision gratuit (:free)",
            http_404_key_or_model_error: "Modèle indisponible (404) → bascule vers le relais suivant",
          };
          const reasonText = reasonLabels[rawReason] ?? rawReason;
          return (
            <div
              key={ev.event_id}
              className="rounded-xl border border-white/15 bg-white/[0.03] px-2.5 py-2 text-[11px]"
            >
              <div className="flex items-center justify-between text-zinc-200 font-semibold">
                <span className="flex items-center gap-1.5">
                  <Zap className="h-3.5 w-3.5 text-zinc-300" /> Bascule clé / modèle (contexte conservé)
                </span>
                <span className="font-mono text-[9px] text-zinc-500">{ts}</span>
              </div>
              <div className="mt-1 font-mono text-[10px] text-zinc-200">
                {String(ev.payload.from_model)} → {String(ev.payload.to_model)}
              </div>
              <div className="mt-0.5 font-mono text-[9px] text-zinc-400">
                Raison : {reasonText}
              </div>
            </div>
          );
        }

        if (ev.type === "clue_detected") {
          const clue = ev.payload as unknown as VisualClue;
          const active = clue.id === selectedClueId;
          const zCount = clue.regional_zones?.length ?? 0;
          return (
            <button
              key={ev.event_id}
              type="button"
              onClick={() => onSelectClue(clue.id)}
              className={`w-full rounded-lg border px-2.5 py-1.5 text-left transition-colors cursor-pointer ${
                active
                  ? "border-white/50 bg-white/12"
                  : "border-white/8 bg-black/60 hover:border-white/25 hover:bg-white/[0.04]"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-100 truncate">
                  <Crosshair className={`h-3 w-3 shrink-0 ${active ? "text-white" : "text-zinc-400"}`} />
                  <span className="truncate">{clue.label}</span>
                </span>
                <span className="font-mono text-[10px] text-zinc-300 shrink-0">
                  {Math.round(clue.confidence * 100)}%{zCount > 0 ? ` · ${zCount}z` : ""}
                </span>
              </div>
              <p className="mt-0.5 text-[10px] text-zinc-400 leading-snug">{clue.geo_implication}</p>
            </button>
          );
        }

        if (ev.type === "web_search") {
          return <WebSearchAccordion key={ev.event_id} record={ev.payload as unknown as WebSearchRecord} />;
        }

        if (ev.type === "overpass_query") {
          return <OverpassAccordion key={ev.event_id} record={ev.payload as unknown as OverpassQueryRecord} />;
        }

        if (ev.type === "map_zone_updated") {
          const zone = ev.payload.zone as GeoZone | undefined;
          if (!zone) return null;
          return (
            <div
              key={ev.event_id}
              className="flex items-center justify-between gap-2 rounded-md border border-orange-500/25 bg-black px-2.5 py-1.5 text-[11px]"
            >
              <div className="flex items-center gap-1.5 min-w-0">
                <MapPin className="h-3 w-3 text-orange-500 shrink-0" />
                <span className="font-mono text-[9px] uppercase text-orange-400 shrink-0">{zone.level}</span>
                <span className="text-zinc-200 truncate">{zone.label}</span>
              </div>
              <span className="font-mono text-[9px] text-zinc-500 shrink-0">±{zone.radius_km} km</span>
            </div>
          );
        }

        if (ev.type === "candidate_verified") {
          const verif = ev.payload as unknown as VisualVerificationResult;
          const strong = verif.visual_match_score >= 80;
          return (
            <button
              key={ev.event_id}
              type="button"
              onClick={() => onSelectCandidate(verif.candidate_id)}
              className={`w-full rounded-md border px-2.5 py-2 text-left transition-colors cursor-pointer ${
                strong
                  ? "border-emerald-500/50 bg-emerald-500/12"
                  : "border-white/10 bg-black hover:border-orange-500/40"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-1.5 font-mono text-[10px] font-semibold text-zinc-100">
                  <CheckCircle2 className={`h-3.5 w-3.5 ${strong ? "text-emerald-400" : "text-orange-400"}`} />
                  {verif.candidate_id}
                </span>
                <span
                  className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                    strong
                      ? "bg-emerald-500/20 text-emerald-400"
                      : verif.street_coverage_found
                        ? "bg-orange-500/20 text-orange-300"
                        : "bg-zinc-900 text-zinc-400"
                  }`}
                >
                  {verif.street_coverage_found ? `${verif.visual_match_score}/100` : "Satellite"}
                </span>
              </div>
              <p className="mt-1 text-[10px] text-zinc-400 leading-snug">
                {verif.street_coverage_found
                  ? verif.geometric_notes || verif.matches[0] || verif.mismatches[0] || "Vérification terminée."
                  : verif.satellite_fallback_note}
              </p>
            </button>
          );
        }

        if (ev.type === "cycle_refined") {
          const crit = ev.payload as unknown as CycleCritique;
          return (
            <div
              key={ev.event_id}
              className="rounded-lg border border-orange-500/40 bg-orange-500/10 px-2.5 py-2 text-[11px]"
            >
              <div className="flex items-center gap-1.5 font-semibold text-orange-400">
                <RefreshCcw className="h-3.5 w-3.5" />
                <span>Boucle critique · Cycle {crit.cycle} → {crit.cycle + 1} (meilleur {crit.best_score}/100)</span>
              </div>
              {crit.refinement_directives.length > 0 && (
                <ul className="mt-1 list-disc pl-4 text-[10px] text-zinc-300 space-y-0.5">
                  {crit.refinement_directives.slice(0, 3).map((d, i) => (
                    <li key={i}>{d}</li>
                  ))}
                </ul>
              )}
            </div>
          );
        }

        if (ev.type === "error" || ev.type === "cancelled") {
          return (
            <div
              key={ev.event_id}
              className="rounded-lg border border-red-500/45 bg-red-500/12 px-2.5 py-2 text-[11px] text-red-200"
            >
              <div className="flex items-center gap-1.5 font-semibold text-red-400">
                <AlertTriangle className="h-3.5 w-3.5" />
                <span>{ev.type === "cancelled" ? "Enquête annulée" : "Erreur pipeline"}</span>
              </div>
              <p className="mt-0.5 text-[10px]">
                {String(ev.payload.message || ev.payload.reason || "")}
              </p>
            </div>
          );
        }

        return null;
      })}
      <div ref={bottomRef} />
    </div>
  );
}
