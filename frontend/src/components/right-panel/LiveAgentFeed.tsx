import {
  AlertTriangle,
  Bot,
  Camera,
  CheckCircle2,
  Crosshair,
  Images,
  Layers,
  MapPin,
  RefreshCcw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Zap,
} from "lucide-react";
import { useEffect, useRef } from "react";
import type {
  AdversarialAuditReport,
  ArbiterVerdictKind,
  ClueConvergenceZone,
  CycleCritique,
  ExifMetadata,
  GeoZone,
  IntersectionOverlay,
  OverpassQueryRecord,
  ReverseImageSample,
  SSEEvent,
  VisualClue,
  VisualVerificationResult,
  WebSearchRecord,
} from "../../types/geoint";
import { OverpassAccordion, WebSearchAccordion } from "./QueryAccordion";

function verdictBadgeClasses(verdict: ArbiterVerdictKind): string {
  if (verdict === "SUPPORT") {
    return "border-emerald-400/45 bg-emerald-500/18 text-emerald-300";
  }
  if (verdict === "REFUTE") {
    return "border-red-400/50 bg-red-500/18 text-red-300";
  }
  return "border-amber-400/50 bg-amber-500/18 text-amber-200";
}

function parseAuditPayload(payload: Record<string, unknown>): AdversarialAuditReport | null {
  const raw =
    typeof payload.overall_verdict === "string"
      ? payload
      : typeof payload.audit === "object" && payload.audit !== null
        ? (payload.audit as Record<string, unknown>)
        : typeof payload.report === "object" && payload.report !== null
          ? (payload.report as Record<string, unknown>)
          : null;
  if (!raw || typeof raw.overall_verdict !== "string") return null;
  return raw as unknown as AdversarialAuditReport;
}

interface LiveAgentFeedProps {
  events: SSEEvent[];
  selectedClueId: string | null;
  onSelectClue: (clueId: string) => void;
  onSelectCandidate: (candidateId: string) => void;
}

function formatTime(iso: string): string {
  try {
    return new Date(iso).toLocaleTimeString("en-GB", {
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
        <p className="text-xs font-medium text-zinc-400">Multi-Agent Feed Standby</p>
        <p className="mt-1 text-[11px] text-zinc-600 max-w-[260px]">
          Upload a photo on the left to follow every step live.
        </p>
      </div>
    );
  }

  return (
    <div className="flex-1 overflow-y-auto p-3 space-y-2">
      {events.map((ev) => {
        const ts = formatTime(ev.timestamp);

        if (ev.type === "agent_started") {
          const message =
            typeof ev.payload.message === "string" ? ev.payload.message.trim() : "";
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
              {message && (
                <p className="mt-1 rounded-md border border-white/8 bg-black/45 px-2 py-1 font-mono text-[10px] leading-snug text-zinc-300 break-words">
                  {message}
                </p>
              )}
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

        if (ev.type === "exif_extracted") {
          const exif = ev.payload as unknown as ExifMetadata;
          const cameraLabel = [exif.camera_make, exif.camera_model]
            .filter((v): v is string => Boolean(v && v.trim()))
            .join(" ");
          const tagCount = exif.raw_tags ? Object.keys(exif.raw_tags).length : 0;
          const hasGps = exif.gps_lat !== null && exif.gps_lng !== null;
          return (
            <div
              key={ev.event_id}
              className="flex items-center justify-between gap-2 rounded-lg border border-white/10 bg-black/55 px-2.5 py-1.5 text-[10px]"
            >
              <div className="flex items-center gap-1.5 min-w-0">
                <Camera className="h-3 w-3 text-zinc-400 shrink-0" />
                <span className="font-mono text-zinc-200 shrink-0">
                  EXIF {exif.width}×{exif.height}
                </span>
                {cameraLabel && (
                  <span className="truncate text-zinc-400">{cameraLabel}</span>
                )}
              </div>
              <span
                className={`font-mono text-[9px] shrink-0 ${
                  hasGps ? "text-emerald-300" : "text-zinc-400"
                }`}
              >
                {hasGps
                  ? `GPS ${exif.gps_lat!.toFixed(4)}, ${exif.gps_lng!.toFixed(4)}`
                  : exif.has_exif
                    ? `${tagCount} tags`
                    : "No EXIF"}
              </span>
            </div>
          );
        }

        if (ev.type === "model_switched") {
          const rawReason = String(ev.payload.reason ?? "");
          const reasonLabels: Record<string, string> = {
            "429_key_rotated": "Quota 429 → horizontal rotation to next key (same model)",
            "429_model_tier_downgrade": "No keys left on this model → stepping down to lower tier",
            "429_daily_quota_exhausted": "Daily 429 quota reached → stepping down to lower tier",
            "503_key_rotated": "503 overload → horizontal rotation to next key (same model)",
            "503_model_overloaded_skip": "Persistent 503 server overload → 60s pause and failover to healthy tier",
            "503_hedged_race_winner": "Anti-503 hedged race → faster parallel relay selected",
            timeout_temporary_fallback: "Timeout → jumping directly to next model (key quota preserved)",
            empty_response_fallback: "Empty response → failing over to next relay",
            circuit_breaker_relay: "Model on quota cooldown → active relay",
            http_402_insufficient_credits: "Insufficient OpenRouter credits (402) → switching to free Vision model (:free)",
            http_404_key_or_model_error: "Model unavailable (404) → failing over to next relay",
          };
          const reasonText = reasonLabels[rawReason] ?? rawReason;
          return (
            <div
              key={ev.event_id}
              className="rounded-xl border border-white/15 bg-white/[0.03] px-2.5 py-2 text-[11px]"
            >
              <div className="flex items-center justify-between text-zinc-200 font-semibold">
                <span className="flex items-center gap-1.5">
                  <Zap className="h-3.5 w-3.5 text-zinc-300" /> Key / model failover (context preserved)
                </span>
                <span className="font-mono text-[9px] text-zinc-500">{ts}</span>
              </div>
              <div className="mt-1 font-mono text-[10px] text-zinc-200">
                {String(ev.payload.from_model)} → {String(ev.payload.to_model)}
              </div>
              <div className="mt-0.5 font-mono text-[9px] text-zinc-400">
                Reason: {reasonText}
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

        if (ev.type === "reverse_samples_ready") {
          const samples = (ev.payload.samples as ReverseImageSample[] | undefined) ?? [];
          const top = samples[0];
          const exactCount = samples.filter((s) => s.is_exact_match_95 || s.similarity_score >= 95).length;
          return (
            <div
              key={ev.event_id}
              className="rounded-lg border border-white/10 bg-black/55 px-2.5 py-1.5 text-[10px]"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-1.5 font-medium text-zinc-200">
                  <Images className="h-3 w-3 text-zinc-300 shrink-0" />
                  <span>Reverse image samples ({samples.length})</span>
                </span>
                <span
                  className={`rounded px-1.5 py-0.5 font-mono text-[9px] shrink-0 ${
                    exactCount > 0
                      ? "bg-emerald-500/20 text-emerald-300"
                      : "bg-white/[0.06] text-zinc-300"
                  }`}
                >
                  {exactCount > 0
                    ? `${exactCount} match ≥95%`
                    : top
                      ? `Top ${top.similarity_score}%`
                      : "0 matches"}
                </span>
              </div>
              {top && (
                <div className="mt-0.5 truncate text-zinc-400">
                  Best: {top.extracted_location || top.title}
                </div>
              )}
            </div>
          );
        }

        if (ev.type === "intersection_ready") {
          const ov = ev.payload as unknown as IntersectionOverlay;
          const radiusKm =
            typeof ov.parent_radius_m === "number" ? ov.parent_radius_m / 1000 : null;
          return (
            <div
              key={ev.event_id}
              className="flex items-center justify-between gap-2 rounded-lg border border-emerald-400/25 bg-emerald-500/[0.06] px-2.5 py-1.5 text-[10px]"
            >
              <div className="flex items-center gap-1.5 min-w-0">
                <Layers className="h-3 w-3 text-emerald-300 shrink-0" />
                <span className="font-mono text-emerald-200 shrink-0">
                  Venn {ov.max_overlap_count}/{ov.element_count}
                </span>
                <span className="truncate text-zinc-200">{ov.parent_label}</span>
              </div>
              {radiusKm !== null && (
                <span className="font-mono text-[9px] text-zinc-400 shrink-0">
                  ±{radiusKm >= 10 ? Math.round(radiusKm) : radiusKm.toFixed(1)} km
                </span>
              )}
            </div>
          );
        }

        if (ev.type === "map_zone_updated") {
          const zone = ev.payload.zone as GeoZone | undefined;
          const convergence = ev.payload.convergence as ClueConvergenceZone | undefined;
          if (!zone) return null;
          return (
            <div
              key={ev.event_id}
              className="rounded-md border border-orange-500/25 bg-black px-2.5 py-1.5 text-[11px]"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 min-w-0">
                  <MapPin className="h-3 w-3 text-orange-500 shrink-0" />
                  <span className="font-mono text-[9px] uppercase text-orange-400 shrink-0">
                    {zone.level}
                  </span>
                  <span className="text-zinc-200 truncate">{zone.label}</span>
                </div>
                <span className="font-mono text-[9px] text-zinc-500 shrink-0">
                  ±{zone.radius_km} km
                </span>
              </div>
              {convergence && (
                <div className="mt-1 flex flex-wrap items-center gap-1.5 font-mono text-[9px] text-emerald-300/90">
                  <span className="rounded border border-emerald-400/25 bg-emerald-500/10 px-1.5 py-0.5">
                    Convergence {convergence.matched_clues_count}/{convergence.total_zoned_clues} clues ·{" "}
                    {Math.round(convergence.convergence_score * 100)}%
                  </span>
                  <span className="text-zinc-500">±{Math.round(convergence.effective_radius_km)} km</span>
                </div>
              )}
            </div>
          );
        }

        if (ev.type === "candidate_verified") {
          const verif = ev.payload as unknown as VisualVerificationResult;
          const strong = verif.visual_match_score >= 80;
          const hasOsmBev = verif.crossview_osm_score !== null && verif.crossview_osm_score !== undefined;
          const cam = verif.camera_calibration;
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
                <div className="flex items-center gap-1 shrink-0">
                  {hasOsmBev && (
                    <span className="rounded border border-sky-400/35 bg-sky-500/15 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-sky-200">
                      OSM BEV {verif.crossview_osm_score}/100
                    </span>
                  )}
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
              </div>
              {cam && (cam.fov_h_deg !== undefined || cam.pitch_deg !== undefined) && (
                <div className="mt-1 font-mono text-[9px] text-zinc-400">
                  Cam
                  {cam.fov_h_deg !== undefined ? ` FOV ${cam.fov_h_deg.toFixed(1)}°` : ""}
                  {cam.pitch_deg !== undefined ? ` · Pitch ${cam.pitch_deg.toFixed(1)}°` : ""}
                </div>
              )}
              <p className="mt-1 text-[10px] text-zinc-400 leading-snug">
                {verif.street_coverage_found
                  ? verif.geometric_notes || verif.matches[0] || verif.mismatches[0] || "Verification complete."
                  : verif.crossview_osm_notes || verif.satellite_fallback_note}
              </p>
            </button>
          );
        }

        if (ev.type === "adversarial_audit") {
          const audit = parseAuditPayload(ev.payload);
          if (!audit) return null;
          const provPct = Math.round((audit.provenance_verified_ratio ?? 0) * 100);
          const isSupport = audit.overall_verdict === "SUPPORT";
          return (
            <div
              key={ev.event_id}
              className="rounded-xl border border-white/15 bg-white/[0.03] px-2.5 py-2 text-[11px] space-y-1.5"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-1.5 font-semibold text-zinc-100">
                  {isSupport ? (
                    <ShieldCheck className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                  ) : (
                    <ShieldAlert
                      className={`h-3.5 w-3.5 shrink-0 ${
                        audit.overall_verdict === "REFUTE" ? "text-red-400" : "text-amber-300"
                      }`}
                    />
                  )}
                  <span>ACH Adversarial Audit</span>
                </span>
                <span className="font-mono text-[9px] text-zinc-500">
                  C{audit.cycle} · {ts}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-1.5 font-mono text-[9px]">
                <span
                  className={`rounded border px-1.5 py-0.5 font-semibold ${verdictBadgeClasses(
                    audit.overall_verdict
                  )}`}
                >
                  ACH {audit.overall_verdict}
                </span>
                <span className="rounded border border-white/15 bg-black/60 px-1.5 py-0.5 text-zinc-200">
                  Provenance {provPct}%
                </span>
                {audit.model_used && (
                  <span className="rounded border border-white/10 bg-black/50 px-1.5 py-0.5 text-zinc-400 truncate max-w-[140px]">
                    {audit.model_used}
                  </span>
                )}
              </div>

              {audit.hallucination_flags.length > 0 && (
                <div className="rounded-lg border border-red-400/30 bg-red-500/10 px-2 py-1 text-[10px] text-red-200">
                  <div className="font-mono text-[9px] uppercase tracking-wider text-red-300">
                    Hallucination Flags ({audit.hallucination_flags.length})
                  </div>
                  <ul className="mt-0.5 list-disc pl-3.5 space-y-0.5">
                    {audit.hallucination_flags.slice(0, 3).map((flag, idx) => (
                      <li key={idx} className="leading-snug">
                        {flag}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {audit.hypothesis_audits.length > 0 && (
                <div className="space-y-1">
                  {audit.hypothesis_audits.slice(0, 3).map((ha) => (
                    <button
                      key={ha.candidate_id}
                      type="button"
                      onClick={() => onSelectCandidate(ha.candidate_id)}
                      className="flex w-full items-center justify-between gap-2 rounded-md border border-white/8 bg-black/50 px-2 py-1 text-left hover:border-white/25 transition-colors cursor-pointer"
                    >
                      <span className="truncate text-[10px] text-zinc-200">
                        {ha.candidate_name || ha.candidate_id}
                      </span>
                      <div className="flex items-center gap-1 shrink-0 font-mono text-[9px]">
                        <span className="text-zinc-400">{ha.falsification_score}/100</span>
                        <span
                          className={`rounded border px-1 py-0.2 font-semibold ${verdictBadgeClasses(
                            ha.verdict
                          )}`}
                        >
                          {ha.verdict}
                        </span>
                      </div>
                    </button>
                  ))}
                </div>
              )}
            </div>
          );
        }

        if (ev.type === "cycle_refined") {
          const crit = ev.payload as unknown as CycleCritique;
          return (
            <div
              key={ev.event_id}
              className="rounded-lg border border-orange-500/40 bg-orange-500/10 px-2.5 py-2 text-[11px]"
            >
              <div className="flex items-center justify-between gap-2 font-semibold text-orange-400">
                <span className="flex items-center gap-1.5 min-w-0">
                  <RefreshCcw className="h-3.5 w-3.5 shrink-0" />
                  <span className="truncate">
                    Critique loop · Cycle {crit.cycle} → {crit.cycle + 1} (best {crit.best_score}/100)
                  </span>
                </span>
                {crit.arbiter_verdict && (
                  <span
                    className={`rounded border px-1.5 py-0.5 font-mono text-[9px] shrink-0 ${verdictBadgeClasses(
                      crit.arbiter_verdict
                    )}`}
                  >
                    {crit.arbiter_verdict}
                  </span>
                )}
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
                <span>{ev.type === "cancelled" ? "Investigation cancelled" : "Pipeline error"}</span>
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
