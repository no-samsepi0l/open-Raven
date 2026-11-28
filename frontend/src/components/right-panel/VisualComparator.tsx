import { Check, Columns2, ExternalLink, Satellite, Sliders, X } from "lucide-react";
import { useState } from "react";
import { resolveApiUrl } from "../../config";
import type { GeoCandidate, VisualVerificationResult } from "../../types/geoint";

interface VisualComparatorProps {
  targetImageUrl: string | null;
  candidates: GeoCandidate[];
  verifications: VisualVerificationResult[];
  selectedCandidateId: string | null;
  onSelectCandidate: (candidateId: string) => void;
}

function buildEsriSatelliteTileUrl(lat: number, lng: number, zoom = 18): string {
  const n = Math.pow(2, zoom);
  const x = Math.floor(((lng + 180) / 360) * n);
  const latRad = (lat * Math.PI) / 180;
  const y = Math.floor(((1 - Math.log(Math.tan(latRad) + 1 / Math.cos(latRad)) / Math.PI) / 2) * n);
  return `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/${zoom}/${y}/${x}`;
}

export function VisualComparator({
  targetImageUrl,
  candidates,
  verifications,
  selectedCandidateId,
  onSelectCandidate,
}: VisualComparatorProps) {
  const [mode, setMode] = useState<"side" | "slider">("side");
  const [sliderPos, setSliderPos] = useState(50);

  const activeVerif =
    verifications.find((v) => v.candidate_id === selectedCandidateId) ??
    [...verifications].sort((a, b) => b.visual_match_score - a.visual_match_score)[0] ??
    null;

  const activeCand = activeVerif
    ? candidates.find((c) => c.id === activeVerif.candidate_id) ?? null
    : candidates[0] ?? null;

  if (!targetImageUrl || !activeVerif) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center p-6 text-center text-zinc-500">
        <Columns2 className="mb-2.5 h-8 w-8 text-zinc-800" />
        <p className="text-xs font-medium text-zinc-400">Comparateur Visuel Street-Level</p>
        <p className="mt-1 text-[11px] text-zinc-600 max-w-[260px]">
          Les photos Panoramax, Mapillary et Wikimedia (ou l&apos;aperçu satellite) apparaîtront ici.
        </p>
      </div>
    );
  }

  const bestPhoto = activeVerif.best_photo;
  const streetImgSrc = bestPhoto ? resolveApiUrl(bestPhoto.proxy_url || bestPhoto.image_url) : null;
  const score = activeVerif.visual_match_score;
  const scoreColor =
    score >= 80
      ? "text-emerald-400 border-emerald-500/45 bg-emerald-500/15"
      : score >= 45
        ? "text-orange-400 border-orange-500/45 bg-orange-500/15"
        : "text-red-400 border-red-500/45 bg-red-500/12";

  return (
    <div className="flex flex-1 flex-col overflow-y-auto p-3 space-y-3">
      {verifications.length > 1 && (
        <div className="flex flex-wrap gap-1">
          {verifications.map((v) => {
            const c = candidates.find((x) => x.id === v.candidate_id);
            const isSel = v.candidate_id === activeVerif.candidate_id;
            return (
              <button
                key={v.candidate_id}
                type="button"
                onClick={() => onSelectCandidate(v.candidate_id)}
                className={`rounded border px-2 py-0.5 font-mono text-[10px] transition-colors cursor-pointer ${
                  isSel
                    ? "border-orange-500/55 bg-orange-500/15 text-orange-300"
                    : "border-white/8 bg-black text-zinc-400 hover:text-zinc-200"
                }`}
              >
                #{c?.rank ?? "?"} (C{v.cycle}) · {v.street_coverage_found ? `${v.visual_match_score}%` : "Sat"}
              </button>
            );
          })}
        </div>
      )}

      <div className="flex items-center justify-between gap-2">
        <div>
          <div className="text-xs font-semibold text-zinc-100">
            {activeCand ? activeCand.name : activeVerif.candidate_id}
          </div>
          {activeCand?.street_hint && (
            <div className="font-mono text-[10px] text-orange-400">{activeCand.street_hint}</div>
          )}
        </div>
        <div className={`rounded-md border px-2 py-1 font-mono text-xs font-bold ${scoreColor}`}>
          {score}/100
        </div>
      </div>

      {activeVerif.street_coverage_found && streetImgSrc ? (
        <>
          <div className="flex items-center justify-between">
            <div className="flex rounded-md border border-white/10 bg-black p-0.5 text-[10px]">
              <button
                type="button"
                onClick={() => setMode("side")}
                className={`flex items-center gap-1 rounded px-2 py-1 cursor-pointer ${
                  mode === "side" ? "bg-orange-500/20 text-orange-300" : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <Columns2 className="h-3 w-3" />
                <span>Côte à côte</span>
              </button>
              <button
                type="button"
                onClick={() => setMode("slider")}
                className={`flex items-center gap-1 rounded px-2 py-1 cursor-pointer ${
                  mode === "slider" ? "bg-orange-500/20 text-orange-300" : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <Sliders className="h-3 w-3" />
                <span>Slider</span>
              </button>
            </div>

            {bestPhoto?.viewer_url && (
              <a
                href={bestPhoto.viewer_url}
                target="_blank"
                rel="noreferrer"
                className="flex items-center gap-1 font-mono text-[10px] text-emerald-400 hover:underline"
              >
                <span>{bestPhoto.provider}</span>
                <ExternalLink className="h-3 w-3" />
              </a>
            )}
          </div>

          {mode === "side" ? (
            <div className="grid grid-cols-2 gap-1.5">
              <div className="relative overflow-hidden rounded-lg border border-white/10 bg-black aspect-[4/3]">
                <img src={targetImageUrl} alt="Cible" className="h-full w-full object-cover" />
                <span className="absolute left-1.5 top-1.5 rounded bg-black/85 px-1.5 py-0.5 font-mono text-[9px] text-orange-400">
                  CIBLE
                </span>
              </div>
              <div className="relative overflow-hidden rounded-lg border border-white/10 bg-black aspect-[4/3]">
                <img src={streetImgSrc} alt="Preuve street-level" className="h-full w-full object-cover" />
                <span className="absolute left-1.5 top-1.5 rounded bg-black/85 px-1.5 py-0.5 font-mono text-[9px] text-emerald-400 uppercase">
                  {bestPhoto?.provider} · {bestPhoto?.distance_m}m
                </span>
              </div>
            </div>
          ) : (
            <div className="space-y-1.5">
              <div className="relative overflow-hidden rounded-lg border border-white/10 bg-black aspect-[4/3] select-none">
                <img
                  src={streetImgSrc}
                  alt="Street-level"
                  className="absolute inset-0 h-full w-full object-cover"
                />
                <div style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }} className="absolute inset-0">
                  <img src={targetImageUrl} alt="Cible" className="h-full w-full object-cover" />
                </div>
                <div
                  style={{ left: `${sliderPos}%` }}
                  className="pointer-events-none absolute inset-y-0 w-0.5 bg-orange-500 shadow-[0_0_10px_#f97316]"
                />
                <span className="absolute left-2 top-2 rounded bg-black/85 px-1.5 py-0.5 font-mono text-[9px] text-orange-400">
                  CIBLE
                </span>
                <span className="absolute right-2 top-2 rounded bg-black/85 px-1.5 py-0.5 font-mono text-[9px] text-emerald-400 uppercase">
                  {bestPhoto?.provider}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                value={sliderPos}
                onChange={(e) => setSliderPos(Number(e.target.value))}
                className="w-full accent-orange-500 cursor-ew-resize"
              />
            </div>
          )}
        </>
      ) : (
        <div className="rounded-lg border border-orange-500/35 bg-orange-500/8 p-2.5 space-y-2">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold text-orange-400">
            <Satellite className="h-3.5 w-3.5" />
            <span>Hors couverture street-level — Aperçu Satellite Esri</span>
          </div>
          {activeCand && (
            <div className="relative overflow-hidden rounded-md border border-white/10 aspect-[16/10] bg-black">
              <img
                src={buildEsriSatelliteTileUrl(activeCand.lat, activeCand.lng, 17)}
                alt="Vue satellite Esri"
                className="h-full w-full object-cover"
              />
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
                <div className="h-6 w-6 rounded-full border-2 border-red-500 bg-red-500/20" />
              </div>
            </div>
          )}
          <p className="text-[11px] text-zinc-300 leading-snug">{activeVerif.satellite_fallback_note}</p>
        </div>
      )}

      {activeVerif.matches.length > 0 && (
        <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/8 p-2.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-emerald-400 mb-1">
            Concordances géométriques
          </div>
          <ul className="space-y-1 text-[11px] text-zinc-200">
            {activeVerif.matches.map((m, i) => (
              <li key={i} className="flex items-start gap-1.5">
                <Check className="h-3.5 w-3.5 text-emerald-400 shrink-0 mt-0.5" />
                <span>{m}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {activeVerif.mismatches.length > 0 && (
        <div className="rounded-lg border border-red-500/30 bg-red-500/8 p-2.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-red-400 mb-1">
            Discordances relevées
          </div>
          <ul className="space-y-1 text-[11px] text-zinc-300">
            {activeVerif.mismatches.map((m, i) => (
              <li key={i} className="flex items-start gap-1.5">
                <X className="h-3.5 w-3.5 text-red-400 shrink-0 mt-0.5" />
                <span>{m}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {activeVerif.geometric_notes && (
        <div className="rounded-md border border-white/8 bg-black p-2 font-mono text-[10px] text-zinc-400 leading-relaxed">
          {activeVerif.geometric_notes}
        </div>
      )}
    </div>
  );
}
