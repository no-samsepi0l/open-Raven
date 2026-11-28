import { Compass, ExternalLink, Globe2, Layers, Map as MapIcon, RotateCw, Satellite } from "lucide-react";
import type { FinalVerdict } from "../../types/geoint";
import type { MapBaseMode } from "./mapStyles";

interface MapHudOverlayProps {
  baseMode: MapBaseMode;
  isGlobe: boolean;
  isFinalLocked: boolean;
  cameraHud: { lat: number; lng: number; zoom: number; pitch: number };
  verdict: FinalVerdict | null;
  onToggleBaseMode: (mode: MapBaseMode) => void;
  onToggleProjection: () => void;
  onReplayCinematicZoom: () => void;
}

export function MapHudOverlay({
  baseMode,
  isGlobe,
  isFinalLocked,
  cameraHud,
  verdict,
  onToggleBaseMode,
  onToggleProjection,
  onReplayCinematicZoom,
}: MapHudOverlayProps) {
  return (
    <>
      {/* HUD Haut-Gauche : Coordonnées argentées sobres façon OceanIR */}
      <div className="pointer-events-none absolute left-3 top-3 z-20 flex flex-col gap-1.5">
        <div className="pointer-events-auto flex items-center gap-2 rounded-xl ocean-glass-subtle px-3 py-1.5">
          <Compass className="h-3.5 w-3.5 text-zinc-300" />
          <span className="font-mono text-[11px] text-zinc-200">
            {cameraHud.lat.toFixed(5)}°, {cameraHud.lng.toFixed(5)}°
          </span>
          <span className="text-zinc-700">|</span>
          <span className="font-mono text-[10px] text-zinc-400">
            Z {cameraHud.zoom.toFixed(1)} · P {Math.round(cameraHud.pitch)}°
          </span>
        </div>

        {isFinalLocked && verdict && (
          <div className="pointer-events-auto max-w-xs rounded-xl ocean-glass px-3 py-2">
            <div className="flex items-center gap-2">
              <span className="h-2 w-2 rounded-full bg-emerald-400" />
              <div className="min-w-0">
                <div className="text-xs font-semibold text-white truncate">
                  {verdict.location_label}
                </div>
                <div className="font-mono text-[10px] text-zinc-400">
                  {verdict.lat.toFixed(5)}, {verdict.lng.toFixed(5)} · Confiance {verdict.confidence_score}%
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* HUD Haut-Droite : Switch OceanIR / Satellite + 3D / 2D */}
      <div className="absolute right-3 top-3 z-20 flex flex-col items-end gap-1.5">
        <div className="flex items-center gap-1 rounded-xl ocean-glass-subtle p-1">
          <button
            type="button"
            onClick={() => onToggleBaseMode("dark")}
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
              baseMode === "dark"
                ? "bg-white/15 text-white border border-white/25"
                : "text-zinc-400 hover:text-zinc-200 border border-transparent"
            }`}
          >
            <Layers className="h-3.5 w-3.5" />
            <span>OceanIR</span>
          </button>
          <button
            type="button"
            onClick={() => onToggleBaseMode("satellite")}
            className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
              baseMode === "satellite"
                ? "bg-white/15 text-white border border-white/25"
                : "text-zinc-400 hover:text-zinc-200 border border-transparent"
            }`}
          >
            <Satellite className="h-3.5 w-3.5" />
            <span>Satellite</span>
          </button>

          <div className="mx-0.5 h-4 w-px bg-white/10" />

          <button
            type="button"
            onClick={onToggleProjection}
            className="flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-mono text-zinc-300 hover:bg-white/10 transition-colors cursor-pointer"
          >
            {isGlobe ? <Globe2 className="h-3.5 w-3.5 text-zinc-200" /> : <MapIcon className="h-3.5 w-3.5 text-zinc-400" />}
            <span>{isGlobe ? "3D" : "2D"}</span>
          </button>
        </div>

        {isFinalLocked && verdict && (
          <button
            type="button"
            onClick={onReplayCinematicZoom}
            className="flex items-center gap-1.5 rounded-xl ocean-glass-subtle px-2.5 py-1.5 font-mono text-[10px] text-zinc-200 hover:bg-white/10 transition-colors cursor-pointer"
          >
            <RotateCw className="h-3 w-3" />
            <span>Rejouer Zoom</span>
          </button>
        )}
      </div>

      {/* Barre Basse de liens externes affichée une fois le résultat final verrouillé */}
      {isFinalLocked && verdict && (
        <div className="absolute bottom-4 left-1/2 z-20 -translate-x-1/2 flex flex-wrap items-center justify-center gap-1.5 rounded-2xl ocean-glass px-3 py-1.5">
          {[
            { label: "Street View", href: verdict.verification_links.google_street_view },
            { label: "Google Maps", href: verdict.verification_links.google_maps },
            { label: "OpenStreetMap", href: verdict.verification_links.openstreetmap },
            { label: "Panoramax", href: verdict.verification_links.panoramax },
            { label: "Mapillary", href: verdict.verification_links.mapillary },
          ].map((link) => (
            <a
              key={link.label}
              href={link.href}
              target="_blank"
              rel="noreferrer"
              className="flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1 text-[11px] font-medium text-zinc-200 hover:border-white/30 hover:bg-white/12 transition-colors"
            >
              <span>{link.label}</span>
              <ExternalLink className="h-3 w-3 opacity-70" />
            </a>
          ))}
        </div>
      )}
    </>
  );
}
