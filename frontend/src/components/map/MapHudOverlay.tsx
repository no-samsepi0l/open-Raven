import { Compass, ExternalLink, Eye, EyeOff, Globe2, Layers, Map as MapIcon, Mountain, RotateCw, Satellite } from "lucide-react";
import { useState } from "react";
import type { FinalVerdict, GlobalPlaceResult, IntersectionOverlay } from "../../types/geoint";
import { GlobalGlobeSearch } from "./GlobalGlobeSearch";
import type { MapBaseMode } from "./mapStyles";

interface MapHudOverlayProps {
  baseMode: MapBaseMode;
  isGlobe: boolean;
  showRelief: boolean;
  isFinalLocked: boolean;
  cameraHud: { lat: number; lng: number; zoom: number; pitch: number };
  verdict: FinalVerdict | null;
  intersectionOverlay: IntersectionOverlay | null;
  showVennZones: boolean;
  explorePin: { label: string; lat: number; lng: number } | null;
  onToggleVennZones: () => void;
  onToggleBaseMode: (mode: MapBaseMode) => void;
  onToggleRelief: () => void;
  onToggleProjection: () => void;
  onSelectGlobalPlace: (place: GlobalPlaceResult) => void;
  onClearExplorePin: () => void;
  onReplayCinematicZoom: () => void;
}

export function MapHudOverlay({
  baseMode,
  isGlobe,
  showRelief,
  isFinalLocked,
  cameraHud,
  verdict,
  intersectionOverlay,
  showVennZones,
  explorePin,
  onToggleVennZones,
  onToggleBaseMode,
  onToggleRelief,
  onToggleProjection,
  onSelectGlobalPlace,
  onClearExplorePin,
  onReplayCinematicZoom,
}: MapHudOverlayProps) {
  const [legendExpanded, setLegendExpanded] = useState(false);

  return (
    <>
      {/* Top-Left HUD: Minimalist tactical coordinates + Global Globe Search */}
      <div className="pointer-events-none absolute left-3 top-3 z-20 flex flex-col gap-1.5">
        <div className="pointer-events-auto flex items-center gap-2 rounded-xl raven-glass-subtle px-3 py-1.5">
          <Compass className="h-3.5 w-3.5 text-zinc-300" />
          <span className="font-mono text-[11px] text-zinc-200">
            {cameraHud.lat.toFixed(5)}°, {cameraHud.lng.toFixed(5)}°
          </span>
          <span className="text-zinc-700">|</span>
          <span className="font-mono text-[10px] text-zinc-400">
            Z {cameraHud.zoom.toFixed(1)} · P {Math.round(cameraHud.pitch)}°
          </span>
        </div>

        <GlobalGlobeSearch
          activePin={explorePin}
          onSelectPlace={onSelectGlobalPlace}
          onClearPin={onClearExplorePin}
        />

        {!isFinalLocked && intersectionOverlay && intersectionOverlay.element_count > 0 && (
          <div className="pointer-events-auto max-w-xs rounded-xl raven-glass-subtle px-2.5 py-2 text-[10px]">
            <div className="flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => setLegendExpanded((e) => !e)}
                className="flex items-center gap-1.5 font-mono text-zinc-200 hover:text-white cursor-pointer"
                title="Show list of zones per element"
              >
                <span className="flex items-center gap-1">
                  <span className="h-2 w-2 rounded-full border border-dashed border-zinc-300" />
                  <span className="h-2 w-2 rounded-full bg-emerald-500/45" />
                  <span className="h-2 w-2 rounded-full bg-emerald-400 ring-1 ring-emerald-300/60" />
                </span>
                <span>
                  Intersection {intersectionOverlay.max_overlap_count}/{intersectionOverlay.element_count} elem.
                </span>
              </button>
              <button
                type="button"
                onClick={onToggleVennZones}
                className={`flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[9px] transition-colors cursor-pointer ${
                  showVennZones
                    ? "border-emerald-400/45 bg-emerald-500/20 text-emerald-200 hover:bg-emerald-500/30"
                    : "border-white/15 bg-white/[0.05] text-zinc-300 hover:bg-white/12 hover:text-white"
                }`}
                title={showVennZones ? "Hide measured Venn diagram on map" : "Show measured Venn diagram on map"}
              >
                {showVennZones ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
                <span>{showVennZones ? "Venn ON" : "Venn OFF"}</span>
              </button>
            </div>

            {legendExpanded && (
              <div className="mt-2 space-y-1 border-t border-white/10 pt-1.5 max-h-40 overflow-y-auto">
                <div className="flex items-center gap-3 font-mono text-[9px] text-zinc-400 pb-0.5">
                  <span className="flex items-center gap-1"><span className="h-2 w-2 rounded-full border border-dashed border-zinc-300" />Element</span>
                  <span className="flex items-center gap-1"><span className="h-1.5 w-1.5 rounded-full bg-emerald-500/45" />Partial</span>
                  <span className="flex items-center gap-1"><span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />Exact intersection</span>
                </div>
                {intersectionOverlay.elements.map((el) => (
                  <div key={el.index} className="flex items-center gap-1.5 text-[10px] text-zinc-300">
                    <span className="font-mono text-emerald-300 shrink-0">#{el.index}</span>
                    <span className="truncate">{el.label}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {isFinalLocked && verdict && (
          <div className="pointer-events-auto max-w-xs rounded-xl raven-glass px-3 py-2">
            <div className="flex items-center gap-2">
              <span className="h-2 w-2 rounded-full bg-emerald-400" />
              <div className="min-w-0">
                <div className="text-xs font-semibold text-white truncate">
                  {verdict.location_label}
                </div>
                <div className="font-mono text-[10px] text-zinc-400">
                  {verdict.lat.toFixed(5)}, {verdict.lng.toFixed(5)} · Confidence {verdict.confidence_score}%
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Top-Right HUD: Tactical / Satellite + Dark Mountain Relief + 3D / 2D Switch */}
      <div className="absolute right-3 top-3 z-20 flex flex-col items-end gap-1.5">
        <div className="flex items-center gap-1 rounded-xl raven-glass-subtle p-1">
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
            <span>Tactical</span>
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
            onClick={onToggleRelief}
            className={`flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
              showRelief
                ? "bg-white/15 text-white border border-white/25"
                : "text-zinc-400 hover:text-zinc-200 border border-transparent"
            }`}
            title={showRelief ? "Disable dark 3D mountain relief" : "Enable dark 3D mountain relief"}
          >
            <Mountain className="h-3.5 w-3.5" />
            <span>Relief</span>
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
            className="flex items-center gap-1.5 rounded-xl raven-glass-subtle px-2.5 py-1.5 font-mono text-[10px] text-zinc-200 hover:bg-white/10 transition-colors cursor-pointer"
          >
            <RotateCw className="h-3 w-3" />
            <span>Replay Zoom</span>
          </button>
        )}
      </div>

      {/* Bottom bar of external links displayed once the final result is locked */}
      {isFinalLocked && verdict && (
        <div className="absolute bottom-4 left-1/2 z-20 -translate-x-1/2 flex flex-wrap items-center justify-center gap-1.5 rounded-2xl raven-glass px-3 py-1.5">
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
