import {
  Check,
  Crosshair,
  Globe2,
  Hand,
  Loader2,
  Map as MapIcon,
  MapPin,
  Radar,
  RotateCcw,
  Search,
  X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { searchGeoAreas } from "../../services/api";
import type {
  InvestigationStatus,
  PredefinedSearchArea,
  SearchAreaType,
} from "../../types/geoint";
import {
  TACTICAL_CIRCLE_MAX_KM,
  TACTICAL_CIRCLE_MIN_KM,
  formatCoordPair,
  formatTacticalRadius,
} from "./mapStyles";

const CIRCLE_RADIUS_PRESETS_KM = [1, 5, 10, 25] as const;

interface SpecificSearchOverlayProps {
  status: InvestigationStatus;
  specificSearchMode: boolean;
  hoverScope: SearchAreaType;
  selectedArea: PredefinedSearchArea | null;
  hoveredArea: PredefinedSearchArea | null;
  hoverPendingLabel: string | null;
  isResolvingHover: boolean;
  isCircleDrawArmed: boolean;
  onToggleSpecificMode: (enabled: boolean) => void;
  onChangeHoverScope: (scope: SearchAreaType) => void;
  onSelectArea: (area: PredefinedSearchArea | null) => void;
  onPreviewArea: (area: PredefinedSearchArea | null) => void;
  onSetCircleDrawArmed: (armed: boolean) => void;
  onUpdateCircleRadiusKm: (radiusKm: number) => void;
}

function formatAreaRadius(radiusM: number): string {
  const km = radiusM / 1000;
  return km >= 10 ? `±${Math.round(km)} km` : `±${km.toFixed(1)} km`;
}

export function SpecificSearchOverlay({
  status,
  specificSearchMode,
  hoverScope,
  selectedArea,
  hoveredArea,
  hoverPendingLabel,
  isResolvingHover,
  isCircleDrawArmed,
  onToggleSpecificMode,
  onChangeHoverScope,
  onSelectArea,
  onPreviewArea,
  onSetCircleDrawArmed,
  onUpdateCircleRadiusKm,
}: SpecificSearchOverlayProps) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<PredefinedSearchArea[]>([]);
  const [searching, setSearching] = useState(false);
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  // Close the dropdown when clicking outside the search panel
  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setDropdownOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, []);

  // Real-time autocomplete (250 ms debounce) with clean request cancellation
  useEffect(() => {
    if (!specificSearchMode || status !== "idle" || hoverScope === "circle") return;
    const trimmed = query.trim();
    if (trimmed.length < 2) {
      setResults([]);
      setSearching(false);
      setSearchError(null);
      return;
    }

    const controller = new AbortController();
    setSearching(true);
    setSearchError(null);

    const timer = window.setTimeout(() => {
      void searchGeoAreas(trimmed, "all", controller.signal)
        .then((areas) => {
          // Prioritize results matching the active granularity (Region or City)
          const sorted = [...areas].sort((a, b) => {
            const aMatch = a.area_type === hoverScope ? 0 : 1;
            const bMatch = b.area_type === hoverScope ? 0 : 1;
            return aMatch - bMatch;
          });
          setResults(sorted);
          setDropdownOpen(true);
        })
        .catch((err) => {
          if (err instanceof DOMException && err.name === "AbortError") return;
          setSearchError("Geographic search is temporarily unavailable.");
        })
        .finally(() => {
          if (!controller.signal.aborted) {
            setSearching(false);
          }
        });
    }, 250);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [query, hoverScope, specificSearchMode, status]);

  // During/after an investigation: show a subtle badge if a specific area is locked
  if (status !== "idle") {
    if (!selectedArea) return null;
    return (
      <div className="pointer-events-none absolute left-1/2 top-3 z-20 -translate-x-1/2">
        <div className="pointer-events-auto flex items-center gap-2 rounded-xl raven-glass-subtle border border-emerald-400/30 px-3 py-1.5 text-[11px] text-zinc-100">
          {selectedArea.area_type === "circle" ? (
            <Radar className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
          ) : selectedArea.area_type === "city" ? (
            <MapPin className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
          ) : (
            <MapIcon className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
          )}
          <span className="font-mono text-[10px] uppercase tracking-wider text-emerald-300">
            {selectedArea.area_type === "circle" ? "Tactical AOI" : "Specific Search"}
          </span>
          <span className="text-zinc-600">·</span>
          <span className="font-medium text-white truncate max-w-[260px]">
            {selectedArea.label}
          </span>
        </div>
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      className="pointer-events-none absolute left-1/2 top-3 z-30 flex w-[500px] max-w-[calc(100%-24px)] -translate-x-1/2 flex-col items-center gap-1.5"
    >
      {/* Main toggle: Global Search vs Specific Search */}
      <div className="pointer-events-auto inline-flex items-center gap-1 rounded-xl raven-glass p-1 shadow-xl">
        <button
          type="button"
          onClick={() => onToggleSpecificMode(false)}
          className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-[11px] font-medium transition-all cursor-pointer ${
            !specificSearchMode
              ? "bg-white/15 text-white border border-white/25 shadow-sm"
              : "text-zinc-400 hover:text-zinc-200 border border-transparent"
          }`}
        >
          <Globe2 className="h-3.5 w-3.5" />
          <span>Global Search</span>
        </button>

        <button
          type="button"
          onClick={() => {
            onToggleSpecificMode(true);
            window.setTimeout(() => inputRef.current?.focus(), 60);
          }}
          className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-[11px] font-medium transition-all cursor-pointer ${
            specificSearchMode
              ? "bg-sky-500/20 text-sky-100 border border-sky-400/45 shadow-[0_0_16px_rgba(56,189,248,0.18)]"
              : "text-zinc-400 hover:text-zinc-200 border border-transparent"
          }`}
        >
          <Crosshair className="h-3.5 w-3.5" />
          <span>Specific Search</span>
          {selectedArea && (
            <span className="ml-0.5 rounded bg-emerald-400/20 px-1.5 py-0.5 font-mono text-[9px] text-emerald-300 max-w-[100px] truncate">
              {selectedArea.short_name}
            </span>
          )}
        </button>
      </div>

      {/* Embedded search bar / tactical circle panel shown when "Specific Search" is active */}
      {specificSearchMode && (
        <div
          className={`pointer-events-auto w-full rounded-2xl raven-glass p-2.5 text-zinc-100 shadow-2xl transition-colors ${
            hoverScope === "circle"
              ? "border border-emerald-400/35 shadow-[0_0_28px_rgba(16,185,129,0.14)]"
              : "border border-sky-400/25"
          }`}
        >
          <div className="flex items-center gap-2">
            {/* Region / City / Tactical Circle (<=25 km) granularity switch */}
            <div className="flex items-center rounded-lg border border-white/12 bg-black/60 p-0.5 shrink-0">
              <button
                type="button"
                onClick={() => onChangeHoverScope("region")}
                className={`flex items-center gap-1 rounded-md px-2 py-1 text-[10px] font-medium transition-all cursor-pointer ${
                  hoverScope === "region"
                    ? "bg-sky-500/25 text-sky-100 border border-sky-400/40"
                    : "text-zinc-400 hover:text-zinc-200 border border-transparent"
                }`}
                title="Hover and highlight regions / countries on the map"
              >
                <MapIcon className="h-3 w-3" />
                <span>Region</span>
              </button>
              <button
                type="button"
                onClick={() => onChangeHoverScope("city")}
                className={`flex items-center gap-1 rounded-md px-2 py-1 text-[10px] font-medium transition-all cursor-pointer ${
                  hoverScope === "city"
                    ? "bg-sky-500/25 text-sky-100 border border-sky-400/40"
                    : "text-zinc-400 hover:text-zinc-200 border border-transparent"
                }`}
                title="Hover and highlight cities on the map"
              >
                <MapPin className="h-3 w-3" />
                <span>City</span>
              </button>
              <button
                type="button"
                onClick={() => onChangeHoverScope("circle")}
                className={`flex items-center gap-1 rounded-md px-2 py-1 text-[10px] font-mono font-semibold uppercase tracking-wide transition-all cursor-pointer ${
                  hoverScope === "circle"
                    ? "bg-emerald-500/25 text-emerald-200 border border-emerald-400/50 shadow-[0_0_12px_rgba(16,185,129,0.22)]"
                    : "text-zinc-400 hover:text-emerald-200 border border-transparent"
                }`}
                title="Draw a tactical AOI circle directly on the globe (max 25 km radius)"
              >
                <Radar className="h-3 w-3" />
                <span>Sector ≤25km</span>
              </button>
            </div>

            {hoverScope === "circle" ? (
              <div className="flex flex-1 items-center justify-end gap-1.5 min-w-0">
                <button
                  type="button"
                  onClick={() => onSetCircleDrawArmed(!isCircleDrawArmed)}
                  className={`flex items-center gap-1 rounded-lg border px-2.5 py-1 font-mono text-[10px] uppercase tracking-wider transition-all cursor-pointer ${
                    isCircleDrawArmed
                      ? "border-emerald-400/55 bg-emerald-500/20 text-emerald-200 shadow-[0_0_12px_rgba(16,185,129,0.22)]"
                      : "border-white/15 bg-black/50 text-zinc-300 hover:border-emerald-400/40 hover:text-emerald-200"
                  }`}
                  title={
                    isCircleDrawArmed
                      ? "Drawing armed: click & drag on the globe (switch to Navigate to pan)"
                      : "Switch back to click-and-drag circle drawing"
                  }
                >
                  {isCircleDrawArmed ? (
                    <>
                      <Crosshair className="h-3 w-3 animate-pulse" />
                      <span>Draw Armed</span>
                    </>
                  ) : (
                    <>
                      <Hand className="h-3 w-3" />
                      <span>Navigate</span>
                    </>
                  )}
                </button>
              </div>
            ) : (
              /* Embedded search input for Region / City */
              <div className="relative flex-1 min-w-0">
                <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-400" />
                <input
                  ref={inputRef}
                  type="text"
                  value={query}
                  onFocus={() => {
                    if (results.length > 0) setDropdownOpen(true);
                  }}
                  onChange={(e) => {
                    setQuery(e.target.value);
                    if (e.target.value.trim().length >= 2) setDropdownOpen(true);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && results.length > 0) {
                      e.preventDefault();
                      onSelectArea(results[0]);
                      onPreviewArea(null);
                      setDropdownOpen(false);
                      setQuery(results[0].short_name);
                    } else if (e.key === "Escape") {
                      setDropdownOpen(false);
                    }
                  }}
                  placeholder={
                    hoverScope === "city"
                      ? "Search a city (Lyon, Rome, Tokyo...)"
                      : "Search a region or country (Brittany, Tuscany...)"
                  }
                  className="w-full rounded-lg border border-white/12 bg-black/55 py-1.5 pl-8 pr-7 text-[11px] text-zinc-100 placeholder:text-zinc-500 focus:border-sky-400/55 focus:outline-none"
                />
                {searching ? (
                  <Loader2 className="absolute right-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 animate-spin text-sky-300" />
                ) : query ? (
                  <button
                    type="button"
                    onClick={() => {
                      setQuery("");
                      setResults([]);
                      setDropdownOpen(false);
                      onPreviewArea(null);
                    }}
                    className="absolute right-2 top-1/2 -translate-y-1/2 text-zinc-400 hover:text-white cursor-pointer"
                    title="Clear search"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                ) : null}
              </div>
            )}
          </div>

          {/* GeoSpy-style Military Tactical Circle Command Deck */}
          {hoverScope === "circle" && (
            <div className="mt-2 rounded-xl border border-emerald-400/20 bg-black/60 p-2.5 font-mono">
              {selectedArea && selectedArea.area_type === "circle" ? (
                (() => {
                  const radKm = Math.max(
                    TACTICAL_CIRCLE_MIN_KM,
                    Math.min(TACTICAL_CIRCLE_MAX_KM, selectedArea.radius_m / 1000)
                  );
                  const areaKm2 = Math.PI * radKm * radKm;
                  return (
                    <div className="space-y-2">
                      <div className="flex items-center justify-between gap-2 text-[10px]">
                        <div className="flex items-center gap-1.5 min-w-0 text-emerald-300">
                          <span className="h-2 w-2 rounded-full bg-emerald-400 shadow-[0_0_8px_rgba(16,185,129,0.95)] shrink-0" />
                          <span className="uppercase tracking-wider font-semibold">AOI LOCKED</span>
                          <span className="text-zinc-500">·</span>
                          <span className="text-zinc-200 truncate">
                            {formatCoordPair(selectedArea.lat, selectedArea.lng)}
                          </span>
                        </div>
                        <div className="flex items-center gap-1 shrink-0">
                          <button
                            type="button"
                            onClick={() => onSetCircleDrawArmed(true)}
                            className="flex items-center gap-1 rounded border border-emerald-400/30 bg-emerald-500/12 px-1.5 py-0.5 text-[9px] uppercase text-emerald-200 hover:bg-emerald-500/22 cursor-pointer"
                            title="Draw a new tactical circle"
                          >
                            <RotateCcw className="h-2.5 w-2.5" />
                            <span>Redraw</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              onSelectArea(null);
                              onSetCircleDrawArmed(true);
                            }}
                            className="flex items-center gap-0.5 rounded border border-white/12 bg-white/[0.04] px-1.5 py-0.5 text-[9px] uppercase text-zinc-300 hover:bg-white/12 hover:text-white cursor-pointer"
                            title="Clear tactical circle"
                          >
                            <X className="h-2.5 w-2.5" />
                            <span>Clear</span>
                          </button>
                        </div>
                      </div>

                      <div className="flex items-center gap-2.5">
                        <span className="text-[9px] uppercase tracking-wider text-zinc-400 shrink-0">
                          RAD
                        </span>
                        <input
                          type="range"
                          min={0.2}
                          max={TACTICAL_CIRCLE_MAX_KM}
                          step={0.1}
                          value={Number(radKm.toFixed(2))}
                          onChange={(e) => onUpdateCircleRadiusKm(parseFloat(e.target.value))}
                          className="h-1 flex-1 accent-emerald-400 cursor-pointer"
                        />
                        <span className="w-[66px] text-right text-[11px] font-semibold text-emerald-200 shrink-0">
                          {formatTacticalRadius(radKm)}
                        </span>
                      </div>

                      <div className="flex items-center justify-between gap-2 text-[9px]">
                        <div className="flex items-center gap-1">
                          {CIRCLE_RADIUS_PRESETS_KM.map((preset) => {
                            const active = Math.abs(radKm - preset) < 0.15;
                            return (
                              <button
                                key={preset}
                                type="button"
                                onClick={() => onUpdateCircleRadiusKm(preset)}
                                className={`rounded border px-1.5 py-0.5 uppercase transition-colors cursor-pointer ${
                                  active
                                    ? "border-emerald-400/60 bg-emerald-500/25 text-emerald-100 font-semibold"
                                    : "border-white/10 bg-white/[0.03] text-zinc-400 hover:border-emerald-400/35 hover:text-emerald-200"
                                }`}
                              >
                                {preset} km
                              </button>
                            );
                          })}
                        </div>
                        <span className="text-zinc-400">
                          AREA {areaKm2 >= 100 ? Math.round(areaKm2) : areaKm2.toFixed(1)} KM² · MAX 25 KM
                        </span>
                      </div>
                    </div>
                  );
                })()
              ) : (
                <div className="flex items-center justify-between gap-2 text-[10px]">
                  <div className="flex items-center gap-2 text-emerald-200/90 min-w-0">
                    <span className="h-2 w-2 rounded-full bg-emerald-400 animate-ping shrink-0" />
                    <span className="truncate">
                      {isCircleDrawArmed
                        ? "CLICK & DRAG ON GLOBE TO PULL ≤ 25 KM SECTOR · SHIFT+DRAG TO PAN"
                        : "NAVIGATE MODE · CLICK 'DRAW ARMED' TO PULL SECTOR"}
                    </span>
                  </div>
                  <span className="rounded border border-emerald-400/30 bg-emerald-500/10 px-1.5 py-0.5 text-[9px] text-emerald-300 shrink-0">
                    MAX 25 KM
                  </span>
                </div>
              )}
            </div>
          )}

          {/* Suggestion list with highlighted map preview on hover */}
          {hoverScope !== "circle" && dropdownOpen && (results.length > 0 || searchError) && (
            <div
              className="mt-2 max-h-52 overflow-y-auto rounded-xl border border-white/10 bg-zinc-950/95 p-1 shadow-xl"
              onMouseLeave={() => onPreviewArea(null)}
            >
              {searchError && (
                <div className="px-2.5 py-2 text-[11px] text-amber-300">{searchError}</div>
              )}
              {results.map((area) => {
                const isSelected = selectedArea?.id === area.id;
                return (
                  <button
                    key={area.id}
                    type="button"
                    onMouseEnter={() => onPreviewArea(area)}
                    onClick={() => {
                      onSelectArea(area);
                      onPreviewArea(null);
                      setQuery(area.short_name);
                      setDropdownOpen(false);
                    }}
                    className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left transition-colors cursor-pointer ${
                      isSelected
                        ? "bg-emerald-500/20 text-emerald-100"
                        : "hover:bg-sky-500/18 text-zinc-200"
                    }`}
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      {area.area_type === "city" ? (
                        <MapPin className="h-3.5 w-3.5 text-sky-300 shrink-0" />
                      ) : (
                        <MapIcon className="h-3.5 w-3.5 text-sky-300 shrink-0" />
                      )}
                      <div className="min-w-0">
                        <div className="text-[11px] font-medium text-white truncate">
                          {area.short_name}
                        </div>
                        <div className="text-[10px] text-zinc-400 truncate">{area.label}</div>
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <span
                        className={`rounded px-1.5 py-0.5 font-mono text-[9px] uppercase ${
                          area.area_type === "city"
                            ? "bg-sky-500/20 text-sky-200 border border-sky-400/30"
                            : "bg-indigo-500/20 text-indigo-200 border border-indigo-400/30"
                        }`}
                      >
                        {area.area_type === "city" ? "City" : "Region"}
                      </span>
                      {isSelected && <Check className="h-3.5 w-3.5 text-emerald-400" />}
                    </div>
                  </button>
                );
              })}
            </div>
          )}

          {/* Status bar: locked area OR live map hover (Region / City modes) */}
          {hoverScope !== "circle" && (
          <div className="mt-2 flex items-center justify-between gap-2 border-t border-white/10 pt-2 text-[10px]">
            {selectedArea ? (
              <>
                <div className="flex items-center gap-1.5 min-w-0 text-emerald-200">
                  <span className="h-2 w-2 rounded-full bg-emerald-400 shrink-0 shadow-[0_0_8px_rgba(52,211,153,0.9)]" />
                  <span className="font-semibold truncate">{selectedArea.label}</span>
                  <span className="font-mono text-[9px] text-emerald-300/80 shrink-0">
                    ({selectedArea.area_type === "circle" ? "Sector" : selectedArea.area_type === "city" ? "City" : "Region"} ·{" "}
                    {formatAreaRadius(selectedArea.radius_m)})
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    onSelectArea(null);
                    setQuery("");
                  }}
                  className="flex items-center gap-1 rounded-md border border-white/12 bg-white/[0.05] px-1.5 py-0.5 text-[10px] text-zinc-300 hover:bg-white/12 hover:text-white cursor-pointer shrink-0"
                  title="Clear selected area"
                >
                  <X className="h-2.5 w-2.5" />
                  <span>Clear</span>
                </button>
              </>
            ) : hoveredArea ? (
              <div className="flex w-full items-center justify-between gap-2 text-sky-200">
                <div className="flex items-center gap-1.5 min-w-0">
                  <span className="h-2 w-2 rounded-full bg-sky-400 shrink-0 animate-pulse" />
                  <span className="truncate">
                    Hover: <strong className="text-white">{hoveredArea.label}</strong>
                  </span>
                </div>
                <span className="font-mono text-[9px] text-sky-300/90 shrink-0">
                  Click to select
                </span>
              </div>
            ) : hoverPendingLabel || isResolvingHover ? (
              <div className="flex items-center gap-1.5 text-sky-300/90">
                <Loader2 className="h-3 w-3 animate-spin shrink-0" />
                <span className="truncate">
                  {hoverPendingLabel
                    ? `Loading boundary for ${hoverPendingLabel}...`
                    : `Identifying ${hoverScope === "city" ? "city" : "region"}...`}
                </span>
              </div>
            ) : (
              <div className="text-zinc-400">
                Hover over a{" "}
                <span className="text-zinc-200">
                  {hoverScope === "city" ? "city" : "region / area"}
                </span>{" "}
                on the map to highlight it, then click to select.
              </div>
            )}
          </div>
          )}
        </div>
      )}
    </div>
  );
}
