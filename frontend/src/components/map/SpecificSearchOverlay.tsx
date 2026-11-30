import {
  Check,
  Crosshair,
  Globe2,
  Loader2,
  Map as MapIcon,
  MapPin,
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

interface SpecificSearchOverlayProps {
  status: InvestigationStatus;
  specificSearchMode: boolean;
  hoverScope: SearchAreaType;
  selectedArea: PredefinedSearchArea | null;
  hoveredArea: PredefinedSearchArea | null;
  hoverPendingLabel: string | null;
  isResolvingHover: boolean;
  onToggleSpecificMode: (enabled: boolean) => void;
  onChangeHoverScope: (scope: SearchAreaType) => void;
  onSelectArea: (area: PredefinedSearchArea | null) => void;
  onPreviewArea: (area: PredefinedSearchArea | null) => void;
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
  onToggleSpecificMode,
  onChangeHoverScope,
  onSelectArea,
  onPreviewArea,
}: SpecificSearchOverlayProps) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<PredefinedSearchArea[]>([]);
  const [searching, setSearching] = useState(false);
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  // Ferme le menu déroulant si on clique à l'extérieur du panneau de recherche
  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setDropdownOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, []);

  // Autocomplétion temps réel (debounced 250 ms) avec annulation propre
  useEffect(() => {
    if (!specificSearchMode || status !== "idle") return;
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
          // Place en priorité les résultats correspondant à la granularité active (Région ou Ville)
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
          setSearchError("Recherche géographique momentanément indisponible.");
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

  // Pendant/après une enquête : affiche un simple badge discret si une zone spécifique a été verrouillée
  if (status !== "idle") {
    if (!selectedArea) return null;
    return (
      <div className="pointer-events-none absolute left-1/2 top-3 z-20 -translate-x-1/2">
        <div className="pointer-events-auto flex items-center gap-2 rounded-xl ocean-glass-subtle border border-emerald-400/30 px-3 py-1.5 text-[11px] text-zinc-100">
          {selectedArea.area_type === "city" ? (
            <MapPin className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
          ) : (
            <MapIcon className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
          )}
          <span className="font-mono text-[10px] uppercase tracking-wider text-emerald-300">
            Recherche spécifique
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
      className="pointer-events-none absolute left-1/2 top-3 z-30 flex w-[450px] max-w-[calc(100%-24px)] -translate-x-1/2 flex-col items-center gap-1.5"
    >
      {/* Switch principal : Recherche mondiale vs Recherche spécifique */}
      <div className="pointer-events-auto inline-flex items-center gap-1 rounded-xl ocean-glass p-1 shadow-xl">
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
          <span>Recherche mondiale</span>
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
          <span>Recherche spécifique</span>
          {selectedArea && (
            <span className="ml-0.5 rounded bg-emerald-400/20 px-1.5 py-0.5 font-mono text-[9px] text-emerald-300 max-w-[100px] truncate">
              {selectedArea.short_name}
            </span>
          )}
        </button>
      </div>

      {/* Onglet de recherche incorporé lorsque "Recherche spécifique" est actif */}
      {specificSearchMode && (
        <div className="pointer-events-auto w-full rounded-2xl ocean-glass border border-sky-400/25 p-2.5 text-zinc-100 shadow-2xl">
          <div className="flex items-center gap-2">
            {/* Switch granulaire Région / Ville (pilote le survol carte ET le tri recherche) */}
            <div className="flex items-center rounded-lg border border-white/12 bg-black/55 p-0.5 shrink-0">
              <button
                type="button"
                onClick={() => onChangeHoverScope("region")}
                className={`flex items-center gap-1 rounded-md px-2 py-1 text-[10px] font-medium transition-all cursor-pointer ${
                  hoverScope === "region"
                    ? "bg-sky-500/25 text-sky-100 border border-sky-400/40"
                    : "text-zinc-400 hover:text-zinc-200 border border-transparent"
                }`}
                title="Survoler et surbriller les régions / pays sur la carte"
              >
                <MapIcon className="h-3 w-3" />
                <span>Région</span>
              </button>
              <button
                type="button"
                onClick={() => onChangeHoverScope("city")}
                className={`flex items-center gap-1 rounded-md px-2 py-1 text-[10px] font-medium transition-all cursor-pointer ${
                  hoverScope === "city"
                    ? "bg-sky-500/25 text-sky-100 border border-sky-400/40"
                    : "text-zinc-400 hover:text-zinc-200 border border-transparent"
                }`}
                title="Survoler et surbriller les villes sur la carte"
              >
                <MapPin className="h-3 w-3" />
                <span>Ville</span>
              </button>
            </div>

            {/* Champ de recherche incorporé */}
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
                    ? "Rechercher une ville (Lyon, Rome, Tokyo...)"
                    : "Rechercher une région ou un pays (Bretagne, Toscane...)"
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
                  title="Effacer la recherche"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              ) : null}
            </div>
          </div>

          {/* Liste des suggestions avec prévisualisation en surbrillance sur la carte au survol */}
          {dropdownOpen && (results.length > 0 || searchError) && (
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
                        {area.area_type === "city" ? "Ville" : "Région"}
                      </span>
                      {isSelected && <Check className="h-3.5 w-3.5 text-emerald-400" />}
                    </div>
                  </button>
                );
              })}
            </div>
          )}

          {/* Bandeau d'état : zone verrouillée OU survol carte en direct */}
          <div className="mt-2 flex items-center justify-between gap-2 border-t border-white/10 pt-2 text-[10px]">
            {selectedArea ? (
              <>
                <div className="flex items-center gap-1.5 min-w-0 text-emerald-200">
                  <span className="h-2 w-2 rounded-full bg-emerald-400 shrink-0 shadow-[0_0_8px_rgba(52,211,153,0.9)]" />
                  <span className="font-semibold truncate">{selectedArea.label}</span>
                  <span className="font-mono text-[9px] text-emerald-300/80 shrink-0">
                    ({selectedArea.area_type === "city" ? "Ville" : "Région"} ·{" "}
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
                  title="Effacer la zone sélectionnée"
                >
                  <X className="h-2.5 w-2.5" />
                  <span>Effacer</span>
                </button>
              </>
            ) : hoveredArea ? (
              <div className="flex w-full items-center justify-between gap-2 text-sky-200">
                <div className="flex items-center gap-1.5 min-w-0">
                  <span className="h-2 w-2 rounded-full bg-sky-400 shrink-0 animate-pulse" />
                  <span className="truncate">
                    Survol : <strong className="text-white">{hoveredArea.label}</strong>
                  </span>
                </div>
                <span className="font-mono text-[9px] text-sky-300/90 shrink-0">
                  Cliquer pour cibler
                </span>
              </div>
            ) : hoverPendingLabel || isResolvingHover ? (
              <div className="flex items-center gap-1.5 text-sky-300/90">
                <Loader2 className="h-3 w-3 animate-spin shrink-0" />
                <span className="truncate">
                  {hoverPendingLabel
                    ? `Contour de ${hoverPendingLabel}...`
                    : `Identification de la ${hoverScope === "city" ? "ville" : "région"}...`}
                </span>
              </div>
            ) : (
              <div className="text-zinc-400">
                Survole une{" "}
                <span className="text-zinc-200">
                  {hoverScope === "city" ? "ville" : "région / zone"}
                </span>{" "}
                sur la carte pour la faire surbriller, puis clique pour la sélectionner.
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
