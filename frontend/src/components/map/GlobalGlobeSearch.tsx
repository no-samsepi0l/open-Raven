import { Compass, Loader2, MapPin, Navigation, Search, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { searchGlobalPlaces } from "../../services/api";
import type { GlobalPlaceResult } from "../../types/geoint";

interface GlobalGlobeSearchProps {
  activePin: { label: string; lat: number; lng: number } | null;
  onSelectPlace: (place: GlobalPlaceResult) => void;
  onClearPin: () => void;
}

/**
 * Parse direct decimal coordinates ("43.5475, 7.0523" / "40.1475 -87.6404")
 * OR DMS coordinates ("43°32'51.1\"N 7°03'08.2\"E" / "40°08'51.0\"N 87°38'25.4\"W").
 */
function parseDirectCoordinates(raw: string): GlobalPlaceResult | null {
  const s = raw.trim();
  if (!s) return null;

  // 1. Decimal lat, lng
  const dec = s.match(/^\s*([+-]?\d{1,2}(?:\.\d+)?)\s*[,;\s]\s*([+-]?\d{1,3}(?:\.\d+)?)\s*$/);
  if (dec) {
    const lat = Number(dec[1]);
    const lng = Number(dec[2]);
    if (Number.isFinite(lat) && Number.isFinite(lng) && Math.abs(lat) <= 90 && Math.abs(lng) <= 180) {
      return {
        id: `coords_${lat.toFixed(5)}_${lng.toFixed(5)}`,
        name: `${lat.toFixed(5)}°, ${lng.toFixed(5)}°`,
        label: `Coordinates (${lat.toFixed(5)}°, ${lng.toFixed(5)}°)`,
        sublabel: "Direct GPS coordinates",
        kind: "coordinates",
        lat,
        lng,
        bbox: null,
      };
    }
  }

  // 2. DMS: 43°32'51.1"N 7°03'08.2"E (also accepts '' for seconds)
  const dmsNorm = s.replace(/''/g, '"').replace(/[′’]/g, "'").replace(/[″”]/g, '"');
  const dms = dmsNorm.match(
    /(\d{1,2})\s*°\s*(\d{1,2})\s*'\s*(\d{1,2}(?:\.\d+)?)\s*"?\s*([NSns])\s*[,;\s]+\s*(\d{1,3})\s*°\s*(\d{1,2})\s*'\s*(\d{1,2}(?:\.\d+)?)\s*"?\s*([EWew])/
  );
  if (dms) {
    let lat = Number(dms[1]) + Number(dms[2]) / 60 + Number(dms[3]) / 3600;
    if (dms[4].toUpperCase() === "S") lat = -lat;
    let lng = Number(dms[5]) + Number(dms[6]) / 60 + Number(dms[7]) / 3600;
    if (dms[8].toUpperCase() === "W") lng = -lng;
    if (Number.isFinite(lat) && Number.isFinite(lng) && Math.abs(lat) <= 90 && Math.abs(lng) <= 180) {
      return {
        id: `dms_${lat.toFixed(5)}_${lng.toFixed(5)}`,
        name: `${lat.toFixed(5)}°, ${lng.toFixed(5)}°`,
        label: `Coordinates (${lat.toFixed(5)}°, ${lng.toFixed(5)}°)`,
        sublabel: s,
        kind: "coordinates",
        lat,
        lng,
        bbox: null,
      };
    }
  }

  return null;
}

export function GlobalGlobeSearch({
  activePin,
  onSelectPlace,
  onClearPin,
}: GlobalGlobeSearchProps) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<GlobalPlaceResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const directCoordMatch = parseDirectCoordinates(query);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.key === "/" &&
        !e.metaKey &&
        !e.ctrlKey &&
        !e.altKey &&
        !(e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement)
      ) {
        e.preventDefault();
        setOpen(true);
        window.setTimeout(() => inputRef.current?.focus(), 20);
      } else if (e.key === "Escape" && open) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const trimmed = query.trim();
    if (trimmed.length < 2 || parseDirectCoordinates(trimmed) !== null) {
      setResults([]);
      setLoading(false);
      setError(null);
      return;
    }

    const controller = new AbortController();
    setLoading(true);
    setError(null);

    const timer = window.setTimeout(() => {
      void searchGlobalPlaces(trimmed, 6, controller.signal)
        .then((items) => {
          setResults(items);
        })
        .catch((err) => {
          if (err instanceof DOMException && err.name === "AbortError") return;
          setError("Global search temporarily unavailable.");
        })
        .finally(() => {
          if (!controller.signal.aborted) {
            setLoading(false);
          }
        });
    }, 240);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [open, query]);

  const handlePick = (place: GlobalPlaceResult) => {
    onSelectPlace(place);
    setQuery(place.name);
    setOpen(false);
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (directCoordMatch) {
      handlePick(directCoordMatch);
      return;
    }
    if (results.length > 0) {
      handlePick(results[0]);
    }
  };

  return (
    <div ref={containerRef} className="pointer-events-auto relative">
      {!open ? (
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => {
              setOpen(true);
              window.setTimeout(() => inputRef.current?.focus(), 20);
            }}
            className="flex items-center gap-2 rounded-xl raven-glass-subtle px-3 py-1.5 text-[11px] text-zinc-200 hover:border-white/25 hover:bg-white/[0.08] transition-colors cursor-pointer"
            title="Search anywhere on the 3D globe (shortcut: /)"
          >
            <Search className="h-3.5 w-3.5 text-zinc-300" />
            <span className="font-medium">Search Globe</span>
            <kbd className="rounded border border-white/12 bg-black/50 px-1 py-0.2 font-mono text-[9px] text-zinc-400">
              /
            </kbd>
          </button>

          {activePin && (
            <div className="flex items-center gap-1.5 rounded-xl raven-glass-subtle border border-white/15 px-2.5 py-1.5 text-[10px] text-zinc-200 max-w-[220px]">
              <MapPin className="h-3 w-3 text-zinc-300 shrink-0" />
              <span className="truncate font-mono">{activePin.label}</span>
              <button
                type="button"
                onClick={onClearPin}
                className="rounded p-0.5 text-zinc-400 hover:bg-white/10 hover:text-white cursor-pointer"
                title="Clear map pin"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          )}
        </div>
      ) : (
        <div className="w-[330px] max-w-[calc(100vw-32px)] rounded-2xl raven-glass p-2 shadow-2xl">
          <form onSubmit={handleSubmit} className="flex items-center gap-2 rounded-xl border border-white/12 bg-black/60 px-2.5 py-1.5">
            {loading ? (
              <Loader2 className="h-3.5 w-3.5 text-zinc-300 animate-spin shrink-0" />
            ) : (
              <Search className="h-3.5 w-3.5 text-zinc-400 shrink-0" />
            )}
            <input
              ref={inputRef}
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="City, street, mountain, or lat/lng..."
              className="w-full bg-transparent text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none"
            />
            {query && (
              <button
                type="button"
                onClick={() => {
                  setQuery("");
                  setResults([]);
                  inputRef.current?.focus();
                }}
                className="rounded p-0.5 text-zinc-400 hover:bg-white/10 hover:text-white cursor-pointer"
                title="Clear search"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="rounded border border-white/10 px-1.5 py-0.5 font-mono text-[9px] text-zinc-400 hover:text-zinc-200 cursor-pointer"
              title="Close (Esc)"
            >
              ESC
            </button>
          </form>

          {/* Direct coordinate jump result */}
          {directCoordMatch && (
            <button
              type="button"
              onClick={() => handlePick(directCoordMatch)}
              className="mt-1.5 flex w-full items-center gap-2.5 rounded-xl border border-white/15 bg-white/[0.06] px-2.5 py-2 text-left hover:bg-white/[0.12] transition-colors cursor-pointer"
            >
              <Navigation className="h-3.5 w-3.5 text-emerald-300 shrink-0" />
              <div className="min-w-0 flex-1">
                <div className="text-xs font-medium text-white truncate">
                  Fly to {directCoordMatch.name}
                </div>
                <div className="font-mono text-[10px] text-zinc-400 truncate">
                  {directCoordMatch.sublabel}
                </div>
              </div>
            </button>
          )}

          {/* Autocomplete results */}
          {!directCoordMatch && results.length > 0 && (
            <div className="mt-1.5 max-h-64 space-y-0.5 overflow-y-auto pr-0.5">
              {results.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handlePick(item)}
                  className="flex w-full items-start gap-2 rounded-xl px-2.5 py-1.5 text-left hover:bg-white/[0.08] transition-colors cursor-pointer"
                >
                  <MapPin className="mt-0.5 h-3.5 w-3.5 text-zinc-400 shrink-0" />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate text-xs font-medium text-zinc-100">
                        {item.name}
                      </span>
                      <span className="shrink-0 rounded border border-white/10 bg-white/[0.04] px-1 py-0.2 font-mono text-[9px] uppercase text-zinc-400">
                        {item.kind}
                      </span>
                    </div>
                    {item.sublabel && (
                      <div className="truncate text-[10px] text-zinc-400">{item.sublabel}</div>
                    )}
                    <div className="font-mono text-[9px] text-zinc-500">
                      {item.lat.toFixed(4)}°, {item.lng.toFixed(4)}°
                    </div>
                  </div>
                </button>
              ))}
            </div>
          )}

          {!directCoordMatch && !loading && query.trim().length >= 2 && results.length === 0 && !error && (
            <div className="mt-1.5 flex items-center gap-2 rounded-xl px-2.5 py-2 text-[11px] text-zinc-400">
              <Compass className="h-3.5 w-3.5 text-zinc-500" />
              <span>No places found — try a city, street, or GPS coordinates.</span>
            </div>
          )}

          {error && (
            <div className="mt-1.5 rounded-xl border border-amber-400/20 bg-amber-500/10 px-2.5 py-1.5 text-[10px] text-amber-200">
              {error}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
