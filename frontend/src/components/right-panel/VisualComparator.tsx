import {
  Camera,
  Check,
  Columns2,
  Compass,
  ExternalLink,
  Eye,
  Images,
  Loader2,
  Satellite,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  X,
} from "lucide-react";
import maplibregl from "maplibre-gl";
import { useEffect, useMemo, useRef, useState } from "react";
import { resolveApiUrl } from "../../config";
import type {
  AdversarialAuditReport,
  ArbiterVerdictKind,
  FinalVerdict,
  GeoCandidate,
  GeoZone,
  InvestigationStatus,
  ReverseImageSample,
  StreetPhoto,
  VisualVerificationResult,
} from "../../types/geoint";
import { buildGeodesicCircleGeoJson } from "../map/mapStyles";

interface VisualComparatorProps {
  status: InvestigationStatus;
  currentCycle: number;
  targetImageUrl: string | null;
  zoneHistory: GeoZone[];
  candidates: GeoCandidate[];
  verifications: VisualVerificationResult[];
  adversarialAudits: AdversarialAuditReport[];
  reverseSamples: ReverseImageSample[];
  verdict: FinalVerdict | null;
  selectedCandidateId: string | null;
  onSelectCandidate: (candidateId: string) => void;
  onDecideReverseSample: (sampleId: string, decision: "pending" | "confirmed" | "rejected") => void;
}

function achPillClasses(verdict: ArbiterVerdictKind): string {
  if (verdict === "SUPPORT") {
    return "border-emerald-400/45 bg-emerald-500/15 text-emerald-300";
  }
  if (verdict === "REFUTE") {
    return "border-red-400/45 bg-red-500/15 text-red-300";
  }
  return "border-amber-400/45 bg-amber-500/15 text-amber-200";
}

const SATELLITE_MINI_STYLE: maplibregl.StyleSpecification = {
  version: 8,
  sources: {
    "esri-sat": {
      type: "raster",
      tiles: [
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      ],
      tileSize: 256,
      maxzoom: 19,
      attribution: "© Esri World Imagery",
    },
    "esri-labels": {
      type: "raster",
      tiles: [
        "https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
      ],
      tileSize: 256,
      maxzoom: 19,
    },
    "cand-circle": {
      type: "geojson",
      data: { type: "FeatureCollection", features: [] },
    },
  },
  layers: [
    {
      id: "sat-base",
      type: "raster",
      source: "esri-sat",
      paint: { "raster-contrast": 0.08, "raster-saturation": -0.08 },
    },
    {
      id: "sat-labels",
      type: "raster",
      source: "esri-labels",
      paint: { "raster-opacity": 0.82 },
    },
    {
      id: "cand-circle-fill",
      type: "fill",
      source: "cand-circle",
      paint: { "fill-color": "#e4e4e7", "fill-opacity": 0.08 },
    },
    {
      id: "cand-circle-line",
      type: "line",
      source: "cand-circle",
      paint: {
        "line-color": "#f4f4f5",
        "line-width": 1.4,
        "line-opacity": 0.7,
        "line-dasharray": [3, 2],
      },
    },
  ],
};

function satZoomForRadius(radiusM: number): number {
  if (radiusM <= 60) return 18.2;
  if (radiusM <= 200) return 17.2;
  if (radiusM <= 600) return 15.8;
  if (radiusM <= 2000) return 14.2;
  if (radiusM <= 8000) return 12.2;
  if (radiusM <= 35000) return 10.0;
  return 7.5;
}

function buildGoogleStreetViewUrl(lat: number, lng: number, heading?: number | null): string {
  const h = heading !== null && heading !== undefined ? `&heading=${Math.round(heading)}` : "";
  return `https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=${lat.toFixed(6)},${lng.toFixed(6)}${h}`;
}

function buildPanoramaxUrl(lat: number, lng: number): string {
  return `https://api.panoramax.xyz/#focus=map&map=17.5/${lat.toFixed(6)}/${lng.toFixed(6)}`;
}

function buildMapillaryUrl(lat: number, lng: number): string {
  return `https://www.mapillary.com/app/?lat=${lat.toFixed(6)}&lng=${lng.toFixed(6)}&z=17`;
}

function buildKartaViewUrl(lat: number, lng: number): string {
  return `https://kartaview.org/map/@${lat.toFixed(6)},${lng.toFixed(6)},17z`;
}

function openFloatingStreetView(url: string): void {
  window.open(url, "open_raven_streetview_live", "width=820,height=560,noopener,noreferrer");
}

function SatelliteMiniViewport({
  lat,
  lng,
  radiusM,
  label,
}: {
  lat: number;
  lng: number;
  radiusM: number;
  label: string;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const markerRef = useRef<maplibregl.Marker | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const map = new maplibregl.Map({
      container: containerRef.current,
      style: SATELLITE_MINI_STYLE,
      center: [lng, lat],
      zoom: satZoomForRadius(radiusM),
      attributionControl: false,
    });
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");

    const pinWrapper = document.createElement("div");
    pinWrapper.className = "pointer-events-none flex items-center justify-center";
    pinWrapper.innerHTML = `
      <div class="relative flex items-center justify-center">
        <div class="h-7 w-7 rounded-full border border-white/80 bg-white/10"></div>
        <div class="absolute h-2.5 w-2.5 rounded-full bg-white shadow-[0_0_10px_#ffffff]"></div>
      </div>
    `;
    const marker = new maplibregl.Marker({ element: pinWrapper, anchor: "center" })
      .setLngLat([lng, lat])
      .addTo(map);

    map.on("load", () => setReady(true));
    const ro = new ResizeObserver(() => map.resize());
    ro.observe(containerRef.current);

    mapRef.current = map;
    markerRef.current = marker;

    return () => {
      ro.disconnect();
      marker.remove();
      map.remove();
      mapRef.current = null;
      markerRef.current = null;
      setReady(false);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !ready) return;
    markerRef.current?.setLngLat([lng, lat]);
    const src = map.getSource("cand-circle") as maplibregl.GeoJSONSource | undefined;
    if (src) {
      src.setData(buildGeodesicCircleGeoJson(lng, lat, Math.max(0.02, radiusM / 1000)));
    }
    map.flyTo({
      center: [lng, lat],
      zoom: satZoomForRadius(radiusM),
      duration: 900,
      essential: true,
    });
  }, [lat, lng, radiusM, ready]);

  return (
    <div className="relative overflow-hidden rounded-xl border border-white/12 bg-black aspect-[16/10]">
      <div ref={containerRef} className="h-full w-full" />
      <div className="pointer-events-none absolute left-2 top-2 rounded-md bg-black/80 backdrop-blur-md border border-white/12 px-2 py-0.5 font-mono text-[9px] text-zinc-200 max-w-[78%] truncate">
        HD SATELLITE · {label}
      </div>
      <div className="pointer-events-none absolute bottom-1.5 left-2 rounded bg-black/75 px-1.5 py-0.5 font-mono text-[9px] text-zinc-300">
        {lat.toFixed(5)}, {lng.toFixed(5)} · ±{Math.round(radiusM)}m
      </div>
    </div>
  );
}

export function VisualComparator({
  status,
  currentCycle,
  targetImageUrl,
  zoneHistory,
  candidates,
  verifications,
  adversarialAudits,
  reverseSamples,
  verdict,
  selectedCandidateId,
  onSelectCandidate,
  onDecideReverseSample,
}: VisualComparatorProps) {
  const [mode, setMode] = useState<"side" | "slider">("side");
  const [sliderPos, setSliderPos] = useState(50);
  const [viewedCycle, setViewedCycle] = useState<number | null>(null);
  const [selectedPhotoId, setSelectedPhotoId] = useState<string | null>(null);

  const availableCycles = useMemo(() => {
    const set = new Set<number>();
    for (const c of candidates) set.add(c.cycle);
    return Array.from(set).sort((a, b) => a - b);
  }, [candidates]);

  // Automatically follow each new cycle in real time
  useEffect(() => {
    if (availableCycles.length > 0) {
      setViewedCycle(availableCycles[availableCycles.length - 1]);
    }
  }, [availableCycles.length, currentCycle, availableCycles]);

  const effectiveCycle =
    viewedCycle && availableCycles.includes(viewedCycle)
      ? viewedCycle
      : availableCycles[availableCycles.length - 1] ?? currentCycle;

  const cycleCandidates = useMemo(
    () =>
      candidates
        .filter((c) => c.cycle === effectiveCycle)
        .sort((a, b) => a.rank - b.rank),
    [candidates, effectiveCycle]
  );

  const activeCand: GeoCandidate | null =
    cycleCandidates.find((c) => c.id === selectedCandidateId) ??
    cycleCandidates[0] ??
    null;

  const activeVerif: VisualVerificationResult | null = useMemo(() => {
    if (!activeCand) return null;
    return verifications.find((v) => v.candidate_id === activeCand.id) ?? null;
  }, [activeCand, verifications]);

  const activeAudit: AdversarialAuditReport | null = useMemo(() => {
    if (adversarialAudits.length === 0) return null;
    return (
      adversarialAudits.find((a) => a.cycle === effectiveCycle) ??
      adversarialAudits[adversarialAudits.length - 1] ??
      null
    );
  }, [adversarialAudits, effectiveCycle]);

  const activeHypothesisAudit = useMemo(() => {
    if (!activeAudit || !activeCand) return null;
    return activeAudit.hypothesis_audits.find((h) => h.candidate_id === activeCand.id) ?? null;
  }, [activeAudit, activeCand]);

  const displayAchVerdict: ArbiterVerdictKind | null =
    activeAudit?.overall_verdict ?? verdict?.ach_verdict ?? null;
  const displayProvenancePct: number | null =
    activeAudit !== null
      ? Math.round(activeAudit.provenance_verified_ratio * 100)
      : verdict?.provenance_score ?? null;

  useEffect(() => {
    setSelectedPhotoId(null);
  }, [activeCand?.id]);

  // Latest known intersection zone while Cycle 1 candidates are still being computed
  const latestZone = zoneHistory.length > 0 ? zoneHistory[zoneHistory.length - 1] : null;

  if (!targetImageUrl) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center p-6 text-center text-zinc-500">
        <Columns2 className="mb-2.5 h-8 w-8 text-zinc-700" />
        <p className="text-xs font-medium text-zinc-300">Real-Time Visual Inspection</p>
        <p className="mt-1 text-[11px] text-zinc-500 max-w-[260px]">
          Upload a photo to inspect street-level imagery and exact HD satellite views for each cycle.
        </p>
      </div>
    );
  }

  // Initial live state (ForensicExtractor complete -> intersection zone already available before candidates finish)
  if (!activeCand) {
    return (
      <div className="flex flex-1 flex-col overflow-y-auto p-3 space-y-3">
        <div className="flex items-center gap-2 rounded-xl border border-white/10 bg-white/[0.03] px-3 py-2.5 text-xs text-zinc-200">
          <Loader2 className="h-4 w-4 animate-spin text-zinc-300 shrink-0" />
          <span>
            Cycle #{currentCycle}: computing intersection zone and searching for candidates...
          </span>
        </div>

        <div className="relative overflow-hidden rounded-xl border border-white/10 bg-black aspect-[16/10]">
          <img src={targetImageUrl} alt="Target photo" className="h-full w-full object-cover" />
          <span className="absolute left-2 top-2 rounded bg-black/80 px-2 py-0.5 font-mono text-[9px] text-zinc-200">
            TARGET PHOTO
          </span>
        </div>

        {latestZone && (
          <SatelliteMiniViewport
            lat={latestZone.center_lat}
            lng={latestZone.center_lng}
            radiusM={latestZone.radius_km * 1000}
            label={latestZone.label}
          />
        )}
      </div>
    );
  }

  const allPhotos: StreetPhoto[] = activeVerif?.photos_inspected?.length
    ? activeVerif.photos_inspected
    : activeVerif?.best_photo
      ? [activeVerif.best_photo]
      : [];

  const chosenPhoto: StreetPhoto | null =
    allPhotos.find((p) => p.id === selectedPhotoId) ??
    activeVerif?.best_photo ??
    allPhotos[0] ??
    null;

  const streetImgSrc = chosenPhoto
    ? resolveApiUrl(chosenPhoto.proxy_url || chosenPhoto.image_url)
    : null;

  const gsvUrl = buildGoogleStreetViewUrl(
    activeCand.lat,
    activeCand.lng,
    chosenPhoto?.compass_angle_deg ?? verdict?.best_evidence_photo?.compass_angle_deg
  );

  const isVerifyingNow = (status === "running" || status === "queued") && !activeVerif;

  return (
    <div className="flex flex-1 flex-col overflow-y-auto p-3 space-y-3 text-zinc-100">
      {/* 1. Cycle 1 / Cycle 2 / ... + Candidates #1 / #2 / #3 selector bar */}
      <div className="flex flex-wrap items-center justify-between gap-1.5 border-b border-white/10 pb-2.5">
        <div className="flex items-center gap-1">
          {availableCycles.map((cyc) => {
            const active = cyc === effectiveCycle;
            return (
              <button
                key={cyc}
                type="button"
                onClick={() => {
                  setViewedCycle(cyc);
                  const first = candidates
                    .filter((c) => c.cycle === cyc)
                    .sort((a, b) => a.rank - b.rank)[0];
                  if (first) onSelectCandidate(first.id);
                }}
                className={`rounded-lg border px-2 py-1 font-mono text-[10px] transition-colors cursor-pointer ${
                  active
                    ? "border-white/45 bg-white/15 text-white font-semibold"
                    : "border-white/10 bg-black/50 text-zinc-400 hover:text-zinc-200"
                }`}
              >
                Cycle {cyc}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-1">
          {cycleCandidates.map((cand) => {
            const isSel = cand.id === activeCand.id;
            const v = verifications.find((x) => x.candidate_id === cand.id);
            return (
              <button
                key={cand.id}
                type="button"
                onClick={() => onSelectCandidate(cand.id)}
                className={`rounded-lg border px-2 py-1 font-mono text-[10px] transition-colors cursor-pointer ${
                  isSel
                    ? "border-white/45 bg-white/18 text-white font-semibold"
                    : "border-white/10 bg-black/50 text-zinc-400 hover:text-zinc-200"
                }`}
              >
                #{cand.rank}
                {v?.street_coverage_found ? ` · ${v.visual_match_score}%` : ""}
              </button>
            );
          })}
        </div>
      </div>

      {/* Inspected candidate header */}
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="text-xs font-semibold text-white truncate">{activeCand.name}</div>
          {activeCand.street_hint && (
            <div className="font-mono text-[10px] text-zinc-300 truncate">{activeCand.street_hint}</div>
          )}
          <div className="font-mono text-[10px] text-zinc-500">
            Prior confidence {Math.round(activeCand.prior_confidence * 100)}% · Source: {activeCand.source}
          </div>
        </div>

        {activeVerif && (activeVerif.street_coverage_found || activeVerif.visual_match_score > 0) && (
          <div
            className={`shrink-0 rounded-lg border px-2 py-1 font-mono text-xs font-semibold ${
              activeVerif.visual_match_score >= 75
                ? "border-emerald-400/45 bg-emerald-500/12 text-emerald-300"
                : "border-white/20 bg-white/[0.06] text-zinc-200"
            }`}
          >
            {activeVerif.street_coverage_found
              ? `${activeVerif.visual_match_score}/100`
              : `Aerial ${activeVerif.visual_match_score}/85`}
          </div>
        )}
      </div>

      {/* Phase 4 telemetry strip: ACH Verdict, Provenance %, Cross-View OSM BEV, Camera Calibration */}
      {(displayAchVerdict ||
        (activeVerif &&
          (activeVerif.crossview_osm_score !== null &&
            activeVerif.crossview_osm_score !== undefined ||
            Boolean(activeVerif.camera_calibration)))) && (
        <div className="rounded-xl border border-white/10 bg-white/[0.025] px-2.5 py-2 space-y-1.5">
          <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
            {displayAchVerdict && (
              <span
                className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-semibold ${achPillClasses(
                  displayAchVerdict
                )}`}
              >
                {displayAchVerdict === "SUPPORT" ? (
                  <ShieldCheck className="h-3 w-3 shrink-0" />
                ) : (
                  <ShieldAlert className="h-3 w-3 shrink-0" />
                )}
                <span>ACH {displayAchVerdict}</span>
                {displayProvenancePct !== null && <span>· Prov {displayProvenancePct}%</span>}
              </span>
            )}

            {activeVerif?.crossview_osm_score !== null &&
              activeVerif?.crossview_osm_score !== undefined && (
                <span className="inline-flex items-center gap-1 rounded-md border border-sky-400/35 bg-sky-500/12 px-2 py-0.5 font-semibold text-sky-200">
                  <span>Cross-View OSM BEV {activeVerif.crossview_osm_score}/100</span>
                </span>
              )}

            {activeVerif?.camera_calibration &&
              (activeVerif.camera_calibration.fov_h_deg !== undefined ||
                activeVerif.camera_calibration.pitch_deg !== undefined) && (
                <span className="inline-flex items-center gap-1 rounded-md border border-white/15 bg-black/55 px-2 py-0.5 text-zinc-200">
                  <Camera className="h-3 w-3 text-zinc-400 shrink-0" />
                  <span>
                    {activeVerif.camera_calibration.fov_h_deg !== undefined
                      ? `FOV ${activeVerif.camera_calibration.fov_h_deg.toFixed(1)}°`
                      : ""}
                    {activeVerif.camera_calibration.fov_h_deg !== undefined &&
                    activeVerif.camera_calibration.pitch_deg !== undefined
                      ? " · "
                      : ""}
                    {activeVerif.camera_calibration.pitch_deg !== undefined
                      ? `Pitch ${activeVerif.camera_calibration.pitch_deg.toFixed(1)}°`
                      : ""}
                  </span>
                </span>
              )}
          </div>

          {activeVerif?.crossview_osm_notes && (
            <p className="text-[10px] leading-snug text-sky-200/85">
              {activeVerif.crossview_osm_notes}
            </p>
          )}

          {activeHypothesisAudit && (
            <div className="flex flex-wrap items-center justify-between gap-1.5 border-t border-white/[0.06] pt-1 text-[10px]">
              <span className="text-zinc-400">
                Candidate ACH:{" "}
                <span className="font-mono text-zinc-200">
                  {activeHypothesisAudit.verdict} ({activeHypothesisAudit.falsification_score}/100)
                </span>
              </span>
              {activeHypothesisAudit.recommended_action && (
                <span className="truncate text-zinc-300 max-w-full">
                  {activeHypothesisAudit.recommended_action}
                </span>
              )}
            </div>
          )}
        </div>
      )}

      {/* 2. STREET VIEW / STREET-LEVEL PANE AT CYCLE LOCATION */}
      <div className="rounded-xl border border-white/10 bg-white/[0.02] p-2.5 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <span className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-zinc-300">
            <Eye className="h-3.5 w-3.5 text-zinc-400" />
            <span>Street-Level · Cycle {effectiveCycle}</span>
          </span>

          <div className="flex items-center gap-1.5">
            {streetImgSrc && (
              <div className="flex rounded-md border border-white/12 bg-black/70 p-0.5 text-[10px]">
                <button
                  type="button"
                  onClick={() => setMode("side")}
                  className={`rounded px-1.5 py-0.5 cursor-pointer ${
                    mode === "side" ? "bg-white/15 text-white" : "text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  Side by side
                </button>
                <button
                  type="button"
                  onClick={() => setMode("slider")}
                  className={`flex items-center gap-1 rounded px-1.5 py-0.5 cursor-pointer ${
                    mode === "slider" ? "bg-white/15 text-white" : "text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  <Sliders className="h-2.5 w-2.5" />
                  <span>Slider</span>
                </button>
              </div>
            )}

            <button
              type="button"
              onClick={() => openFloatingStreetView(gsvUrl)}
              className="flex items-center gap-1 rounded-md border border-white/20 bg-white/10 px-2 py-1 font-mono text-[10px] text-zinc-100 hover:bg-white/18 cursor-pointer"
              title="Opens Street View at these exact coordinates in a dedicated window"
            >
              <Compass className="h-3 w-3" />
              <span>Street View 360°</span>
            </button>
          </div>
        </div>

        {streetImgSrc ? (
          <>
            {mode === "side" ? (
              <div className="grid grid-cols-2 gap-1.5">
                <div className="relative overflow-hidden rounded-lg border border-white/10 bg-black aspect-[4/3]">
                  <img src={targetImageUrl} alt="Target" className="h-full w-full object-cover" />
                  <span className="absolute left-1.5 top-1.5 rounded bg-black/80 px-1.5 py-0.5 font-mono text-[9px] text-zinc-200">
                    TARGET
                  </span>
                </div>
                <div className="relative overflow-hidden rounded-lg border border-white/10 bg-black aspect-[4/3]">
                  <img src={streetImgSrc} alt="Street-level evidence" className="h-full w-full object-cover" />
                  <span className="absolute left-1.5 top-1.5 rounded bg-black/80 px-1.5 py-0.5 font-mono text-[9px] text-zinc-200 uppercase">
                    {chosenPhoto?.provider} · {Math.round(chosenPhoto?.distance_m ?? 0)}m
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
                    <img src={targetImageUrl} alt="Target" className="h-full w-full object-cover" />
                  </div>
                  <div
                    style={{ left: `${sliderPos}%` }}
                    className="pointer-events-none absolute inset-y-0 w-0.5 bg-white shadow-[0_0_10px_#ffffff]"
                  />
                </div>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={sliderPos}
                  onChange={(e) => setSliderPos(Number(e.target.value))}
                  className="w-full accent-white cursor-ew-resize"
                />
              </div>
            )}

            {allPhotos.length > 1 && (
              <div className="flex items-center gap-1 overflow-x-auto pt-0.5">
                {allPhotos.map((p, idx) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => setSelectedPhotoId(p.id)}
                    className={`shrink-0 rounded border px-1.5 py-0.5 font-mono text-[9px] cursor-pointer ${
                      chosenPhoto?.id === p.id
                        ? "border-white/45 bg-white/15 text-white"
                        : "border-white/10 bg-black/50 text-zinc-400"
                    }`}
                  >
                    View #{idx + 1} ({p.provider})
                  </button>
                ))}
              </div>
            )}
          </>
        ) : (
          <div className="grid grid-cols-2 gap-1.5">
            <div className="relative overflow-hidden rounded-lg border border-white/10 bg-black aspect-[4/3]">
              <img src={targetImageUrl} alt="Target" className="h-full w-full object-cover" />
              <span className="absolute left-1.5 top-1.5 rounded bg-black/80 px-1.5 py-0.5 font-mono text-[9px] text-zinc-200">
                TARGET
              </span>
            </div>

            <div className="flex flex-col items-center justify-center rounded-lg border border-white/10 bg-black/70 p-2.5 text-center aspect-[4/3]">
              {isVerifyingNow ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin text-zinc-300 mb-1.5" />
                  <span className="text-[10px] text-zinc-300">
                    Scanning Panoramax · KartaView · Mapillary...
                  </span>
                </>
              ) : (
                <>
                  <span className="text-[10px] text-zinc-400 leading-snug mb-2">
                    No open street imagery within 300m. Inspect live Street View:
                  </span>
                  <div className="flex flex-wrap justify-center gap-1">
                    <button
                      type="button"
                      onClick={() => openFloatingStreetView(gsvUrl)}
                      className="inline-flex items-center gap-1 rounded border border-white/25 bg-white/12 px-2 py-1 font-mono text-[9px] text-white hover:bg-white/20 cursor-pointer"
                    >
                      <span>G. Street View</span>
                      <ExternalLink className="h-2.5 w-2.5" />
                    </button>
                    <a
                      href={buildPanoramaxUrl(activeCand.lat, activeCand.lng)}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 rounded border border-white/12 bg-white/[0.04] px-1.5 py-1 font-mono text-[9px] text-zinc-300 hover:text-white"
                    >
                      <span>Panoramax</span>
                    </a>
                    <a
                      href={buildKartaViewUrl(activeCand.lat, activeCand.lng)}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 rounded border border-white/12 bg-white/[0.04] px-1.5 py-1 font-mono text-[9px] text-zinc-300 hover:text-white"
                    >
                      <span>KartaView</span>
                    </a>
                    <a
                      href={buildMapillaryUrl(activeCand.lat, activeCand.lng)}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 rounded border border-white/12 bg-white/[0.04] px-1.5 py-1 font-mono text-[9px] text-zinc-300 hover:text-white"
                    >
                      <span>Mapillary</span>
                    </a>
                  </div>
                </>
              )}
            </div>
          </div>
        )}
      </div>

      {/* 3. INTERACTIVE HD SATELLITE PANE (ALWAYS SHOWN PER CYCLE, ZERO OFFSET DRIFT) */}
      <div className="rounded-xl border border-white/10 bg-white/[0.02] p-2.5 space-y-2">
        <div className="flex items-center justify-between">
          <span className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-zinc-300">
            <Satellite className="h-3.5 w-3.5 text-zinc-400" />
            <span>HD Satellite View · Cycle {effectiveCycle}</span>
          </span>
          <span className="font-mono text-[9px] text-zinc-500">Free zoom / pan</span>
        </div>

        <SatelliteMiniViewport
          lat={activeCand.lat}
          lng={activeCand.lng}
          radiusM={activeCand.uncertainty_radius_m}
          label={activeCand.name}
        />
      </div>

      {/* 4. AI-RANKED REVERSE IMAGE SEARCH SAMPLES (USER VALIDATION) */}
      {reverseSamples.length > 0 && (
        <div className="rounded-xl border border-white/10 bg-white/[0.02] p-2.5 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-zinc-300">
              <Images className="h-3.5 w-3.5 text-zinc-400" />
              <span>Reverse Search · AI-Ranked ({reverseSamples.length})</span>
            </span>
            <span className="font-mono text-[9px] text-zinc-500">Auto &ge; 95%</span>
          </div>

          <div className="space-y-2">
            {reverseSamples.map((sample) => {
              const imgSrc = resolveApiUrl(sample.proxy_url || sample.image_url);
              const cropSrc = sample.crop_proxy_url
                ? resolveApiUrl(sample.crop_proxy_url)
                : targetImageUrl;
              const isConf = sample.user_decision === "confirmed";
              const isRej = sample.user_decision === "rejected";

              return (
                <div
                  key={sample.id}
                  className={`rounded-lg border p-2 transition-all ${
                    isConf
                      ? "border-emerald-400/50 bg-emerald-500/10"
                      : isRej
                        ? "border-white/5 bg-black/40 opacity-45"
                        : "border-white/10 bg-black/50"
                  }`}
                >
                  <div className="grid grid-cols-2 gap-1.5">
                    <div className="relative overflow-hidden rounded bg-black aspect-[4/3]">
                      <img src={cropSrc} alt="Target crop" className="h-full w-full object-cover" />
                      <span className="absolute left-1 top-1 rounded bg-black/80 px-1 py-0.5 font-mono text-[8px] text-zinc-300">
                        TARGET CROP
                      </span>
                    </div>
                    <div className="relative overflow-hidden rounded bg-black aspect-[4/3]">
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
                  </div>

                  <div className="mt-1.5 flex items-center justify-between gap-2">
                    <span className="text-[11px] font-medium text-zinc-100 truncate">
                      {sample.extracted_location || sample.title}
                    </span>
                    {sample.page_url && (
                      <a
                        href={sample.page_url}
                        target="_blank"
                        rel="noreferrer"
                        className="shrink-0 flex items-center gap-0.5 font-mono text-[9px] text-zinc-400 hover:text-white"
                      >
                        <span>Source</span>
                        <ExternalLink className="h-2.5 w-2.5" />
                      </a>
                    )}
                  </div>

                  {sample.ai_rationale && (
                    <p className="mt-0.5 text-[10px] text-zinc-400 leading-snug">
                      {sample.ai_rationale}
                    </p>
                  )}

                  <div className="mt-2 grid grid-cols-2 gap-1.5">
                    <button
                      type="button"
                      onClick={() =>
                        onDecideReverseSample(sample.id, isConf ? "pending" : "confirmed")
                      }
                      className={`flex items-center justify-center gap-1 rounded-md border py-1 font-mono text-[10px] cursor-pointer ${
                        isConf
                          ? "border-emerald-400/60 bg-emerald-500/25 text-emerald-200 font-semibold"
                          : "border-white/15 bg-white/[0.06] text-zinc-200 hover:bg-white/12"
                      }`}
                    >
                      <Check className="h-3 w-3" />
                      <span>{isConf ? "Confirmed (Active)" : "Match · Use"}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        onDecideReverseSample(sample.id, isRej ? "pending" : "rejected")
                      }
                      className={`flex items-center justify-center gap-1 rounded-md border py-1 font-mono text-[10px] cursor-pointer ${
                        isRej
                          ? "border-white/25 bg-white/15 text-zinc-200"
                          : "border-white/10 bg-black/50 text-zinc-400 hover:text-zinc-200"
                      }`}
                    >
                      <X className="h-3 w-3" />
                      <span>{isRej ? "Rejected" : "Different · Ignore"}</span>
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Geometric matches & mismatches */}
      {activeVerif && activeVerif.matches.length > 0 && (
        <div className="rounded-xl border border-white/12 bg-white/[0.03] p-2.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-200 mb-1">
            Geometric matches
          </div>
          <ul className="space-y-1 text-[11px] text-zinc-300">
            {activeVerif.matches.map((m, i) => (
              <li key={i} className="flex items-start gap-1.5">
                <Check className="h-3.5 w-3.5 text-emerald-400 shrink-0 mt-0.5" />
                <span>{m}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {activeVerif && activeVerif.mismatches.length > 0 && (
        <div className="rounded-xl border border-white/10 bg-black/50 p-2.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-zinc-400 mb-1">
            Detected mismatches
          </div>
          <ul className="space-y-1 text-[11px] text-zinc-400">
            {activeVerif.mismatches.map((m, i) => (
              <li key={i} className="flex items-start gap-1.5">
                <X className="h-3.5 w-3.5 text-zinc-500 shrink-0 mt-0.5" />
                <span>{m}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
