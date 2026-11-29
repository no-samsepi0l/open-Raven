import maplibregl from "maplibre-gl";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  DrilldownPayload,
  FinalVerdict,
  GeoCandidate,
  GeoZone,
  IntersectionOverlay,
  InvestigationStatus,
  ModelConfigOverride,
  ReverseImageSample,
  ThinkingLevel,
  VisualVerificationResult,
} from "../../types/geoint";
import { CenterWorkflowOverlay } from "./CenterWorkflowOverlay";
import { MapHudOverlay } from "./MapHudOverlay";
import { OceanIrStarfieldCanvas } from "./OceanIrStarfieldCanvas";
import { buildGeodesicCircleGeoJson, loadRavenMapStyle, type MapBaseMode } from "./mapStyles";
import { createOceanIrAtmosphereLayer, type OceanIrAtmosphereLayer } from "./oceanIrAtmosphereLayer";

interface TacticalGlobeMapProps {
  hasPendingFile: boolean;
  filename: string | null;
  status: InvestigationStatus;
  isFinalLocked: boolean;
  excludedCount: number;
  activeAgent: string | null;
  activeStep: string | null;
  activeModel: string | null;
  currentCycle: number;
  timeBudgetSeconds: number | null;
  startedAtMs: number | null;
  errorMessage: string | null;
  zoneHistory: GeoZone[];
  intersectionOverlay: IntersectionOverlay | null;
  candidates: GeoCandidate[];
  verifications: VisualVerificationResult[];
  reverseSamples: ReverseImageSample[];
  verdict: FinalVerdict | null;
  selectedCandidateId: string | null;
  defaultThinking: ThinkingLevel;
  defaultTimeBudget: number | null;
  baseOverride: ModelConfigOverride;
  onSelectCandidate: (candidateId: string) => void;
  onDecideReverseSample: (sampleId: string, decision: "pending" | "confirmed" | "rejected") => void;
  onStartCycle1: (override: ModelConfigOverride) => void;
  onRunNextCycle: (payload: DrilldownPayload) => void;
  onStepBackCycle: () => void;
  onRetryCycle: (override: ModelConfigOverride) => void;
  onDismissError: () => void;
  onLockFinal: (candidateId?: string | null) => void;
  onCancel: () => void;
}

function easeInOutCubic(t: number): number {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

function zoomFromErrorMeters(errorM: number): number {
  if (errorM <= 50) return 17.4;
  if (errorM <= 180) return 16.2;
  if (errorM <= 600) return 14.6;
  if (errorM <= 1800) return 13.2;
  if (errorM <= 5000) return 11.6;
  if (errorM <= 15000) return 10.1;
  if (errorM <= 40000) return 8.6;
  if (errorM <= 90000) return 7.3;
  return 6.2;
}

function createFinalLockReticle(verdict: FinalVerdict): HTMLDivElement {
  const wrapper = document.createElement("div");
  wrapper.className = "relative pointer-events-none select-none";
  wrapper.style.width = "0px";
  wrapper.style.height = "0px";

  wrapper.innerHTML = `
    <div class="raven-target-pulse absolute left-0 top-0 h-16 w-16 rounded-full border border-white/55"></div>
    <div class="raven-target-spin absolute left-0 top-0 h-11 w-11 rounded-full border border-dashed border-zinc-300/80"></div>
    <div class="absolute left-0 top-0 -translate-x-1/2 -translate-y-1/2 h-3 w-3 rounded-full bg-emerald-400 shadow-[0_0_14px_rgba(16,185,129,0.9)] ring-4 ring-white/20"></div>
    <div class="absolute left-0 top-8 -translate-x-1/2 whitespace-nowrap rounded-lg ocean-glass px-2.5 py-1 font-mono text-[10px] text-zinc-100">
      LOCKED · ${verdict.lat.toFixed(5)}, ${verdict.lng.toFixed(5)}
    </div>
  `;
  return wrapper;
}

export function TacticalGlobeMap({
  hasPendingFile,
  filename,
  status,
  isFinalLocked,
  excludedCount,
  activeAgent,
  activeStep,
  activeModel,
  currentCycle,
  timeBudgetSeconds,
  startedAtMs,
  errorMessage,
  zoneHistory,
  intersectionOverlay,
  candidates,
  verifications,
  reverseSamples,
  verdict,
  selectedCandidateId,
  defaultThinking,
  defaultTimeBudget,
  baseOverride,
  onSelectCandidate,
  onDecideReverseSample,
  onStartCycle1,
  onRunNextCycle,
  onStepBackCycle,
  onRetryCycle,
  onDismissError,
  onLockFinal,
  onCancel,
}: TacticalGlobeMapProps) {
  const mapContainerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const atmosphereLayerRef = useRef<OceanIrAtmosphereLayer | null>(null);
  const markersRef = useRef<maplibregl.Marker[]>([]);
  const targetMarkerRef = useRef<maplibregl.Marker | null>(null);
  const userInteractedRef = useRef<boolean>(false);
  const lastZoomedCycleRef = useRef<string | null>(null);

  const [mapReady, setMapReady] = useState(false);
  const [baseMode, setBaseMode] = useState<MapBaseMode>("dark");
  const [isGlobe, setIsGlobe] = useState(true);
  const [showVennZones, setShowVennZones] = useState(true);
  const [cameraHud, setCameraHud] = useState({ lat: 24.0, lng: 18.0, zoom: 1.55, pitch: 8, bearing: 0 });

  const latestCycleCandidates = useMemo(() => {
    if (candidates.length === 0) return [];
    const maxC = Math.max(...candidates.map((c) => c.cycle));
    return candidates.filter((c) => c.cycle === maxC).sort((a, b) => a.rank - b.rank);
  }, [candidates]);

  const focusedCandidate =
    latestCycleCandidates.find((c) => c.id === selectedCandidateId) ??
    latestCycleCandidates[0] ??
    null;

  const verifByCandidate = useMemo(() => {
    const m = new Map<string, VisualVerificationResult>();
    for (const v of verifications) m.set(v.candidate_id, v);
    return m;
  }, [verifications]);

  // 1. Initialisation du Globe 3D OceanIR (monochrome argenté & noir sans traits oranges)
  useEffect(() => {
    if (!mapContainerRef.current || mapRef.current) return;
    let cancelled = false;
    let ro: ResizeObserver | null = null;

    void loadRavenMapStyle().then((style) => {
      if (cancelled || !mapContainerRef.current || mapRef.current) return;

      const map = new maplibregl.Map({
        container: mapContainerRef.current,
        style,
        center: [18.0, 24.0],
        zoom: 1.55,
        pitch: 8,
        bearing: 0,
        maxPitch: 70,
        canvasContextAttributes: { antialias: true, alpha: true },
        attributionControl: { compact: true },
      });

      map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "bottom-right");

      const mountOceanIrAtmosphere = () => {
        if (map.getLayer("oceanir-globe-lighting")) return;
        const atmosphereLayer = createOceanIrAtmosphereLayer();
        atmosphereLayerRef.current = atmosphereLayer;
        const styleLayers = map.getStyle()?.layers ?? [];
        const firstSymbolId = styleLayers.find((l) => l.type === "symbol")?.id;
        const beforeId = firstSymbolId ?? (map.getLayer("search-zone-active-fill") ? "search-zone-active-fill" : undefined);
        map.addLayer(atmosphereLayer, beforeId);
      };

      const stopIdleSpin = () => {
        userInteractedRef.current = true;
      };
      map.on("mousedown", stopIdleSpin);
      map.on("touchstart", stopIdleSpin);
      map.on("wheel", stopIdleSpin);

      map.on("move", () => {
        const center = map.getCenter();
        setCameraHud({
          lat: center.lat,
          lng: center.lng,
          zoom: map.getZoom(),
          pitch: map.getPitch(),
          bearing: map.getBearing(),
        });
      });

      map.on("style.load", () => {
        map.setProjection({ type: "globe" });
        mountOceanIrAtmosphere();
      });

      map.on("load", () => {
        map.setProjection({ type: "globe" });
        mountOceanIrAtmosphere();
        setMapReady(true);
      });

      ro = new ResizeObserver(() => {
        map.resize();
      });
      ro.observe(mapContainerRef.current);

      mapRef.current = map;
    });

    return () => {
      cancelled = true;
      ro?.disconnect();
      markersRef.current.forEach((m) => m.remove());
      targetMarkerRef.current?.remove();
      atmosphereLayerRef.current = null;
      mapRef.current?.remove();
      mapRef.current = null;
      setMapReady(false);
    };
  }, []);

  // 2. Rotation lente du globe en veille
  useEffect(() => {
    if (!mapReady || status !== "idle" || hasPendingFile || verdict || zoneHistory.length > 0) return;
    userInteractedRef.current = false;

    let rafId = 0;
    const tick = () => {
      const map = mapRef.current;
      if (!map || userInteractedRef.current || !isGlobe) return;
      const center = map.getCenter();
      map.jumpTo({ center: [center.lng + 0.03, center.lat] });
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [mapReady, status, hasPendingFile, verdict, zoneHistory.length, isGlobe]);

  // 3. Bascule OceanIR <-> Satellite Esri
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    const isSat = baseMode === "satellite";
    if (map.getLayer("esri-dark-base-layer")) {
      map.setLayoutProperty("esri-dark-base-layer", "visibility", isSat ? "none" : "visible");
    }
    if (map.getLayer("3d-buildings")) {
      map.setLayoutProperty("3d-buildings", "visibility", isSat ? "none" : "visible");
    }
    if (map.getLayer("esri-satellite-layer")) {
      map.setLayoutProperty("esri-satellite-layer", "visibility", isSat ? "visible" : "none");
    }
    atmosphereLayerRef.current?.setSatelliteMode(isSat);
  }, [baseMode, mapReady]);

  // 4. Bascule Globe 3D <-> Plan 2D
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    map.setProjection({ type: isGlobe ? "globe" : "mercator" });
  }, [isGlobe, mapReady]);

  // 5. Rayon d'incertitude du candidat de fin de cycle (disparaît proprement au Résultat Final !)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;

    const activeSrc = map.getSource("search-zone-active") as maplibregl.GeoJSONSource | undefined;
    if (!activeSrc) return;

    // En cours de chargement OU résultat final verrouillé -> aucun cercle affiché !
    if (status !== "completed" || isFinalLocked || !focusedCandidate) {
      activeSrc.setData({ type: "FeatureCollection", features: [] });
      return;
    }

    const radiusKm = Math.max(0.025, focusedCandidate.uncertainty_radius_m / 1000);
    activeSrc.setData(
      buildGeodesicCircleGeoJson(focusedCandidate.lng, focusedCandidate.lat, radiusKm)
    );
  }, [status, isFinalLocked, focusedCandidate, mapReady]);

  // 5b. Couches Venn d'intersection Cycle 2 (ellipses violettes par élément, recouvrements verts, noyau rouge)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    const vennSrc = map.getSource("intersection-venn") as maplibregl.GeoJSONSource | undefined;
    if (!vennSrc) return;

    if (!intersectionOverlay || !showVennZones || isFinalLocked) {
      vennSrc.setData({ type: "FeatureCollection", features: [] });
      return;
    }
    vennSrc.setData(intersectionOverlay.geojson);
  }, [intersectionOverlay, showVennZones, isFinalLocked, mapReady]);

  // 6. Marqueurs candidats argentés sobres (wrapper neutre MapLibre sans saut au survol)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;

    markersRef.current.forEach((m) => m.remove());
    markersRef.current = [];

    if (status !== "completed" || isFinalLocked) return;

    for (const cand of latestCycleCandidates) {
      const verif = verifByCandidate.get(cand.id);
      const isSelected = cand.id === focusedCandidate?.id;
      const confirmed = (verif?.visual_match_score ?? 0) >= 80;

      const anchorWrapper = document.createElement("div");
      anchorWrapper.className = "flex items-center justify-center";

      const innerBtn = document.createElement("button");
      innerBtn.type = "button";
      innerBtn.className = `flex h-7 w-7 items-center justify-center rounded-full font-mono text-[11px] font-semibold shadow-xl transition-transform duration-150 hover:scale-110 cursor-pointer ${
        isSelected
          ? "bg-white text-black ring-4 ring-white/25"
          : "bg-zinc-900/90 text-zinc-200 border border-white/25"
      } ${confirmed ? "ring-emerald-400/50" : ""}`;
      innerBtn.textContent = `${cand.rank}`;
      innerBtn.onclick = () => onSelectCandidate(cand.id);
      anchorWrapper.appendChild(innerBtn);

      const popupHtml = `
        <div class="min-w-[190px] text-xs space-y-1">
          <div class="font-semibold text-zinc-100">#${cand.rank} · ${cand.name}</div>
          ${cand.street_hint ? `<div class="text-[11px] text-zinc-300">${cand.street_hint}</div>` : ""}
          <div class="font-mono text-[10px] text-zinc-400">${cand.lat.toFixed(5)}, ${cand.lng.toFixed(5)} · ±${Math.round(cand.uncertainty_radius_m)}m</div>
        </div>
      `;

      const marker = new maplibregl.Marker({ element: anchorWrapper, anchor: "center" })
        .setLngLat([cand.lng, cand.lat])
        .setPopup(new maplibregl.Popup({ offset: 16, closeButton: false }).setHTML(popupHtml))
        .addTo(map);

      markersRef.current.push(marker);
    }
  }, [status, isFinalLocked, latestCycleCandidates, verifByCandidate, focusedCandidate, onSelectCandidate, mapReady]);

  // 7. Fin de cycle : zoom fluide sur le 1er candidat du cycle (ou sur le candidat cliqué)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady || status !== "completed" || isFinalLocked || !focusedCandidate) return;

    const cycleKey = `${currentCycle}:${focusedCandidate.id}`;
    if (lastZoomedCycleRef.current === cycleKey) return;
    lastZoomedCycleRef.current = cycleKey;
    userInteractedRef.current = true;

    map.flyTo({
      center: [focusedCandidate.lng, focusedCandidate.lat],
      zoom: zoomFromErrorMeters(focusedCandidate.uncertainty_radius_m),
      pitch: focusedCandidate.uncertainty_radius_m <= 800 ? 52 : 34,
      duration: 3400,
      curve: 1.5,
      easing: easeInOutCubic,
      essential: true,
    });
  }, [status, isFinalLocked, currentCycle, focusedCandidate, mapReady]);

  // 8. Verrouillage du Résultat Final : réticule épuré + plongée cinématique lente Raven
  const triggerFinalCinematicZoom = useCallback((target: FinalVerdict, startFromOrbit = false) => {
    const map = mapRef.current;
    if (!map) return;
    userInteractedRef.current = true;

    const executeDive = () => {
      map.flyTo({
        center: [target.lng, target.lat],
        zoom: Math.max(16.2, zoomFromErrorMeters(target.estimated_error_m)),
        pitch: 58,
        bearing: target.best_evidence_photo?.compass_angle_deg ?? -18,
        duration: 4800,
        curve: 1.6,
        easing: easeInOutCubic,
        essential: true,
      });
    };

    if (startFromOrbit) {
      map.jumpTo({
        center: [target.lng - 12, Math.max(-55, Math.min(55, target.lat - 7))],
        zoom: 2.3,
        pitch: 15,
        bearing: 0,
      });
      window.setTimeout(executeDive, 120);
    } else {
      executeDive();
    }
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;

    targetMarkerRef.current?.remove();
    targetMarkerRef.current = null;

    if (!isFinalLocked || !verdict) return;

    targetMarkerRef.current = new maplibregl.Marker({
      element: createFinalLockReticle(verdict),
      anchor: "center",
    })
      .setLngLat([verdict.lng, verdict.lat])
      .addTo(map);

    triggerFinalCinematicZoom(verdict, false);
  }, [isFinalLocked, verdict, mapReady, triggerFinalCinematicZoom]);

  return (
    <section className="raven-space-backdrop relative flex-1 min-w-0 h-full overflow-hidden">
      <OceanIrStarfieldCanvas
        lng={cameraHud.lng}
        lat={cameraHud.lat}
        bearing={cameraHud.bearing}
        pitch={cameraHud.pitch}
        zoom={cameraHud.zoom}
        isGlobe={isGlobe}
      />
      <div ref={mapContainerRef} className="relative z-10 h-full w-full" />

      <CenterWorkflowOverlay
        hasPendingFile={hasPendingFile}
        filename={filename}
        status={status}
        isFinalLocked={isFinalLocked}
        excludedCount={excludedCount}
        currentCycle={currentCycle}
        activeAgent={activeAgent}
        activeStep={activeStep}
        activeModel={activeModel}
        startedAtMs={startedAtMs}
        activeTimeBudget={timeBudgetSeconds}
        errorMessage={errorMessage}
        candidates={candidates}
        verifications={verifications}
        reverseSamples={reverseSamples}
        verdict={verdict}
        selectedCandidateId={selectedCandidateId}
        defaultThinking={defaultThinking}
        defaultTimeBudget={defaultTimeBudget}
        baseOverride={baseOverride}
        onSelectCandidate={onSelectCandidate}
        onDecideReverseSample={onDecideReverseSample}
        onStartCycle1={onStartCycle1}
        onRunNextCycle={onRunNextCycle}
        onStepBackCycle={onStepBackCycle}
        onRetryCycle={onRetryCycle}
        onDismissError={onDismissError}
        onLockFinal={onLockFinal}
        onCancel={onCancel}
      />

      <MapHudOverlay
        baseMode={baseMode}
        isGlobe={isGlobe}
        isFinalLocked={isFinalLocked}
        cameraHud={cameraHud}
        verdict={verdict}
        intersectionOverlay={intersectionOverlay}
        showVennZones={showVennZones}
        onToggleVennZones={() => setShowVennZones((v) => !v)}
        onToggleBaseMode={setBaseMode}
        onToggleProjection={() => setIsGlobe((g) => !g)}
        onReplayCinematicZoom={() => verdict && triggerFinalCinematicZoom(verdict, true)}
      />
    </section>
  );
}
