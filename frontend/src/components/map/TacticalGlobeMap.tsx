import maplibregl from "maplibre-gl";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { resolveGeoAreaAt } from "../../services/api";
import type {
  AdversarialAuditReport,
  CausalSceneReconstruction,
  DrilldownPayload,
  FinalVerdict,
  GeoCandidate,
  GeoZone,
  GlobalPlaceResult,
  IntersectionOverlay,
  InvestigationStatus,
  ModelConfigOverride,
  NeuralGeoCluster,
  PredefinedSearchArea,
  ReverseImageSample,
  SearchAreaType,
  ThinkingLevel,
  VisualVerificationResult,
} from "../../types/geoint";
import { CenterWorkflowOverlay } from "./CenterWorkflowOverlay";
import { MapHudOverlay } from "./MapHudOverlay";
import { RavenStarfieldCanvas } from "./RavenStarfieldCanvas";
import { SpecificSearchOverlay } from "./SpecificSearchOverlay";
import {
  buildAreaFeatureCollection,
  buildGeodesicCircleGeoJson,
  loadRavenMapStyle,
  pointInGeoJsonGeometry,
  type MapBaseMode,
} from "./mapStyles";
import { createRavenAtmosphereLayer, type RavenAtmosphereLayer } from "./ravenAtmosphereLayer";

interface TacticalGlobeMapProps {
  hasPendingFile: boolean;
  filename: string | null;
  photoCount: number;
  specificSearchMode: boolean;
  predefinedArea: PredefinedSearchArea | null;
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
  adversarialAudits: AdversarialAuditReport[];
  causalScene: CausalSceneReconstruction | null;
  neuralGeoClusters: NeuralGeoCluster[];
  reverseSamples: ReverseImageSample[];
  verdict: FinalVerdict | null;
  selectedCandidateId: string | null;
  defaultThinking: ThinkingLevel;
  defaultTimeBudget: number | null;
  baseOverride: ModelConfigOverride;
  onToggleSpecificSearchMode: (enabled: boolean) => void;
  onSelectPredefinedArea: (area: PredefinedSearchArea | null) => void;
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
    <div class="absolute left-0 top-8 -translate-x-1/2 whitespace-nowrap rounded-lg raven-glass px-2.5 py-1 font-mono text-[10px] text-zinc-100">
      LOCKED · ${verdict.lat.toFixed(5)}, ${verdict.lng.toFixed(5)}
    </div>
  `;
  return wrapper;
}

function createExplorePinMarker(label: string, lat: number, lng: number): HTMLDivElement {
  const wrapper = document.createElement("div");
  wrapper.className = "relative pointer-events-none select-none";
  wrapper.style.width = "0px";
  wrapper.style.height = "0px";
  const safeLabel = label.replace(/[<>&"]/g, "");
  wrapper.innerHTML = `
    <div class="raven-target-pulse absolute left-0 top-0 h-11 w-11 rounded-full border border-white/45"></div>
    <div class="absolute left-0 top-0 -translate-x-1/2 -translate-y-1/2 h-2.5 w-2.5 rounded-full bg-white shadow-[0_0_12px_rgba(255,255,255,0.9)] ring-4 ring-white/20"></div>
    <div class="absolute left-0 top-6 -translate-x-1/2 whitespace-nowrap rounded-lg raven-glass px-2 py-0.5 font-mono text-[10px] text-zinc-100 max-w-[220px] truncate">
      ${safeLabel} · ${lat.toFixed(4)}, ${lng.toFixed(4)}
    </div>
  `;
  return wrapper;
}

export function TacticalGlobeMap({
  hasPendingFile,
  filename,
  photoCount,
  specificSearchMode,
  predefinedArea,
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
  adversarialAudits,
  causalScene,
  neuralGeoClusters,
  reverseSamples,
  verdict,
  selectedCandidateId,
  defaultThinking,
  defaultTimeBudget,
  baseOverride,
  onToggleSpecificSearchMode,
  onSelectPredefinedArea,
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
  const atmosphereLayerRef = useRef<RavenAtmosphereLayer | null>(null);
  const markersRef = useRef<maplibregl.Marker[]>([]);
  const targetMarkerRef = useRef<maplibregl.Marker | null>(null);
  const exploreMarkerRef = useRef<maplibregl.Marker | null>(null);
  const userInteractedRef = useRef<boolean>(false);
  const lastZoomedCycleRef = useRef<string | null>(null);
  const areaSpatialCacheRef = useRef<Map<string, PredefinedSearchArea[]>>(new Map());
  const hoveredAreaRef = useRef<PredefinedSearchArea | null>(null);

  const [mapReady, setMapReady] = useState(false);
  const [baseMode, setBaseMode] = useState<MapBaseMode>("dark");
  const [isGlobe, setIsGlobe] = useState(true);
  const [showRelief, setShowRelief] = useState(true);
  const [showVennZones, setShowVennZones] = useState(true);
  const [explorePin, setExplorePin] = useState<{ label: string; lat: number; lng: number } | null>(null);
  const [hoverScope, setHoverScope] = useState<SearchAreaType>("region");
  const [hoveredArea, setHoveredArea] = useState<PredefinedSearchArea | null>(null);
  const [searchPreviewArea, setSearchPreviewArea] = useState<PredefinedSearchArea | null>(null);
  const [hoverPendingLabel, setHoverPendingLabel] = useState<string | null>(null);
  const [hoverQuickCircle, setHoverQuickCircle] = useState<GeoJSON.FeatureCollection | null>(null);
  const [isResolvingHover, setIsResolvingHover] = useState(false);
  const [cursorScreenPos, setCursorScreenPos] = useState<{ x: number; y: number } | null>(null);
  const [cameraHud, setCameraHud] = useState({ lat: 24.0, lng: 18.0, zoom: 1.55, pitch: 8, bearing: 0 });

  useEffect(() => {
    hoveredAreaRef.current = hoveredArea;
  }, [hoveredArea]);

  const cacheAreaPolygon = useCallback((bucket: string, area: PredefinedSearchArea) => {
    const mapCache = areaSpatialCacheRef.current;
    const list = mapCache.get(bucket) ?? [];
    const filtered = list.filter((a) => a.id !== area.id);
    filtered.unshift(area);
    mapCache.set(bucket, filtered.slice(0, 60));
  }, []);

  const flyToPredefinedArea = useCallback((area: PredefinedSearchArea) => {
    const map = mapRef.current;
    if (!map) return;
    userInteractedRef.current = true;
    const [minLng, minLat, maxLng, maxLat] = area.bbox;
    const spanLng = Math.abs(maxLng - minLng);
    const spanLat = Math.abs(maxLat - minLat);
    if (
      Number.isFinite(minLng) &&
      Number.isFinite(maxLng) &&
      spanLng > 0.002 &&
      spanLng < 160 &&
      spanLat > 0.002 &&
      spanLat < 120
    ) {
      map.fitBounds(
        [
          [minLng, minLat],
          [maxLng, maxLat],
        ],
        {
          padding: { top: 165, bottom: 195, left: 60, right: 60 },
          maxZoom: area.area_type === "city" ? 11.6 : 7.4,
          duration: 1350,
          essential: true,
        }
      );
      return;
    }
    map.flyTo({
      center: [area.lng, area.lat],
      zoom: area.area_type === "city" ? 10.6 : 6.2,
      pitch: 18,
      duration: 1350,
      essential: true,
    });
  }, []);

  const handleSelectAreaAndFly = useCallback(
    (area: PredefinedSearchArea | null) => {
      onSelectPredefinedArea(area);
      if (area) {
        cacheAreaPolygon(area.area_type, area);
        flyToPredefinedArea(area);
      }
    },
    [cacheAreaPolygon, flyToPredefinedArea, onSelectPredefinedArea]
  );

  const handlePreviewAreaFromSearch = useCallback(
    (area: PredefinedSearchArea | null) => {
      setSearchPreviewArea(area);
      if (area) {
        cacheAreaPolygon(area.area_type, area);
      }
    },
    [cacheAreaPolygon]
  );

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

  // 1. Initialize the Open-Raven 3D Globe (monochrome dark relief + silver tactical accents)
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
        maxPitch: 75,
        canvasContextAttributes: { antialias: true, alpha: true },
        attributionControl: { compact: true },
      });

      map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "bottom-right");

      const mountRavenAtmosphere = () => {
        if (map.getLayer("raven-globe-lighting")) return;
        const atmosphereLayer = createRavenAtmosphereLayer();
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
        mountRavenAtmosphere();
      });

      map.on("load", () => {
        map.setProjection({ type: "globe" });
        mountRavenAtmosphere();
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
      exploreMarkerRef.current?.remove();
      atmosphereLayerRef.current = null;
      mapRef.current?.remove();
      mapRef.current = null;
      setMapReady(false);
    };
  }, []);

  // 2. Slow idle globe rotation (disabled in Specific Search mode for accurate hovering)
  useEffect(() => {
    if (
      !mapReady ||
      status !== "idle" ||
      hasPendingFile ||
      specificSearchMode ||
      verdict ||
      zoneHistory.length > 0
    ) {
      return;
    }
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
  }, [mapReady, status, hasPendingFile, specificSearchMode, verdict, zoneHistory.length, isGlobe]);

  // 2b. Specific Search mode: highlight region or city on hover + click to select
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;

    if (!specificSearchMode || status !== "idle") {
      setHoveredArea(null);
      setSearchPreviewArea(null);
      setHoverPendingLabel(null);
      setHoverQuickCircle(null);
      setIsResolvingHover(false);
      setCursorScreenPos(null);
      map.getCanvas().style.cursor = "";
      return;
    }

    const canvas = map.getCanvas();
    canvas.style.cursor = "crosshair";

    // Slightly accentuate regional borders during interactive selection
    const stateBorderLayers = (map.getStyle()?.layers ?? [])
      .filter((l) => l.id.startsWith("boundary_state"))
      .map((l) => l.id);
    for (const lid of stateBorderLayers) {
      try {
        map.setPaintProperty(lid, "line-color", "#52525b");
        map.setPaintProperty(lid, "line-opacity", 0.72);
      } catch {
        // ignore style transitions
      }
    }

    let isDragging = false;
    let debounceTimer: number | null = null;
    let activeAbort: AbortController | null = null;

    const onDragStart = () => {
      isDragging = true;
      if (debounceTimer !== null) {
        window.clearTimeout(debounceTimer);
        debounceTimer = null;
      }
      activeAbort?.abort();
    };
    const onDragEnd = () => {
      isDragging = false;
    };

    const queryInstantVectorHint = (
      point: maplibregl.Point,
      zoom: number
    ): { name: string; lng: number; lat: number; radiusKm: number } | null => {
      const candidateLayers =
        hoverScope === "city"
          ? ["place_capital", "place_city_large", "place_city", "place_town"]
          : zoom < 3.4
            ? ["place_country_major", "place_country_1", "place_country", "place_country_minor", "place_country_2"]
            : [];
      const existing = candidateLayers.filter((id) => Boolean(map.getLayer(id)));
      if (existing.length === 0) return null;
      try {
        const pad = 22;
        const feats = map.queryRenderedFeatures(
          [
            [point.x - pad, point.y - pad],
            [point.x + pad, point.y + pad],
          ],
          { layers: existing }
        );
        const f = feats[0];
        if (!f || !f.properties) return null;
        const name = String(f.properties["name:en"] || f.properties.name || f.properties["name:fr"] || "").trim();
        if (!name || f.geometry.type !== "Point") return null;
        const [fLng, fLat] = f.geometry.coordinates as [number, number];
        return {
          name,
          lng: fLng,
          lat: fLat,
          radiusKm: hoverScope === "city" ? 9 : 220,
        };
      } catch {
        return null;
      }
    };

    const onMouseMove = (e: maplibregl.MapMouseEvent) => {
      setCursorScreenPos({ x: e.point.x, y: e.point.y });
      if (isDragging) return;

      const zoom = map.getZoom();
      const lat = e.lngLat.lat;
      const lng = ((e.lngLat.lng + 180) % 360 + 360) % 360 - 180;
      const bucket = hoverScope === "region" && zoom < 3.2 ? "country" : hoverScope;

      // 1. Check client-side spatial cache first in 0 ms (already-known polygon)
      const cachedList = areaSpatialCacheRef.current.get(bucket) ?? [];
      for (const cached of cachedList) {
        const [minLng, minLat, maxLng, maxLat] = cached.bbox;
        if (lng >= minLng && lng <= maxLng && lat >= minLat && lat <= maxLat) {
          if (pointInGeoJsonGeometry(lng, lat, cached.geojson)) {
            if (debounceTimer !== null) {
              window.clearTimeout(debounceTimer);
              debounceTimer = null;
            }
            activeAbort?.abort();
            setHoverPendingLabel(null);
            setHoverQuickCircle(null);
            setIsResolvingHover(false);
            if (hoveredAreaRef.current?.id !== cached.id) {
              setHoveredArea(cached);
            }
            return;
          }
        }
      }

      // 2. Instant hint from OpenMapTiles vector tiles (0 ms)
      const hint = queryInstantVectorHint(e.point, zoom);
      if (hint) {
        setHoverPendingLabel(hint.name);
        setHoverQuickCircle(buildGeodesicCircleGeoJson(hint.lng, hint.lat, hint.radiusKm, 48));
      } else {
        setHoverPendingLabel(null);
        setHoverQuickCircle(null);
      }

      // 3. Exact administrative boundary resolution (GeoJSON polygon) debounced to 220 ms
      if (debounceTimer !== null) window.clearTimeout(debounceTimer);
      activeAbort?.abort();
      const targetLat = hint ? hint.lat : lat;
      const targetLng = hint ? hint.lng : lng;

      debounceTimer = window.setTimeout(() => {
        const ctrl = new AbortController();
        activeAbort = ctrl;
        setIsResolvingHover(true);
        void resolveGeoAreaAt(targetLat, targetLng, hoverScope, zoom, ctrl.signal)
          .then((area) => {
            if (ctrl.signal.aborted) return;
            setHoverPendingLabel(null);
            setHoverQuickCircle(null);
            if (area) {
              cacheAreaPolygon(bucket, area);
              setHoveredArea(area);
            } else {
              setHoveredArea(null);
            }
          })
          .catch(() => {
            // ignore abort / transient hiccup
          })
          .finally(() => {
            if (!ctrl.signal.aborted) {
              setIsResolvingHover(false);
            }
          });
      }, 220);
    };

    const onMouseLeave = () => {
      if (debounceTimer !== null) {
        window.clearTimeout(debounceTimer);
        debounceTimer = null;
      }
      activeAbort?.abort();
      setCursorScreenPos(null);
      setHoveredArea(null);
      setHoverPendingLabel(null);
      setHoverQuickCircle(null);
      setIsResolvingHover(false);
    };

    const onMapClick = (e: maplibregl.MapMouseEvent) => {
      if (isDragging) return;
      const zoom = map.getZoom();
      const lat = e.lngLat.lat;
      const lng = ((e.lngLat.lng + 180) % 360 + 360) % 360 - 180;
      const bucket = hoverScope === "region" && zoom < 3.2 ? "country" : hoverScope;

      const currentHover = hoveredAreaRef.current;
      if (
        currentHover &&
        currentHover.area_type === hoverScope &&
        pointInGeoJsonGeometry(lng, lat, currentHover.geojson)
      ) {
        handleSelectAreaAndFly(currentHover);
        return;
      }

      // If the user clicks quickly before the debounce completes, resolve and select immediately
      if (debounceTimer !== null) {
        window.clearTimeout(debounceTimer);
        debounceTimer = null;
      }
      activeAbort?.abort();
      const ctrl = new AbortController();
      activeAbort = ctrl;
      setIsResolvingHover(true);
      void resolveGeoAreaAt(lat, lng, hoverScope, zoom, ctrl.signal)
        .then((area) => {
          if (ctrl.signal.aborted || !area) return;
          cacheAreaPolygon(bucket, area);
          setHoveredArea(area);
          handleSelectAreaAndFly(area);
        })
        .catch(() => {
          // ignore
        })
        .finally(() => {
          if (!ctrl.signal.aborted) {
            setIsResolvingHover(false);
          }
        });
    };

    map.on("dragstart", onDragStart);
    map.on("dragend", onDragEnd);
    map.on("mousemove", onMouseMove);
    map.on("click", onMapClick);
    canvas.addEventListener("mouseleave", onMouseLeave);

    return () => {
      if (debounceTimer !== null) window.clearTimeout(debounceTimer);
      activeAbort?.abort();
      map.off("dragstart", onDragStart);
      map.off("dragend", onDragEnd);
      map.off("mousemove", onMouseMove);
      map.off("click", onMapClick);
      canvas.removeEventListener("mouseleave", onMouseLeave);
      canvas.style.cursor = "";
      for (const lid of stateBorderLayers) {
        try {
          map.setPaintProperty(lid, "line-color", "#303030");
          map.setPaintProperty(lid, "line-opacity", 0.45);
        } catch {
          // ignore
        }
      }
    };
  }, [mapReady, specificSearchMode, status, hoverScope, cacheAreaPolygon, handleSelectAreaAndFly]);

  // 2c. Render highlight polygons (hover + selected area) on the 3D map
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;

    const hoverSrc = map.getSource("predefined-area-hover") as maplibregl.GeoJSONSource | undefined;
    const selectedSrc = map.getSource("predefined-area-selected") as maplibregl.GeoJSONSource | undefined;

    if (hoverSrc) {
      if (!specificSearchMode || status !== "idle") {
        hoverSrc.setData({ type: "FeatureCollection", features: [] });
      } else {
        const preview = searchPreviewArea ?? hoveredArea;
        if (preview) {
          hoverSrc.setData(
            buildAreaFeatureCollection(preview.geojson, { label: preview.short_name })
          );
        } else if (hoverQuickCircle) {
          hoverSrc.setData(hoverQuickCircle);
        } else {
          hoverSrc.setData({ type: "FeatureCollection", features: [] });
        }
      }
    }

    if (selectedSrc) {
      if (predefinedArea && !isFinalLocked && (specificSearchMode || status !== "idle")) {
        selectedSrc.setData(
          buildAreaFeatureCollection(predefinedArea.geojson, { label: predefinedArea.short_name })
        );
      } else {
        selectedSrc.setData({ type: "FeatureCollection", features: [] });
      }
    }
  }, [
    mapReady,
    specificSearchMode,
    status,
    isFinalLocked,
    searchPreviewArea,
    hoveredArea,
    hoverQuickCircle,
    predefinedArea,
  ]);

  // 3. Toggle Tactical Dark <-> Esri Satellite + Dark Mountain Relief (Hillshade & 3D Terrain)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    const isSat = baseMode === "satellite";
    if (map.getLayer("esri-dark-base-layer")) {
      map.setLayoutProperty("esri-dark-base-layer", "visibility", isSat ? "none" : "visible");
    }
    if (map.getLayer("raven-mountain-hillshade")) {
      map.setLayoutProperty("raven-mountain-hillshade", "visibility", showRelief && !isSat ? "visible" : "none");
    }
    if (map.getLayer("3d-buildings")) {
      map.setLayoutProperty("3d-buildings", "visibility", isSat ? "none" : "visible");
    }
    if (map.getLayer("esri-satellite-layer")) {
      map.setLayoutProperty("esri-satellite-layer", "visibility", isSat ? "visible" : "none");
    }
    try {
      if (showRelief && map.getSource("raven-terrain-dem")) {
        map.setTerrain({ source: "raven-terrain-dem", exaggeration: 1.45 });
      } else {
        map.setTerrain(null);
      }
    } catch {
      // ignore transient terrain switch error while tiles settle
    }
    atmosphereLayerRef.current?.setSatelliteMode(isSat);
  }, [baseMode, showRelief, mapReady]);

  // 3b. Global Globe Search: fly to any place or coordinates + drop a temporary exploration pin
  const handleSelectGlobalPlace = useCallback((place: GlobalPlaceResult) => {
    const map = mapRef.current;
    if (!map) return;
    userInteractedRef.current = true;
    setExplorePin({ label: place.name, lat: place.lat, lng: place.lng });

    exploreMarkerRef.current?.remove();
    exploreMarkerRef.current = new maplibregl.Marker({
      element: createExplorePinMarker(place.name, place.lat, place.lng),
      anchor: "center",
    })
      .setLngLat([place.lng, place.lat])
      .addTo(map);

    if (place.bbox && place.bbox.length === 4) {
      const [minLng, minLat, maxLng, maxLat] = place.bbox;
      const spanLng = Math.abs(maxLng - minLng);
      const spanLat = Math.abs(maxLat - minLat);
      if (spanLng > 0.004 && spanLng < 140 && spanLat > 0.004 && spanLat < 110) {
        map.fitBounds(
          [
            [minLng, minLat],
            [maxLng, maxLat],
          ],
          {
            padding: { top: 120, bottom: 120, left: 80, right: 80 },
            maxZoom: 13.5,
            duration: 1650,
            essential: true,
          }
        );
        return;
      }
    }

    const targetZoom =
      place.kind === "coordinates"
        ? 14.5
        : place.kind === "country"
          ? 4.6
          : place.kind === "state" || place.kind === "county"
            ? 7.2
            : place.kind === "city" || place.kind === "town"
              ? 11.2
              : 13.6;

    map.flyTo({
      center: [place.lng, place.lat],
      zoom: targetZoom,
      pitch: targetZoom >= 10 ? 45 : 22,
      duration: 1850,
      curve: 1.45,
      easing: easeInOutCubic,
      essential: true,
    });
  }, []);

  const handleClearExplorePin = useCallback(() => {
    exploreMarkerRef.current?.remove();
    exploreMarkerRef.current = null;
    setExplorePin(null);
  }, []);

  // 4. Toggle 3D Globe <-> 2D Flat Map
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    map.setProjection({ type: isGlobe ? "globe" : "mercator" });
  }, [isGlobe, mapReady]);

  // 5. End-of-cycle candidate uncertainty radius (cleanly hidden on Final Result)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;

    const activeSrc = map.getSource("search-zone-active") as maplibregl.GeoJSONSource | undefined;
    if (!activeSrc) return;

    // While loading OR when final result is locked -> hide uncertainty circle
    if (status !== "completed" || isFinalLocked || !focusedCandidate) {
      activeSrc.setData({ type: "FeatureCollection", features: [] });
      return;
    }

    const radiusKm = Math.max(0.025, focusedCandidate.uncertainty_radius_m / 1000);
    activeSrc.setData(
      buildGeodesicCircleGeoJson(focusedCandidate.lng, focusedCandidate.lat, radiusKm)
    );
  }, [status, isFinalLocked, focusedCandidate, mapReady]);

  // 5b. Cycle 2 Venn intersection layers (element zones, partial overlaps, core intersection)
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

  // 6. Subtle silver candidate markers (neutral MapLibre wrapper with no hover jump)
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

  // 7. End of cycle: smooth zoom to top cycle candidate (or clicked candidate)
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

  // 8. Final Result lock: minimal reticle + slow Raven cinematic dive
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
      <RavenStarfieldCanvas
        lng={cameraHud.lng}
        lat={cameraHud.lat}
        bearing={cameraHud.bearing}
        pitch={cameraHud.pitch}
        zoom={cameraHud.zoom}
        isGlobe={isGlobe}
      />
      <div ref={mapContainerRef} className="relative z-10 h-full w-full" />

      {/* Floating tooltip following the cursor during Specific Search hover */}
      {specificSearchMode &&
        status === "idle" &&
        cursorScreenPos &&
        (hoveredArea || hoverPendingLabel) && (
          <div
            className="pointer-events-none absolute z-30 flex items-center gap-2 rounded-xl raven-glass border border-sky-400/45 px-2.5 py-1.5 text-[11px] text-zinc-100 shadow-2xl"
            style={{
              left: Math.max(12, cursorScreenPos.x + 16),
              top: Math.max(12, cursorScreenPos.y - 16),
            }}
          >
            <span className="h-2 w-2 rounded-full bg-sky-400 shadow-[0_0_8px_rgba(56,189,248,0.95)] shrink-0" />
            <div className="leading-tight">
              <div className="font-semibold text-white whitespace-nowrap">
                {hoveredArea ? hoveredArea.short_name : hoverPendingLabel}
              </div>
              <div className="font-mono text-[9px] text-sky-200/90 whitespace-nowrap">
                {hoveredArea
                  ? `${hoveredArea.area_type === "city" ? "City" : "Region"}${hoveredArea.country && hoveredArea.country !== hoveredArea.short_name ? ` · ${hoveredArea.country}` : ""} · Click`
                  : "Loading boundary..."}
              </div>
            </div>
          </div>
        )}

      <SpecificSearchOverlay
        status={status}
        specificSearchMode={specificSearchMode}
        hoverScope={hoverScope}
        selectedArea={predefinedArea}
        hoveredArea={hoveredArea}
        hoverPendingLabel={hoverPendingLabel}
        isResolvingHover={isResolvingHover}
        onToggleSpecificMode={onToggleSpecificSearchMode}
        onChangeHoverScope={(nextScope) => {
          setHoverScope(nextScope);
          setHoveredArea(null);
          setHoverPendingLabel(null);
          setHoverQuickCircle(null);
        }}
        onSelectArea={handleSelectAreaAndFly}
        onPreviewArea={handlePreviewAreaFromSearch}
      />

      <CenterWorkflowOverlay
        hasPendingFile={hasPendingFile}
        filename={filename}
        photoCount={photoCount}
        specificSearchMode={specificSearchMode}
        predefinedArea={predefinedArea}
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
        adversarialAudits={adversarialAudits}
        causalScene={causalScene}
        neuralGeoClusters={neuralGeoClusters}
        reverseSamples={reverseSamples}
        verdict={verdict}
        selectedCandidateId={selectedCandidateId}
        defaultThinking={defaultThinking}
        defaultTimeBudget={defaultTimeBudget}
        baseOverride={baseOverride}
        onToggleSpecificSearchMode={onToggleSpecificSearchMode}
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
        showRelief={showRelief}
        isFinalLocked={isFinalLocked}
        cameraHud={cameraHud}
        verdict={verdict}
        intersectionOverlay={intersectionOverlay}
        showVennZones={showVennZones}
        explorePin={explorePin}
        onToggleVennZones={() => setShowVennZones((v) => !v)}
        onToggleBaseMode={setBaseMode}
        onToggleRelief={() => setShowRelief((r) => !r)}
        onToggleProjection={() => setIsGlobe((g) => !g)}
        onSelectGlobalPlace={handleSelectGlobalPlace}
        onClearExplorePin={handleClearExplorePin}
        onReplayCinematicZoom={() => verdict && triggerFinalCinematicZoom(verdict, true)}
      />
    </section>
  );
}
