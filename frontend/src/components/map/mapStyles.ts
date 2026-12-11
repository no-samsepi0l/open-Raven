import type { LayerSpecification, StyleSpecification } from "maplibre-gl";
import { MAP_TILE_SOURCES } from "../../config";
import type { PredefinedSearchArea } from "../../types/geoint";
import { buildPoiIconMatchExpression } from "./poiBadges";

export type MapBaseMode = "dark" | "satellite";

export const TACTICAL_CIRCLE_MIN_KM = 0.15;
export const TACTICAL_CIRCLE_MAX_KM = 25.0;

/**
 * Transparent MapLibre sky (`alpha: 0` + `atmosphere-blend: 0`) so that:
 * 1. The `#353535` starfield canvas shines crisply behind the globe.
 * 2. MapLibre's native blue Rayleigh atmosphere is disabled in favor of our monochrome Raven shader.
 */
const RAVEN_TRANSPARENT_SKY: StyleSpecification["sky"] = {
  "sky-color": "rgba(0, 0, 0, 0)",
  "horizon-color": "rgba(0, 0, 0, 0)",
  "fog-color": "rgba(0, 0, 0, 0)",
  "sky-horizon-blend": 0,
  "horizon-fog-blend": 0,
  "fog-ground-blend": 0,
  "atmosphere-blend": 0,
};

/**
 * Crisp top-left directional lighting (315° NW) aligned with the Raven globe shader
 * so 3D extruded buildings stand out cleanly against the deep obsidian ground.
 */
const RAVEN_DIRECTIONAL_LIGHT: StyleSpecification["light"] = {
  anchor: "viewport",
  color: "#f4f4f6",
  intensity: 0.68,
  position: [1.45, 315, 42],
};

const HIDDEN_CLUTTER_LAYERS = new Set([
  "place_other",
  "place_state",
  "road_oneway",
  "road_oneway_opposite",
]);

function buildRavenMacroLabelsGeoJson(): GeoJSON.FeatureCollection {
  const continents: Array<{ name: string; coords: [number, number] }> = [
    { name: "EUROPE", coords: [16.5, 49.5] },
    { name: "AFRICA", coords: [19.5, 5.5] },
    { name: "ASIA", coords: [88.0, 48.0] },
    { name: "NORTH AMERICA", coords: [-101.0, 44.0] },
    { name: "SOUTH AMERICA", coords: [-58.0, -14.0] },
    { name: "OCEANIA", coords: [134.5, -24.5] },
  ];

  const oceans: Array<{ name: string; coords: [number, number] }> = [
    { name: "North\nAtlantic\nOcean", coords: [-37.0, 32.0] },
    { name: "South\nAtlantic\nOcean", coords: [-19.0, -24.0] },
    { name: "Indian\nOcean", coords: [77.0, -21.0] },
    { name: "North\nPacific\nOcean", coords: [-152.0, 26.0] },
    { name: "South\nPacific\nOcean", coords: [-128.0, -25.0] },
    { name: "Arctic Ocean", coords: [12.0, 79.0] },
  ];

  return {
    type: "FeatureCollection",
    features: [
      ...continents.map((c) => ({
        type: "Feature" as const,
        properties: { kind: "continent", label: c.name },
        geometry: { type: "Point" as const, coordinates: c.coords },
      })),
      ...oceans.map((o) => ({
        type: "Feature" as const,
        properties: { kind: "ocean", label: o.name },
        geometry: { type: "Point" as const, coordinates: o.coords },
      })),
    ],
  };
}

export function buildGraticuleGeoJson(): GeoJSON.FeatureCollection {
  const features: GeoJSON.Feature[] = [];

  for (let lng = -180; lng <= 180; lng += 30) {
    const coords: [number, number][] = [];
    for (let lat = -80; lat <= 80; lat += 4) coords.push([lng, lat]);
    features.push({
      type: "Feature",
      properties: { kind: "meridian" },
      geometry: { type: "LineString", coordinates: coords },
    });
  }

  for (let lat = -60; lat <= 60; lat += 30) {
    const coords: [number, number][] = [];
    for (let lng = -180; lng <= 180; lng += 4) coords.push([lng, lat]);
    features.push({
      type: "Feature",
      properties: { kind: "parallel" },
      geometry: { type: "LineString", coordinates: coords },
    });
  }

  return { type: "FeatureCollection", features };
}

/**
 * Generates a stable geodesic circle without antimeridian artifacts or hemisphere inversion on the 3D Globe.
 * Returns both a Polygon (subtle fill) and a closed LineString (crisp silver outline).
 */
export function buildGeodesicCircleGeoJson(
  lng: number,
  lat: number,
  radiusKm: number,
  steps = 96
): GeoJSON.FeatureCollection {
  if (!Number.isFinite(lng) || !Number.isFinite(lat) || !Number.isFinite(radiusKm) || radiusKm <= 0) {
    return { type: "FeatureCollection", features: [] };
  }

  const earthRadiusKm = 6371;
  // Clamp visual radius to 650 km to avoid polar distortion or antimeridian crossing
  const clampedKm = Math.max(0.015, Math.min(650, radiusKm));
  const angDist = clampedKm / earthRadiusKm;
  const safeLat = Math.max(-78, Math.min(78, lat));
  const latRad = (safeLat * Math.PI) / 180;
  const lngRad = (lng * Math.PI) / 180;

  // Strict counter-clockwise winding (decreasing bearing) required by GeoJSON/MapLibre Globe to prevent inverted fill
  const ring: [number, number][] = [];
  for (let i = 0; i <= steps; i++) {
    const bearing = -((i / steps) * 2 * Math.PI);
    const sinLat2 =
      Math.sin(latRad) * Math.cos(angDist) +
      Math.cos(latRad) * Math.sin(angDist) * Math.cos(bearing);
    const lat2 = Math.asin(Math.max(-1, Math.min(1, sinLat2)));
    const y = Math.sin(bearing) * Math.sin(angDist) * Math.cos(latRad);
    const x = Math.cos(angDist) - Math.sin(latRad) * Math.sin(lat2);
    // Keep longitude continuous around `lng` without an abrupt ±180° jump
    const dLng = Math.atan2(y, x);
    const lngDeg = ((lngRad + dLng) * 180) / Math.PI;
    const latDeg = Math.max(-84, Math.min(84, (lat2 * 180) / Math.PI));
    ring.push([lngDeg, latDeg]);
  }
  ring[ring.length - 1] = [ring[0][0], ring[0][1]];

  return {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        properties: { kind: "area", radiusKm: clampedKm },
        geometry: { type: "Polygon", coordinates: [ring] },
      },
      {
        type: "Feature",
        properties: { kind: "border", radiusKm: clampedKm },
        geometry: { type: "LineString", coordinates: ring },
      },
    ],
  };
}

const EARTH_RADIUS_KM = 6371.0088;

export function destinationPoint(
  lng: number,
  lat: number,
  distKm: number,
  bearingDeg: number
): [number, number] {
  const angDist = Math.max(0, distKm) / EARTH_RADIUS_KM;
  const safeLat = Math.max(-78, Math.min(78, lat));
  const lat1 = (safeLat * Math.PI) / 180;
  const lng1 = (lng * Math.PI) / 180;
  const brg = (bearingDeg * Math.PI) / 180;

  const sinLat2 =
    Math.sin(lat1) * Math.cos(angDist) +
    Math.cos(lat1) * Math.sin(angDist) * Math.cos(brg);
  const lat2 = Math.asin(Math.max(-1, Math.min(1, sinLat2)));
  const y = Math.sin(brg) * Math.sin(angDist) * Math.cos(lat1);
  const x = Math.cos(angDist) - Math.sin(lat1) * Math.sin(lat2);
  const dLng = Math.atan2(y, x);
  const lngDeg = ((lng1 + dLng) * 180) / Math.PI;
  const latDeg = Math.max(-84, Math.min(84, (lat2 * 180) / Math.PI));
  return [lngDeg, latDeg];
}

export function haversineKm(lat1: number, lng1: number, lat2: number, lng2: number): number {
  const toRad = (deg: number) => (deg * Math.PI) / 180;
  const dLat = toRad(lat2 - lat1);
  const dLng = toRad(lng2 - lng1);
  const a =
    Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLng / 2) * Math.sin(dLng / 2);
  return 2 * EARTH_RADIUS_KM * Math.asin(Math.min(1, Math.sqrt(Math.max(0, a))));
}

export function computeBearingDeg(lat1: number, lng1: number, lat2: number, lng2: number): number {
  const toRad = (deg: number) => (deg * Math.PI) / 180;
  const phi1 = toRad(lat1);
  const phi2 = toRad(lat2);
  const dLam = toRad(lng2 - lng1);
  const y = Math.sin(dLam) * Math.cos(phi2);
  const x = Math.cos(phi1) * Math.sin(phi2) - Math.sin(phi1) * Math.cos(phi2) * Math.cos(dLam);
  return ((Math.atan2(y, x) * 180) / Math.PI + 360) % 360;
}

export function formatCardinal(deg: number): string {
  const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  const idx = Math.round((((deg % 360) + 360) % 360) / 45) % 8;
  return dirs[idx];
}

export function formatCoordPair(lat: number, lng: number): string {
  const ns = lat >= 0 ? "N" : "S";
  const ew = lng >= 0 ? "E" : "W";
  return `${Math.abs(lat).toFixed(4)}°${ns}, ${Math.abs(lng).toFixed(4)}°${ew}`;
}

export function formatTacticalRadius(radiusKm: number): string {
  if (radiusKm < 1) {
    return `${Math.round(radiusKm * 1000)} m`;
  }
  return `${radiusKm >= 10 ? radiusKm.toFixed(1) : radiusKm.toFixed(2)} km`;
}

function buildCcwRing(lng: number, lat: number, radiusKm: number, steps = 96): [number, number][] {
  const ring: [number, number][] = [];
  for (let i = 0; i <= steps; i++) {
    const bearingDeg = -((i / steps) * 360);
    ring.push(destinationPoint(lng, lat, radiusKm, bearingDeg));
  }
  ring[ring.length - 1] = [ring[0][0], ring[0][1]];
  return ring;
}

/**
 * Military tactical geodesic AOI circle (GeoSpy-inspired radar sector):
 * - Translucent radar fill + soft phosphor glow + crisp perimeter
 * - Outer dashed standoff ring (1.05x) + inner 50% range ring
 * - Cardinal N/E/S/W & intercardinal compass ticks + center reticle crosshair
 * - Optional live bearing vector ray & edge handle during click-and-drag
 */
export function buildTacticalCircleGeoJson(
  lng: number,
  lat: number,
  radiusKm: number,
  options?: {
    cursorBearingDeg?: number | null;
    clampedMax?: boolean;
  }
): GeoJSON.FeatureCollection {
  if (!Number.isFinite(lng) || !Number.isFinite(lat) || !Number.isFinite(radiusKm) || radiusKm <= 0) {
    return { type: "FeatureCollection", features: [] };
  }

  const r = Math.max(TACTICAL_CIRCLE_MIN_KM, Math.min(TACTICAL_CIRCLE_MAX_KM, radiusKm));
  const clamped = options?.clampedMax ? 1 : 0;
  const outerRing = buildCcwRing(lng, lat, r, 96);
  const haloRing = buildCcwRing(lng, lat, r * 1.045, 96);
  const innerRing = buildCcwRing(lng, lat, r * 0.5, 72);

  const features: GeoJSON.Feature[] = [
    {
      type: "Feature",
      properties: { kind: "outer_fill", clamped, radiusKm: r },
      geometry: { type: "Polygon", coordinates: [outerRing] },
    },
    {
      type: "Feature",
      properties: { kind: "outer_ring", clamped, radiusKm: r },
      geometry: { type: "LineString", coordinates: outerRing },
    },
    {
      type: "Feature",
      properties: { kind: "outer_halo", clamped, radiusKm: r },
      geometry: { type: "LineString", coordinates: haloRing },
    },
    {
      type: "Feature",
      properties: { kind: "inner_ring", clamped, radiusKm: r },
      geometry: { type: "LineString", coordinates: innerRing },
    },
  ];

  // Cardinal N/E/S/W ticks & intercardinal minor ticks around perimeter
  for (let deg = 0; deg < 360; deg += 45) {
    const isCardinal = deg % 90 === 0;
    const innerFrac = isCardinal ? 0.9 : 0.955;
    const outerFrac = isCardinal ? 1.075 : 1.03;
    features.push({
      type: "Feature",
      properties: { kind: isCardinal ? "tick_major" : "tick_minor", clamped },
      geometry: {
        type: "LineString",
        coordinates: [
          destinationPoint(lng, lat, r * innerFrac, deg),
          destinationPoint(lng, lat, r * outerFrac, deg),
        ],
      },
    });
  }

  // Center reticle crosshair (+ scaled proportionally to sector radius)
  const crossArmKm = Math.max(0.03, Math.min(r * 0.14, 1.4));
  features.push(
    {
      type: "Feature",
      properties: { kind: "crosshair", clamped },
      geometry: {
        type: "LineString",
        coordinates: [
          destinationPoint(lng, lat, crossArmKm, 0),
          destinationPoint(lng, lat, crossArmKm, 180),
        ],
      },
    },
    {
      type: "Feature",
      properties: { kind: "crosshair", clamped },
      geometry: {
        type: "LineString",
        coordinates: [
          destinationPoint(lng, lat, crossArmKm, 90),
          destinationPoint(lng, lat, crossArmKm, 270),
        ],
      },
    }
  );

  // Live radial bearing ray & perimeter handle when dragging
  if (typeof options?.cursorBearingDeg === "number" && Number.isFinite(options.cursorBearingDeg)) {
    const edgePt = destinationPoint(lng, lat, r, options.cursorBearingDeg);
    features.push(
      {
        type: "Feature",
        properties: { kind: "bearing_ray", clamped },
        geometry: {
          type: "LineString",
          coordinates: [[lng, lat], edgePt],
        },
      },
      {
        type: "Feature",
        properties: { kind: "edge_handle", clamped },
        geometry: {
          type: "Point",
          coordinates: edgePt,
        },
      }
    );
  }

  // Center target lock dot
  features.push({
    type: "Feature",
    properties: { kind: "center_dot", clamped },
    geometry: {
      type: "Point",
      coordinates: [lng, lat],
    },
  });

  // North-rim tactical range badge
  const labelText = clamped
    ? `AOI · MAX ${TACTICAL_CIRCLE_MAX_KM.toFixed(1)} KM`
    : `AOI · R ${formatTacticalRadius(r).toUpperCase()}`;
  features.push({
    type: "Feature",
    properties: { kind: "range_label", clamped, label: labelText },
    geometry: {
      type: "Point",
      coordinates: destinationPoint(lng, lat, r * 1.11, 0),
    },
  });

  return { type: "FeatureCollection", features };
}

export function buildCircleAreaObject(lat: number, lng: number, radiusKm: number): PredefinedSearchArea {
  const clampedKm = Math.max(TACTICAL_CIRCLE_MIN_KM, Math.min(TACTICAL_CIRCLE_MAX_KM, radiusKm));
  const ring = buildCcwRing(lng, lat, clampedKm, 72);
  let minLng = Infinity;
  let maxLng = -Infinity;
  let minLat = Infinity;
  let maxLat = -Infinity;
  for (const [pLng, pLat] of ring) {
    if (pLng < minLng) minLng = pLng;
    if (pLng > maxLng) maxLng = pLng;
    if (pLat < minLat) minLat = pLat;
    if (pLat > maxLat) maxLat = pLat;
  }
  const radStr = formatTacticalRadius(clampedKm);
  return {
    id: `circle_${lat.toFixed(4)}_${lng.toFixed(4)}_${Math.round(clampedKm * 1000)}`,
    label: `Tactical Sector · ${radStr} (${formatCoordPair(lat, lng)})`,
    short_name: `AOI · ${radStr}`,
    area_type: "circle",
    lat,
    lng,
    radius_m: Math.round(clampedKm * 1000),
    bbox: [minLng, minLat, maxLng, maxLat],
    geojson: {
      type: "Polygon",
      coordinates: [ring],
    },
    source: "tactical_circle_draw",
  };
}

export function pointInGeoJsonGeometry(
  lng: number,
  lat: number,
  geometry: GeoJSON.Polygon | GeoJSON.MultiPolygon | null | undefined
): boolean {
  if (!geometry) return false;

  const pointInRing = (x: number, y: number, ring: GeoJSON.Position[]): boolean => {
    let inside = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const xi = ring[i][0];
      const yi = ring[i][1];
      const xj = ring[j][0];
      const yj = ring[j][1];
      const intersects = yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi || 1e-12) + xi;
      if (intersects) inside = !inside;
    }
    return inside;
  };

  if (geometry.type === "Polygon") {
    const rings = geometry.coordinates;
    if (!rings.length || !pointInRing(lng, lat, rings[0])) return false;
    for (let h = 1; h < rings.length; h++) {
      if (pointInRing(lng, lat, rings[h])) return false;
    }
    return true;
  }

  if (geometry.type === "MultiPolygon") {
    for (const poly of geometry.coordinates) {
      if (!poly.length || !pointInRing(lng, lat, poly[0])) continue;
      let inHole = false;
      for (let h = 1; h < poly.length; h++) {
        if (pointInRing(lng, lat, poly[h])) {
          inHole = true;
          break;
        }
      }
      if (!inHole) return true;
    }
  }
  return false;
}

export function buildAreaFeatureCollection(
  geometry: GeoJSON.Polygon | GeoJSON.MultiPolygon | null | undefined,
  props: Record<string, unknown> = {}
): GeoJSON.FeatureCollection {
  if (!geometry) return { type: "FeatureCollection", features: [] };
  return {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        properties: props,
        geometry,
      },
    ],
  };
}

function buildOverlayLayers(labelFont?: string[]): LayerSpecification[] {
  const layers: LayerSpecification[] = [
    {
      id: "graticule-lines",
      type: "line",
      source: "graticule",
      paint: {
        "line-color": "#a1a1aa",
        "line-width": 0.4,
        "line-opacity": 0,
      },
    },
    {
      id: "intersection-parent-outline",
      type: "line",
      source: "intersection-venn",
      filter: ["==", ["get", "kind"], "parent_boundary"],
      paint: {
        "line-color": "#71717a",
        "line-width": 1.0,
        "line-dasharray": [3, 4],
        "line-opacity": 0.36,
      },
    },
    {
      id: "intersection-element-fill",
      type: "fill",
      source: "intersection-venn",
      filter: ["==", ["get", "kind"], "element_zone"],
      paint: {
        "fill-color": "#ffffff",
        "fill-opacity": 0.022,
      },
    },
    {
      id: "intersection-partial-fill",
      type: "fill",
      source: "intersection-venn",
      filter: ["==", ["get", "kind"], "partial_overlap"],
      paint: {
        "fill-color": "#10b981",
        "fill-opacity": 0.065,
      },
    },
    {
      id: "intersection-partial-outline",
      type: "line",
      source: "intersection-venn",
      filter: ["==", ["get", "kind"], "partial_overlap"],
      paint: {
        "line-color": "#34d399",
        "line-width": 0.75,
        "line-opacity": 0.22,
      },
    },
    {
      id: "intersection-core-fill",
      type: "fill",
      source: "intersection-venn",
      filter: ["==", ["get", "kind"], "core_intersection"],
      paint: {
        "fill-color": "#16a34a",
        "fill-opacity": 0.27,
      },
    },
    {
      id: "intersection-element-outline",
      type: "line",
      source: "intersection-venn",
      filter: ["==", ["get", "kind"], "element_zone"],
      paint: {
        "line-color": "#e4e4e7",
        "line-width": 1.15,
        "line-dasharray": [1.2, 2.5],
        "line-opacity": 0.56,
      },
    },
    {
      id: "intersection-core-outline",
      type: "line",
      source: "intersection-venn",
      filter: ["==", ["get", "kind"], "core_intersection"],
      paint: {
        "line-color": "#22c55e",
        "line-width": 1.6,
        "line-opacity": 0.88,
      },
    },
    {
      id: "intersection-element-dot",
      type: "circle",
      source: "intersection-venn",
      filter: ["==", ["get", "kind"], "element_label"],
      paint: {
        "circle-radius": 2.6,
        "circle-color": "#f4f4f5",
        "circle-stroke-color": "#090909",
        "circle-stroke-width": 1.0,
        "circle-opacity": 0.92,
      },
    },
  ];

  if (labelFont && labelFont.length > 0) {
    layers.push({
      id: "intersection-element-label",
      type: "symbol",
      source: "intersection-venn",
      filter: ["==", ["get", "kind"], "element_label"],
      layout: {
        "text-field": ["coalesce", ["get", "short_label"], ["get", "label"]],
        "text-font": labelFont,
        "text-size": 10,
        "text-letter-spacing": 0.16,
        "text-transform": "uppercase",
        "text-variable-anchor": ["left", "right", "top", "bottom"],
        "text-radial-offset": 0.85,
        "text-allow-overlap": false,
        "text-padding": 4,
      },
      paint: {
        "text-color": "#d4d4d8",
        "text-halo-color": "#090909",
        "text-halo-width": 1.35,
        "text-opacity": 0.9,
      },
    });
  }

  layers.push(
    {
      id: "predefined-hover-fill",
      type: "fill",
      source: "predefined-area-hover",
      paint: {
        "fill-color": "#38bdf8",
        "fill-opacity": 0.16,
      },
    },
    {
      id: "predefined-hover-glow",
      type: "line",
      source: "predefined-area-hover",
      paint: {
        "line-color": "#38bdf8",
        "line-width": 6.5,
        "line-blur": 5,
        "line-opacity": 0.36,
      },
    },
    {
      id: "predefined-hover-outline",
      type: "line",
      source: "predefined-area-hover",
      paint: {
        "line-color": "#7dd3fc",
        "line-width": 2.0,
        "line-opacity": 0.94,
      },
    },
    {
      id: "predefined-selected-fill",
      type: "fill",
      source: "predefined-area-selected",
      paint: {
        "fill-color": "#10b981",
        "fill-opacity": 0.14,
      },
    },
    {
      id: "predefined-selected-glow",
      type: "line",
      source: "predefined-area-selected",
      paint: {
        "line-color": "#34d399",
        "line-width": 7.0,
        "line-blur": 6,
        "line-opacity": 0.34,
      },
    },
    {
      id: "predefined-selected-outline",
      type: "line",
      source: "predefined-area-selected",
      paint: {
        "line-color": "#6ee7b7",
        "line-width": 2.4,
        "line-opacity": 0.96,
      },
    },
    {
      id: "search-zone-active-fill",
      type: "fill",
      source: "search-zone-active",
      filter: ["==", ["geometry-type"], "Polygon"],
      paint: {
        "fill-color": "#e4e4e7",
        "fill-opacity": 0.055,
      },
    },
    {
      id: "search-zone-active-outline",
      type: "line",
      source: "search-zone-active",
      filter: ["==", ["geometry-type"], "LineString"],
      paint: {
        "line-color": "#e4e4e7",
        "line-width": 1.6,
        "line-dasharray": [3, 2],
        "line-opacity": 0.78,
      },
    },
    // --- Military Tactical Circle AOI (<= 25 km, GeoSpy-inspired radar sector) ---
    {
      id: "tactical-circle-fill",
      type: "fill",
      source: "tactical-circle-aoi",
      filter: ["==", ["get", "kind"], "outer_fill"],
      paint: {
        "fill-color": ["case", ["==", ["get", "clamped"], 1], "#f59e0b", "#10b981"],
        "fill-opacity": 0.13,
      },
    },
    {
      id: "tactical-circle-glow",
      type: "line",
      source: "tactical-circle-aoi",
      filter: ["==", ["get", "kind"], "outer_ring"],
      paint: {
        "line-color": ["case", ["==", ["get", "clamped"], 1], "#f59e0b", "#10b981"],
        "line-width": 9.0,
        "line-blur": 7,
        "line-opacity": 0.34,
      },
    },
    {
      id: "tactical-circle-halo",
      type: "line",
      source: "tactical-circle-aoi",
      filter: ["==", ["get", "kind"], "outer_halo"],
      paint: {
        "line-color": ["case", ["==", ["get", "clamped"], 1], "#fcd34d", "#6ee7b7"],
        "line-width": 1.0,
        "line-dasharray": [4, 3],
        "line-opacity": 0.5,
      },
    },
    {
      id: "tactical-circle-inner-ring",
      type: "line",
      source: "tactical-circle-aoi",
      filter: ["==", ["get", "kind"], "inner_ring"],
      paint: {
        "line-color": ["case", ["==", ["get", "clamped"], 1], "#fbbf24", "#34d399"],
        "line-width": 0.9,
        "line-dasharray": [2, 3],
        "line-opacity": 0.48,
      },
    },
    {
      id: "tactical-circle-ticks",
      type: "line",
      source: "tactical-circle-aoi",
      filter: ["in", ["get", "kind"], ["literal", ["tick_major", "tick_minor", "crosshair"]]],
      paint: {
        "line-color": ["case", ["==", ["get", "clamped"], 1], "#fde68a", "#a7f3d0"],
        "line-width": ["case", ["==", ["get", "kind"], "tick_major"], 1.8, 1.1],
        "line-opacity": 0.82,
      },
    },
    {
      id: "tactical-circle-bearing-ray",
      type: "line",
      source: "tactical-circle-aoi",
      filter: ["==", ["get", "kind"], "bearing_ray"],
      paint: {
        "line-color": ["case", ["==", ["get", "clamped"], 1], "#fbbf24", "#6ee7b7"],
        "line-width": 1.4,
        "line-dasharray": [3, 2],
        "line-opacity": 0.9,
      },
    },
    {
      id: "tactical-circle-outline",
      type: "line",
      source: "tactical-circle-aoi",
      filter: ["==", ["get", "kind"], "outer_ring"],
      paint: {
        "line-color": ["case", ["==", ["get", "clamped"], 1], "#fbbf24", "#34d399"],
        "line-width": 2.2,
        "line-opacity": 0.96,
      },
    },
    {
      id: "tactical-circle-center-dot",
      type: "circle",
      source: "tactical-circle-aoi",
      filter: ["==", ["get", "kind"], "center_dot"],
      paint: {
        "circle-radius": 4.2,
        "circle-color": ["case", ["==", ["get", "clamped"], 1], "#fbbf24", "#34d399"],
        "circle-stroke-color": "#09090b",
        "circle-stroke-width": 1.8,
        "circle-opacity": 0.98,
      },
    },
    {
      id: "tactical-circle-edge-handle",
      type: "circle",
      source: "tactical-circle-aoi",
      filter: ["==", ["get", "kind"], "edge_handle"],
      paint: {
        "circle-radius": 4.8,
        "circle-color": "#09090b",
        "circle-stroke-color": ["case", ["==", ["get", "clamped"], 1], "#fbbf24", "#6ee7b7"],
        "circle-stroke-width": 2.0,
        "circle-opacity": 0.98,
      },
    }
  );

  if (labelFont && labelFont.length > 0) {
    layers.push({
      id: "tactical-circle-range-label",
      type: "symbol",
      source: "tactical-circle-aoi",
      filter: ["==", ["get", "kind"], "range_label"],
      layout: {
        "text-field": ["get", "label"],
        "text-font": labelFont,
        "text-size": 10.5,
        "text-letter-spacing": 0.18,
        "text-transform": "uppercase",
        "text-allow-overlap": true,
      },
      paint: {
        "text-color": ["case", ["==", ["get", "clamped"], 1], "#fcd34d", "#a7f3d0"],
        "text-halo-color": "#09090b",
        "text-halo-width": 1.6,
        "text-opacity": 0.96,
      },
    });
  }

  // --- GPU WebGL Terrain-Locked Markers (ZERO DOM drift/glitch on 3D mountains!) ---
  layers.push(
    {
      id: "explore-pin-badge",
      type: "symbol",
      source: "explore-pin-marker",
      layout: {
        "icon-image": "raven-explore-pin",
        "icon-allow-overlap": true,
        "icon-ignore-placement": true,
        "icon-pitch-alignment": "viewport",
        "icon-rotation-alignment": "viewport",
        ...(labelFont && labelFont.length > 0
          ? {
              "text-field": ["get", "label"],
              "text-font": labelFont,
              "text-size": 10.5,
              "text-anchor": "top",
              "text-offset": [0, 1.55],
              "text-allow-overlap": true,
              "text-ignore-placement": true,
            }
          : {}),
      },
      paint: {
        "text-color": "#f4f4f6",
        "text-halo-color": "#09090b",
        "text-halo-width": 1.8,
      },
    },
    {
      id: "candidate-markers-badge",
      type: "symbol",
      source: "candidate-markers",
      layout: {
        "icon-image": ["get", "icon"],
        "icon-size": 0.95,
        "icon-allow-overlap": true,
        "icon-ignore-placement": true,
        "icon-pitch-alignment": "viewport",
        "icon-rotation-alignment": "viewport",
        "symbol-sort-key": ["coalesce", ["get", "sortKey"], 0],
      },
      paint: {
        "icon-opacity": ["coalesce", ["get", "opacity"], 1],
      },
    },
    {
      id: "final-lock-badge",
      type: "symbol",
      source: "final-lock-marker",
      layout: {
        "icon-image": "raven-target-lock",
        "icon-allow-overlap": true,
        "icon-ignore-placement": true,
        "icon-pitch-alignment": "viewport",
        "icon-rotation-alignment": "viewport",
        ...(labelFont && labelFont.length > 0
          ? {
              "text-field": ["get", "label"],
              "text-font": labelFont,
              "text-size": 10.5,
              "text-letter-spacing": 0.08,
              "text-anchor": "top",
              "text-offset": [0, 2.3],
              "text-allow-overlap": true,
              "text-ignore-placement": true,
            }
          : {}),
      },
      paint: {
        "text-color": "#ecfdf5",
        "text-halo-color": "#09090b",
        "text-halo-width": 2.0,
      },
    }
  );

  return layers;
}

function buildMacroLabelLayers(regularFont: string[], italicFont: string[]): LayerSpecification[] {
  return [
    {
      id: "raven-continent-labels",
      type: "symbol",
      source: "raven-macro-labels",
      filter: ["==", ["get", "kind"], "continent"],
      minzoom: 0.7,
      maxzoom: 4.4,
      layout: {
        "text-field": ["get", "label"],
        "text-font": regularFont,
        "text-size": ["interpolate", ["linear"], ["zoom"], 1, 10.5, 3.5, 13],
        "text-letter-spacing": 0.16,
        "text-transform": "uppercase",
        "text-allow-overlap": false,
      },
      paint: {
        "text-color": "#737373",
        "text-halo-color": "#181818",
        "text-halo-width": 1.2,
        "text-opacity": ["interpolate", ["linear"], ["zoom"], 0.8, 0.85, 3.8, 0.65, 4.4, 0],
      },
    },
    {
      id: "raven-ocean-labels",
      type: "symbol",
      source: "raven-macro-labels",
      filter: ["==", ["get", "kind"], "ocean"],
      minzoom: 0.7,
      maxzoom: 4.6,
      layout: {
        "text-field": ["get", "label"],
        "text-font": italicFont,
        "text-size": ["interpolate", ["linear"], ["zoom"], 1, 10.5, 3.5, 12.5],
        "text-letter-spacing": 0.12,
        "text-line-height": 1.28,
        "text-justify": "center",
        "text-allow-overlap": false,
      },
      paint: {
        "text-color": "#8c8c8c",
        "text-halo-color": "#090909",
        "text-halo-width": 1.25,
        "text-opacity": ["interpolate", ["linear"], ["zoom"], 0.8, 0.9, 3.9, 0.7, 4.6, 0],
      },
    },
  ];
}

/**
 * Open-Raven deep obsidian tactical palette:
 * - Deep obsidian continents #101012, pitch-black water #060608, crisp borders #82828e,
 * - High-contrast road arteries visible from high altitude, bright silver city/country labels,
 * - Replaced default POIs & road names with custom monochrome circular pastilles and uppercase street labels.
 */
function restyleLayerToRavenSilver(layer: LayerSpecification): LayerSpecification | null {
  const id = layer.id;
  if (
    HIDDEN_CLUTTER_LAYERS.has(id) ||
    id.startsWith("place_continent") ||
    id.includes("maritime") ||
    id.startsWith("poi") ||
    id.startsWith("highway_name") ||
    id.startsWith("road_label") ||
    id.startsWith("road_name")
  ) {
    return null;
  }

  // Strip any native semi-transparent 3D extrusion layer from the base style:
  // our high-contrast opaque `build3DBuildingsLayer()` replaces it cleanly.
  if (layer.type === "fill-extrusion") {
    return null;
  }

  if (layer.type === "background") {
    return { ...layer, paint: { ...layer.paint, "background-color": "#101012" } };
  }

  if (layer.type === "fill") {
    if (id === "water") {
      return { ...layer, paint: { ...layer.paint, "fill-color": "#060608" } };
    }
    if (id.startsWith("landcover_") || id.startsWith("landuse_") || id.startsWith("park")) {
      return { ...layer, paint: { ...layer.paint, "fill-color": "#151816", "fill-opacity": 0.48 } };
    }
    if (id === "building" || id.startsWith("building")) {
      return {
        ...layer,
        minzoom: Math.min(layer.minzoom ?? 12.2, 12.2),
        paint: {
          ...layer.paint,
          "fill-color": "#1c1c21",
          "fill-outline-color": "#2a2a32",
          "fill-opacity": 0.96,
        },
      };
    }
    if (id.startsWith("aeroway") || id.startsWith("road_area")) {
      return { ...layer, paint: { ...layer.paint, "fill-color": "#1a1a1f" } };
    }
  }

  if (layer.type === "line") {
    if (id === "waterway") {
      return { ...layer, paint: { ...layer.paint, "line-color": "#09090c" } };
    }
    if (id.startsWith("boundary_country")) {
      const restPaint = { ...(layer.paint ?? {}) };
      delete (restPaint as Record<string, unknown>)["line-dasharray"];
      return {
        ...layer,
        minzoom: Math.min(layer.minzoom ?? 0.5, 0.5),
        paint: {
          ...restPaint,
          "line-color": "#82828e",
          "line-width": ["interpolate", ["linear"], ["zoom"], 1, 0.8, 4, 1.15, 8, 1.55],
          "line-opacity": ["interpolate", ["linear"], ["zoom"], 0.8, 0.82, 2, 0.92, 8, 0.95],
        },
      };
    }
    if (id.startsWith("boundary_state")) {
      return {
        ...layer,
        minzoom: Math.max(layer.minzoom ?? 4.2, 4.2),
        paint: { ...layer.paint, "line-color": "#34343c", "line-opacity": 0.55 },
      };
    }
    // Motorways & trunk highways: clearly visible from high altitude (Z 4+) against dark obsidian earth
    if (id.includes("motorway") || id.includes("trunk")) {
      const isCasing = id.includes("casing");
      return {
        ...layer,
        minzoom: Math.min(layer.minzoom ?? 4.0, 4.0),
        paint: {
          ...layer.paint,
          "line-color": isCasing ? "#08080a" : "#5e5e6a",
          "line-opacity": isCasing ? 0.92 : 0.96,
          ...(isCasing
            ? {}
            : {
                "line-width": [
                  "interpolate",
                  ["exponential", 1.4],
                  ["zoom"],
                  4,
                  0.85,
                  7,
                  1.45,
                  10,
                  2.2,
                  13,
                  3.8,
                  16,
                  7.5,
                ],
              }),
        },
      };
    }
    if (id.includes("highway_major") || id.includes("primary") || id.includes("secondary")) {
      const isCasing = id.includes("casing");
      return {
        ...layer,
        minzoom: Math.min(layer.minzoom ?? 5.8, 5.8),
        paint: {
          ...layer.paint,
          "line-color": isCasing ? "#09090c" : "#4a4a55",
          "line-opacity": isCasing ? 0.88 : 0.94,
          ...(isCasing
            ? {}
            : {
                "line-width": [
                  "interpolate",
                  ["exponential", 1.4],
                  ["zoom"],
                  6,
                  0.65,
                  9,
                  1.25,
                  12,
                  2.1,
                  15,
                  4.8,
                ],
              }),
        },
      };
    }
    if (id.includes("highway_minor") || id.includes("tertiary") || id.includes("minor") || id.includes("residential")) {
      const isCasing = id.includes("casing");
      return {
        ...layer,
        paint: {
          ...layer.paint,
          "line-color": isCasing ? "#0a0a0d" : "#2f2f37",
          "line-opacity": 0.9,
        },
      };
    }
    if (id.includes("highway_path") || id.includes("service") || id.includes("aeroway")) {
      return {
        ...layer,
        paint: { ...layer.paint, "line-color": "#25252c", "line-opacity": 0.82 },
      };
    }
    if (id.startsWith("railway")) {
      return {
        ...layer,
        paint: { ...layer.paint, "line-color": "#383842", "line-opacity": 0.85 },
      };
    }
  }

  if (layer.type === "symbol") {
    if (id.startsWith("water_name")) {
      return {
        ...layer,
        minzoom: Math.max(layer.minzoom ?? 5, 5),
        paint: {
          ...layer.paint,
          "text-color": "#8a8a96",
          "text-halo-color": "#060608",
          "text-halo-width": 1.4,
        },
      };
    }

    let minzoom = layer.minzoom;
    if (id === "place_country_major" || id === "place_country_1" || id === "place_country") minzoom = 1.1;
    else if (id === "place_country_minor" || id === "place_country_other" || id === "place_country_2") minzoom = 2.1;
    else if (id === "place_city_large" || id === "place_capital") minzoom = 2.4;
    else if (id === "place_city") minzoom = 4.0;
    else if (id === "place_town") minzoom = 6.5;
    else if (id === "place_village") minzoom = 9.8;
    else if (id === "place_suburb") minzoom = 11.2;

    const isCapitalOrLarge = id === "place_capital" || id === "place_city_large";
    const isCity = id === "place_city";
    const isTown = id === "place_town";
    const isCountry = id.startsWith("place_country");

    const textColor = isCapitalOrLarge
      ? "#f4f4f6"
      : isCity
        ? "#e8e8f0"
        : isCountry
          ? "#d8d8e2"
          : isTown
            ? "#cacad4"
            : id.startsWith("place_")
              ? "#a8a8b4"
              : "#9a9aa6";

    const layoutPatch: Record<string, unknown> = { ...(layer.layout ?? {}) };
    if (isCapitalOrLarge) {
      layoutPatch["text-size"] = ["interpolate", ["linear"], ["zoom"], 2.4, 10.5, 6, 13.5, 11, 16.5];
    } else if (isCity) {
      layoutPatch["text-size"] = ["interpolate", ["linear"], ["zoom"], 4.0, 10.0, 8, 12.5, 12, 15.0];
    } else if (isTown) {
      layoutPatch["text-size"] = ["interpolate", ["linear"], ["zoom"], 6.5, 9.5, 11, 12.0];
    }

    return {
      ...layer,
      minzoom,
      layout: layoutPatch as typeof layer.layout,
      paint: {
        ...layer.paint,
        "text-color": textColor,
        "text-halo-color": "#08080a",
        "text-halo-width": isCapitalOrLarge || isCity || isCountry ? 1.85 : 1.55,
        "text-opacity": 0.96,
      },
    };
  }

  return layer;
}

function build3DBuildingsLayer(): LayerSpecification {
  return {
    id: "3d-buildings",
    source: "openmaptiles",
    "source-layer": "building",
    type: "fill-extrusion",
    minzoom: 12.6,
    filter: ["!=", ["get", "hide_3d"], true],
    paint: {
      "fill-extrusion-color": [
        "interpolate",
        ["linear"],
        ["coalesce", ["get", "render_height"], ["get", "height"], 12],
        0,
        "#25252b",
        18,
        "#32323a",
        45,
        "#40404a",
        95,
        "#545460",
      ],
      "fill-extrusion-height": [
        "interpolate",
        ["linear"],
        ["zoom"],
        12.6,
        0,
        13.5,
        ["coalesce", ["get", "render_height"], ["get", "height"], 12],
      ],
      "fill-extrusion-base": ["coalesce", ["get", "render_min_height"], ["get", "min_height"], 0],
      "fill-extrusion-vertical-gradient": true,
      "fill-extrusion-opacity": 0.98,
    },
  };
}

function buildPoiAndRoadLabelLayers(regularFont: string[]): LayerSpecification[] {
  const poiIconExpr = buildPoiIconMatchExpression();

  return [
    // Major highway & arterial street names (uppercase crisp silver, readable from Z 12+)
    {
      id: "raven-road-names-major",
      type: "symbol",
      source: "openmaptiles",
      "source-layer": "transportation_name",
      minzoom: 11.8,
      filter: ["in", ["get", "class"], ["literal", ["motorway", "trunk", "primary", "secondary", "tertiary"]]],
      layout: {
        "symbol-placement": "line",
        "symbol-spacing": 280,
        "text-field": ["coalesce", ["get", "name:latin"], ["get", "name:en"], ["get", "name"]],
        "text-font": regularFont,
        "text-size": ["interpolate", ["linear"], ["zoom"], 12, 9.5, 15, 11, 17, 12.5],
        "text-transform": "uppercase",
        "text-letter-spacing": 0.08,
        "text-max-angle": 35,
      },
      paint: {
        "text-color": "#b8b8c4",
        "text-halo-color": "#09090b",
        "text-halo-width": 1.65,
        "text-opacity": 0.95,
      },
    },
    // Local & residential street names (crisp uppercase silver along road ribbons)
    {
      id: "raven-road-names-minor",
      type: "symbol",
      source: "openmaptiles",
      "source-layer": "transportation_name",
      minzoom: 13.6,
      filter: ["in", ["get", "class"], ["literal", ["minor", "service", "street", "track", "path"]]],
      layout: {
        "symbol-placement": "line",
        "symbol-spacing": 240,
        "text-field": ["coalesce", ["get", "name:latin"], ["get", "name:en"], ["get", "name"]],
        "text-font": regularFont,
        "text-size": ["interpolate", ["linear"], ["zoom"], 13.6, 8.8, 16, 10.5],
        "text-transform": "uppercase",
        "text-letter-spacing": 0.07,
        "text-max-angle": 35,
      },
      paint: {
        "text-color": "#9c9ca8",
        "text-halo-color": "#09090b",
        "text-halo-width": 1.5,
        "text-opacity": 0.9,
      },
    },
    // Highway route numbers (e.g., P39, E50, A7) visible from regional altitude (Z 8.5+)
    {
      id: "raven-road-shields",
      type: "symbol",
      source: "openmaptiles",
      "source-layer": "transportation_name",
      minzoom: 8.2,
      filter: [
        "all",
        ["has", "ref"],
        ["in", ["get", "class"], ["literal", ["motorway", "trunk", "primary", "secondary"]]],
      ],
      layout: {
        "symbol-placement": "line",
        "symbol-spacing": 380,
        "text-field": ["get", "ref"],
        "text-font": regularFont,
        "text-size": 9.5,
        "text-rotation-alignment": "viewport",
        "text-padding": 6,
      },
      paint: {
        "text-color": "#d4d4dc",
        "text-halo-color": "#18181c",
        "text-halo-width": 2.4,
        "text-opacity": 0.92,
      },
    },
    // Local building & neighborhood POI pastilles (placed below major POIs so major landmarks win collisions)
    {
      id: "raven-poi-local",
      type: "symbol",
      source: "openmaptiles",
      "source-layer": "poi",
      minzoom: 13.8,
      filter: [
        "all",
        ["has", "name"],
        [
          "!",
          [
            "any",
            ["<=", ["coalesce", ["get", "rank"], 999], 12],
            [
              "in",
              ["get", "class"],
              ["literal", ["hospital", "railway", "museum", "college", "stadium", "town_hall", "park", "theatre", "castle"]],
            ],
          ],
        ],
      ],
      layout: {
        "icon-image": poiIconExpr,
        "icon-size": ["interpolate", ["linear"], ["zoom"], 13.8, 0.74, 15.5, 0.88, 17, 0.96],
        "icon-anchor": "center",
        "icon-padding": 3,
        "text-field": ["coalesce", ["get", "name"], ["get", "name:latin"], ["get", "name:en"]],
        "text-font": regularFont,
        "text-size": ["interpolate", ["linear"], ["zoom"], 13.8, 9.2, 16, 10.4],
        "text-anchor": "top",
        "text-offset": [0, 0.92],
        "text-max-width": 10,
        "text-padding": 3,
      },
      paint: {
        "text-color": "#b8b8c4",
        "text-halo-color": "#09090b",
        "text-halo-width": 1.5,
        "text-opacity": 0.94,
      },
    },
    // Major building & place circular pastilles (higher priority in MapLibre collision order)
    {
      id: "raven-poi-major",
      type: "symbol",
      source: "openmaptiles",
      "source-layer": "poi",
      minzoom: 12.6,
      filter: [
        "all",
        ["has", "name"],
        [
          "any",
          ["<=", ["coalesce", ["get", "rank"], 999], 12],
          [
            "in",
            ["get", "class"],
            ["literal", ["hospital", "railway", "museum", "college", "stadium", "town_hall", "park", "theatre", "castle"]],
          ],
        ],
      ],
      layout: {
        "icon-image": poiIconExpr,
        "icon-size": ["interpolate", ["linear"], ["zoom"], 12.6, 0.72, 15, 0.92, 17, 1.02],
        "icon-anchor": "center",
        "icon-padding": 3,
        "text-field": ["coalesce", ["get", "name"], ["get", "name:latin"], ["get", "name:en"]],
        "text-font": regularFont,
        "text-size": ["interpolate", ["linear"], ["zoom"], 12.6, 9.5, 15, 10.8],
        "text-anchor": "top",
        "text-offset": [0, 0.95],
        "text-max-width": 10,
        "text-padding": 3,
      },
      paint: {
        "text-color": "#d8d8e0",
        "text-halo-color": "#09090b",
        "text-halo-width": 1.6,
        "text-opacity": 0.96,
      },
    },
  ];
}

function buildDarkMountainHillshadeLayer(): LayerSpecification {
  return {
    id: "raven-mountain-hillshade",
    type: "hillshade",
    source: "raven-hillshade-dem",
    layout: { visibility: "visible" },
    paint: {
      "hillshade-shadow-color": "#000000",
      "hillshade-highlight-color": "#383e48",
      "hillshade-accent-color": "#0b0c0f",
      "hillshade-exaggeration": [
        "interpolate",
        ["linear"],
        ["zoom"],
        2.5,
        0.86,
        9.5,
        0.72,
        13.0,
        0.30,
        14.8,
        0.08,
      ],
      "hillshade-illumination-direction": 315,
      "hillshade-illumination-anchor": "viewport",
    },
  };
}

export function buildFallbackDarkMapStyle(): StyleSpecification {
  return {
    version: 8,
    projection: { type: "globe" },
    sky: RAVEN_TRANSPARENT_SKY,
    light: RAVEN_DIRECTIONAL_LIGHT,
    sources: {
      "raven-hillshade-dem": {
        type: "raster-dem",
        tiles: [...MAP_TILE_SOURCES.terrariumDem],
        encoding: "terrarium",
        tileSize: 256,
        maxzoom: 14,
        attribution: "© Mapzen / AWS Terrarium",
      },
      "raven-terrain-dem": {
        type: "raster-dem",
        tiles: [...MAP_TILE_SOURCES.terrariumDem],
        encoding: "terrarium",
        tileSize: 256,
        maxzoom: 14,
      },
      "esri-dark-base": {
        type: "raster",
        tiles: [...MAP_TILE_SOURCES.esriDarkGrayBase],
        tileSize: 256,
        attribution: "© Esri Dark Gray Canvas",
        maxzoom: 16,
      },
      "esri-satellite": {
        type: "raster",
        tiles: [...MAP_TILE_SOURCES.esriWorldImagery],
        tileSize: 256,
        attribution: "© Esri World Imagery",
        maxzoom: 19,
      },
      graticule: {
        type: "geojson",
        data: buildGraticuleGeoJson(),
      },
      "search-zone-active": {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      },
      "intersection-venn": {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      },
      "predefined-area-hover": {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      },
      "predefined-area-selected": {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      },
      "tactical-circle-aoi": {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      },
      "candidate-markers": {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      },
      "final-lock-marker": {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      },
      "explore-pin-marker": {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      },
    },
    layers: [
      { id: "obsidian-bg", type: "background", paint: { "background-color": "#101012" } },
      {
        id: "esri-dark-base-layer",
        type: "raster",
        source: "esri-dark-base",
        layout: { visibility: "visible" },
        paint: {
          "raster-brightness-min": 0.0,
          "raster-brightness-max": 0.34,
          "raster-contrast": 0.36,
          "raster-saturation": -1.0,
        },
      },
      buildDarkMountainHillshadeLayer(),
      {
        id: "esri-satellite-layer",
        type: "raster",
        source: "esri-satellite",
        layout: { visibility: "none" },
        paint: { "raster-brightness-max": 0.9, "raster-contrast": 0.08 },
      },
      ...buildOverlayLayers(),
    ],
  };
}

function extractStyleFonts(layers: LayerSpecification[]): { regular: string[]; italic: string[] } {
  let regular: string[] | null = null;
  let italic: string[] | null = null;

  for (const layer of layers) {
    if (layer.type !== "symbol" || !layer.layout) continue;
    const raw = layer.layout["text-font"];
    if (!Array.isArray(raw) || raw.length === 0 || typeof raw[0] !== "string") continue;
    const fontArr = raw as string[];
    const joined = fontArr.join(" ").toLowerCase();
    if (!italic && joined.includes("italic")) {
      italic = fontArr;
    } else if (!regular) {
      regular = fontArr;
    }
  }

  const fallback = regular ?? italic ?? ["Noto Sans Regular"];
  return { regular: regular ?? fallback, italic: italic ?? fallback };
}

export async function loadRavenMapStyle(): Promise<StyleSpecification> {
  try {
    const resp = await fetch(MAP_TILE_SOURCES.openFreeMapDarkStyle);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const baseStyle = (await resp.json()) as StyleSpecification;

    const { regular, italic } = extractStyleFonts(baseStyle.layers || []);

    const tunedLayers: LayerSpecification[] = (baseStyle.layers || [])
      .map(restyleLayerToRavenSilver)
      .filter((l): l is LayerSpecification => l !== null);

    // Strictly separate ground geometry (background, land, mountain hillshade, water, roads, bridges, boundaries)
    // from labels (`symbol`): mountain hillshade is injected right BEFORE the first water layer so mountain
    // ranges sculpt crisply in obsidian/graphite relief while oceans & lakes stay pitch black #090909!
    const groundLayers: LayerSpecification[] = tunedLayers.filter((l) => l.type !== "symbol");
    const symbolLayers: LayerSpecification[] = tunedLayers.filter((l) => l.type === "symbol");
    const hillshadeLayer = buildDarkMountainHillshadeLayer();
    const firstWaterIdx = groundLayers.findIndex((l) => l.id === "water" || l.id.startsWith("water"));
    if (firstWaterIdx >= 0) {
      groundLayers.splice(firstWaterIdx, 0, hillshadeLayer);
    } else {
      groundLayers.splice(Math.min(1, groundLayers.length), 0, hillshadeLayer);
    }

    const buildings3D = build3DBuildingsLayer();
    const satelliteLayer: LayerSpecification = {
      id: "esri-satellite-layer",
      type: "raster",
      source: "esri-satellite",
      layout: { visibility: "none" },
      paint: { "raster-brightness-max": 0.9, "raster-contrast": 0.08, "raster-fade-duration": 250 },
    };

    const hasOpenMapTiles = Boolean(baseStyle.sources && "openmaptiles" in baseStyle.sources);
    const mergedLayers: LayerSpecification[] = [
      ...groundLayers,
      satelliteLayer,
      ...(hasOpenMapTiles ? [buildings3D] : []),
      ...(hasOpenMapTiles && baseStyle.glyphs ? buildPoiAndRoadLabelLayers(regular) : []),
      ...symbolLayers,
      ...(baseStyle.glyphs ? buildMacroLabelLayers(regular, italic) : []),
      ...buildOverlayLayers(baseStyle.glyphs ? regular : undefined),
    ];

    return {
      ...baseStyle,
      projection: { type: "globe" },
      sky: RAVEN_TRANSPARENT_SKY,
      light: RAVEN_DIRECTIONAL_LIGHT,
      sources: {
        ...baseStyle.sources,
        "raven-hillshade-dem": {
          type: "raster-dem",
          tiles: [...MAP_TILE_SOURCES.terrariumDem],
          encoding: "terrarium",
          tileSize: 256,
          maxzoom: 14,
          attribution: "© Mapzen / AWS Terrarium",
        },
        "raven-terrain-dem": {
          type: "raster-dem",
          tiles: [...MAP_TILE_SOURCES.terrariumDem],
          encoding: "terrarium",
          tileSize: 256,
          maxzoom: 14,
        },
        "esri-satellite": {
          type: "raster",
          tiles: [...MAP_TILE_SOURCES.esriWorldImagery],
          tileSize: 256,
          attribution: "© Esri World Imagery",
          maxzoom: 19,
        },
        "raven-macro-labels": {
          type: "geojson",
          data: buildRavenMacroLabelsGeoJson(),
        },
        graticule: {
          type: "geojson",
          data: buildGraticuleGeoJson(),
        },
        "search-zone-active": {
          type: "geojson",
          data: { type: "FeatureCollection", features: [] },
        },
        "intersection-venn": {
          type: "geojson",
          data: { type: "FeatureCollection", features: [] },
        },
        "predefined-area-hover": {
          type: "geojson",
          data: { type: "FeatureCollection", features: [] },
        },
        "predefined-area-selected": {
          type: "geojson",
          data: { type: "FeatureCollection", features: [] },
        },
        "tactical-circle-aoi": {
          type: "geojson",
          data: { type: "FeatureCollection", features: [] },
        },
        "candidate-markers": {
          type: "geojson",
          data: { type: "FeatureCollection", features: [] },
        },
        "final-lock-marker": {
          type: "geojson",
          data: { type: "FeatureCollection", features: [] },
        },
        "explore-pin-marker": {
          type: "geojson",
          data: { type: "FeatureCollection", features: [] },
        },
      },
      layers: mergedLayers,
    };
  } catch {
    return buildFallbackDarkMapStyle();
  }
}
