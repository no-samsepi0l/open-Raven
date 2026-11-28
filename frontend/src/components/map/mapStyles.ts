import type { LayerSpecification, StyleSpecification } from "maplibre-gl";
import { MAP_TILE_SOURCES } from "../../config";

export type MapBaseMode = "dark" | "satellite";

const PURE_BLACK_SKY: StyleSpecification["sky"] = {
  "sky-color": "#000000",
  "horizon-color": "#000000",
  "fog-color": "#000000",
  "sky-horizon-blend": 0,
  "horizon-fog-blend": 0,
  "fog-ground-blend": 0,
  "atmosphere-blend": 0,
};

const HIDDEN_CLUTTER_LAYERS = new Set([
  "water_name",
  "place_other",
  "place_village",
  "place_suburb",
  "place_state",
  "road_oneway",
  "road_oneway_opposite",
  "highway_name_motorway",
]);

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
 * Génère un cercle géodésique stable sans bug d'antiméridien ni inversion d'hémisphère sur le Globe 3D.
 * Retourne à la fois un Polygon (remplissage subtil) et une LineString fermée (contour argenté net).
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
  // Plafonne le rayon visuel à 650 km pour éviter toute déformation polaire ou croisement d'antiméridien
  const clampedKm = Math.max(0.015, Math.min(650, radiusKm));
  const angDist = clampedKm / earthRadiusKm;
  const safeLat = Math.max(-78, Math.min(78, lat));
  const latRad = (safeLat * Math.PI) / 180;
  const lngRad = (lng * Math.PI) / 180;

  // Sens anti-horaire strict (bearing décroissant) requis par GeoJSON/MapLibre Globe pour éviter le remplissage inversé !
  const ring: [number, number][] = [];
  for (let i = 0; i <= steps; i++) {
    const bearing = -((i / steps) * 2 * Math.PI);
    const sinLat2 =
      Math.sin(latRad) * Math.cos(angDist) +
      Math.cos(latRad) * Math.sin(angDist) * Math.cos(bearing);
    const lat2 = Math.asin(Math.max(-1, Math.min(1, sinLat2)));
    const y = Math.sin(bearing) * Math.sin(angDist) * Math.cos(latRad);
    const x = Math.cos(angDist) - Math.sin(latRad) * Math.sin(lat2);
    // Garde une longitude continue autour de `lng` sans saut brutal ±180°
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

function buildOverlayLayers(): LayerSpecification[] {
  return [
    {
      id: "graticule-lines",
      type: "line",
      source: "graticule",
      paint: {
        "line-color": "#d4d4d8",
        "line-width": 0.4,
        "line-opacity": ["interpolate", ["linear"], ["zoom"], 0, 0.06, 4, 0.02, 6, 0],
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
  ];
}

/**
 * Style OceanIR Monochrome Argenté & Noir profond (ZÉRO trait orange sur les routes !).
 */
function restyleLayerToOceanIrSilver(layer: LayerSpecification): LayerSpecification | null {
  const id = layer.id;
  if (HIDDEN_CLUTTER_LAYERS.has(id)) {
    return null;
  }

  if (layer.type === "background") {
    return { ...layer, paint: { ...layer.paint, "background-color": "#0b0c0f" } };
  }

  if (layer.type === "fill") {
    if (id === "water") {
      return { ...layer, paint: { ...layer.paint, "fill-color": "#020203" } };
    }
    if (id.startsWith("landcover_") || id.startsWith("landuse_")) {
      return { ...layer, paint: { ...layer.paint, "fill-color": "#0e1014", "fill-opacity": 0.55 } };
    }
    if (id === "building") {
      return { ...layer, paint: { ...layer.paint, "fill-color": "#14161b", "fill-opacity": 0.85 } };
    }
    if (id.startsWith("aeroway") || id.startsWith("road_area")) {
      return { ...layer, paint: { ...layer.paint, "fill-color": "#121318" } };
    }
  }

  if (layer.type === "line") {
    if (id === "waterway") {
      return { ...layer, paint: { ...layer.paint, "line-color": "#050608" } };
    }
    if (id.startsWith("boundary_country")) {
      return {
        ...layer,
        paint: { ...layer.paint, "line-color": "#343844", "line-opacity": 0.85 },
      };
    }
    if (id.startsWith("boundary_state")) {
      return {
        ...layer,
        paint: { ...layer.paint, "line-color": "#191b22", "line-opacity": 0.5 },
      };
    }
    // Autoroutes & axes majeurs : gris acier / argenté discret (aucun orange !)
    if (id.includes("motorway")) {
      const isCasing = id.includes("casing");
      return {
        ...layer,
        paint: { ...layer.paint, "line-color": isCasing ? "#060709" : "#2f333e" },
      };
    }
    if (id.includes("highway_major")) {
      const isCasing = id.includes("casing");
      return {
        ...layer,
        paint: { ...layer.paint, "line-color": isCasing ? "#060709" : "#23262f" },
      };
    }
    if (id.includes("highway_minor") || id.includes("highway_path") || id.includes("aeroway")) {
      return {
        ...layer,
        paint: { ...layer.paint, "line-color": "#171920" },
      };
    }
    if (id.startsWith("railway")) {
      return {
        ...layer,
        paint: { ...layer.paint, "line-color": "#1c1f27" },
      };
    }
  }

  if (layer.type === "symbol") {
    let minzoom = layer.minzoom;
    if (id === "place_country_major") minzoom = 2.5;
    else if (id === "place_country_minor" || id === "place_country_other") minzoom = 5.5;
    else if (id === "place_city_large") minzoom = 4.8;
    else if (id === "place_city") minzoom = 7.5;
    else if (id === "place_town") minzoom = 11.5;
    else if (id === "highway_name_other") minzoom = 15.5;

    const textColor =
      id.startsWith("place_country") || id === "place_city_large"
        ? "#b4b8c2"
        : id.startsWith("place_")
          ? "#7c808b"
          : "#5b5f69";

    return {
      ...layer,
      minzoom,
      paint: {
        ...layer.paint,
        "text-color": textColor,
        "text-halo-color": "#000000",
        "text-halo-width": 1.4,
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
    minzoom: 13.5,
    filter: ["!=", ["get", "hide_3d"], true],
    paint: {
      "fill-extrusion-color": [
        "interpolate",
        ["linear"],
        ["coalesce", ["get", "render_height"], ["get", "height"], 12],
        0,
        "#121318",
        30,
        "#1b1d24",
        100,
        "#282b36",
      ],
      "fill-extrusion-height": [
        "interpolate",
        ["linear"],
        ["zoom"],
        13.5,
        0,
        14.2,
        ["coalesce", ["get", "render_height"], ["get", "height"], 12],
      ],
      "fill-extrusion-base": ["coalesce", ["get", "render_min_height"], ["get", "min_height"], 0],
      "fill-extrusion-opacity": 0.92,
    },
  };
}

export function buildFallbackDarkMapStyle(): StyleSpecification {
  return {
    version: 8,
    projection: { type: "globe" },
    sky: PURE_BLACK_SKY,
    sources: {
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
    },
    layers: [
      { id: "obsidian-bg", type: "background", paint: { "background-color": "#000000" } },
      {
        id: "esri-dark-base-layer",
        type: "raster",
        source: "esri-dark-base",
        layout: { visibility: "visible" },
        paint: {
          "raster-brightness-min": 0.0,
          "raster-brightness-max": 0.42,
          "raster-contrast": 0.32,
          "raster-saturation": -0.85,
        },
      },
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

export async function loadRavenMapStyle(): Promise<StyleSpecification> {
  try {
    const resp = await fetch(MAP_TILE_SOURCES.openFreeMapDarkStyle);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const baseStyle = (await resp.json()) as StyleSpecification;

    const tunedLayers: LayerSpecification[] = (baseStyle.layers || [])
      .map(restyleLayerToOceanIrSilver)
      .filter((l): l is LayerSpecification => l !== null);

    const firstPlaceLabelIdx = tunedLayers.findIndex(
      (l) => l.type === "symbol" && (l.id.startsWith("place") || l.id.startsWith("highway_name"))
    );

    const buildings3D = build3DBuildingsLayer();
    const satelliteLayer: LayerSpecification = {
      id: "esri-satellite-layer",
      type: "raster",
      source: "esri-satellite",
      layout: { visibility: "none" },
      paint: { "raster-brightness-max": 0.9, "raster-contrast": 0.08, "raster-fade-duration": 250 },
    };

    const mergedLayers = [...tunedLayers];
    const hasOpenMapTiles = Boolean(baseStyle.sources && "openmaptiles" in baseStyle.sources);
    const insertLayers = hasOpenMapTiles ? [buildings3D, satelliteLayer] : [satelliteLayer];

    if (firstPlaceLabelIdx >= 0) {
      mergedLayers.splice(firstPlaceLabelIdx, 0, ...insertLayers);
    } else {
      mergedLayers.push(...insertLayers);
    }
    mergedLayers.push(...buildOverlayLayers());

    return {
      ...baseStyle,
      projection: { type: "globe" },
      sky: PURE_BLACK_SKY,
      sources: {
        ...baseStyle.sources,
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
      },
      layers: mergedLayers,
    };
  } catch {
    return buildFallbackDarkMapStyle();
  }
}
