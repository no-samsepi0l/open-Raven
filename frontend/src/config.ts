/**
 * Centralized frontend configuration (ready for Tauri/Electron desktop packaging + Python sidecar).
 */

export const API_BASE_URL: string = (
  (import.meta.env.VITE_API_BASE_URL as string | undefined) || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

export function resolveApiUrl(path: string | null | undefined): string {
  if (!path) return "";
  if (path.startsWith("http://") || path.startsWith("https://") || path.startsWith("blob:")) {
    return path;
  }
  const normalized = path.startsWith("/") ? path : `/${path}`;
  return `${API_BASE_URL}${normalized}`;
}

export const MAP_TILE_SOURCES = {
  openFreeMapDarkStyle: "https://tiles.openfreemap.org/styles/dark",
  esriDarkGrayBase: [
    "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
  ],
  esriDarkGrayReference: [
    "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
  ],
  esriWorldImagery: [
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
  ],
  terrariumDem: [
    "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png",
  ],
} as const;

export const LOCAL_STORAGE_KEYS = {
  aiSettings: "open_raven_ai_settings_v1",
  panelLayout: "open_raven_panel_layout_v1",
} as const;
