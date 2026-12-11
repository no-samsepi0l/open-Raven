import type maplibregl from "maplibre-gl";

export type RavenPoiBadgeId =
  | "raven-poi-hospital"
  | "raven-poi-food"
  | "raven-poi-shop"
  | "raven-poi-transit"
  | "raven-poi-parking"
  | "raven-poi-school"
  | "raven-poi-culture"
  | "raven-poi-worship"
  | "raven-poi-park"
  | "raven-poi-lodging"
  | "raven-poi-finance"
  | "raven-poi-place";

const BADGE_SIZE = 44; // Rendered at 2x HiDPI -> 22x22 logical px crisp monochrome circular pastille

function drawBadgeCanvas(id: RavenPoiBadgeId): ImageData | null {
  if (typeof document === "undefined") return null;
  const canvas = document.createElement("canvas");
  canvas.width = BADGE_SIZE;
  canvas.height = BADGE_SIZE;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;

  const cx = BADGE_SIZE / 2;
  const cy = BADGE_SIZE / 2;
  const r = 17.5;

  // Outer dark rim shadow for sharp separation over 3D buildings & roads
  ctx.beginPath();
  ctx.arc(cx, cy, r + 2.2, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(6, 6, 8, 0.85)";
  ctx.fill();

  // Matte obsidian-silver circular pastille body
  const grad = ctx.createLinearGradient(cx, cy - r, cx, cy + r);
  grad.addColorStop(0, "#52525b");
  grad.addColorStop(1, "#37373f");
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fillStyle = grad;
  ctx.fill();

  // Subtle metallic highlight border
  ctx.lineWidth = 1.6;
  ctx.strokeStyle = "rgba(212, 212, 220, 0.36)";
  ctx.stroke();

  // Crisp minimalist white/off-white glyph inside
  ctx.fillStyle = "#f4f4f6";
  ctx.strokeStyle = "#f4f4f6";
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  switch (id) {
    case "raven-poi-hospital": {
      // Bold medical cross '+'
      ctx.fillRect(cx - 2.6, cy - 7.8, 5.2, 15.6);
      ctx.fillRect(cx - 7.8, cy - 2.6, 15.6, 5.2);
      break;
    }
    case "raven-poi-food": {
      // Fork (left) & Knife (right)
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(cx - 4.8, cy - 7.5);
      ctx.lineTo(cx - 4.8, cy - 1.5);
      ctx.moveTo(cx - 7.2, cy - 7.5);
      ctx.lineTo(cx - 7.2, cy - 2.2);
      ctx.quadraticCurveTo(cx - 7.2, cy - 0.5, cx - 4.8, cy - 0.5);
      ctx.moveTo(cx - 2.4, cy - 7.5);
      ctx.lineTo(cx - 2.4, cy - 2.2);
      ctx.quadraticCurveTo(cx - 2.4, cy - 0.5, cx - 4.8, cy - 0.5);
      ctx.moveTo(cx - 4.8, cy - 0.5);
      ctx.lineTo(cx - 4.8, cy + 7.6);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(cx + 4.4, cy + 7.6);
      ctx.lineTo(cx + 4.4, cy - 7.5);
      ctx.quadraticCurveTo(cx + 8.0, cy - 5.0, cx + 6.8, cy + 0.5);
      ctx.lineTo(cx + 4.4, cy + 0.5);
      ctx.fill();
      ctx.stroke();
      break;
    }
    case "raven-poi-shop": {
      // Minimalist shopping bag
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.roundRect(cx - 6.8, cy - 2.6, 13.6, 10.2, 2.0);
      ctx.fill();
      ctx.beginPath();
      ctx.arc(cx, cy - 2.8, 4.0, Math.PI, 0);
      ctx.stroke();
      break;
    }
    case "raven-poi-transit": {
      // Minimalist train / bus front
      ctx.beginPath();
      ctx.roundRect(cx - 6.2, cy - 7.4, 12.4, 12.4, 2.6);
      ctx.fill();
      ctx.fillStyle = "#3f3f46";
      ctx.fillRect(cx - 4.2, cy - 5.2, 8.4, 4.8);
      ctx.beginPath();
      ctx.arc(cx - 3.0, cy + 2.4, 1.3, 0, Math.PI * 2);
      ctx.arc(cx + 3.0, cy + 2.4, 1.3, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#f4f4f6";
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(cx - 4.2, cy + 5.2);
      ctx.lineTo(cx - 6.2, cy + 8.0);
      ctx.moveTo(cx + 4.2, cy + 5.2);
      ctx.lineTo(cx + 6.2, cy + 8.0);
      ctx.stroke();
      break;
    }
    case "raven-poi-parking": {
      // Crisp bold 'P'
      ctx.font = "700 18px ui-sans-serif, system-ui, -apple-system, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("P", cx + 0.5, cy + 1.0);
      break;
    }
    case "raven-poi-school": {
      // Graduation cap
      ctx.beginPath();
      ctx.moveTo(cx, cy - 7.0);
      ctx.lineTo(cx + 8.8, cy - 2.2);
      ctx.lineTo(cx, cy + 2.4);
      ctx.lineTo(cx - 8.8, cy - 2.2);
      ctx.closePath();
      ctx.fill();
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(cx - 5.2, cy + 0.6);
      ctx.lineTo(cx - 5.2, cy + 5.2);
      ctx.quadraticCurveTo(cx, cy + 8.2, cx + 5.2, cy + 5.2);
      ctx.lineTo(cx + 5.2, cy + 0.6);
      ctx.stroke();
      break;
    }
    case "raven-poi-culture": {
      // Museum / classical columns
      ctx.beginPath();
      ctx.moveTo(cx, cy - 8.0);
      ctx.lineTo(cx + 8.2, cy - 3.2);
      ctx.lineTo(cx - 8.2, cy - 3.2);
      ctx.closePath();
      ctx.fill();
      ctx.fillRect(cx - 6.2, cy - 1.8, 2.4, 7.2);
      ctx.fillRect(cx - 1.2, cy - 1.8, 2.4, 7.2);
      ctx.fillRect(cx + 3.8, cy - 1.8, 2.4, 7.2);
      ctx.fillRect(cx - 8.2, cy + 5.6, 16.4, 2.2);
      break;
    }
    case "raven-poi-worship": {
      // Architectural dome / spire silhouette
      ctx.beginPath();
      ctx.moveTo(cx, cy - 8.2);
      ctx.lineTo(cx + 2.2, cy - 4.4);
      ctx.lineTo(cx - 2.2, cy - 4.4);
      ctx.closePath();
      ctx.fill();
      ctx.beginPath();
      ctx.arc(cx, cy - 0.5, 5.4, Math.PI, 0);
      ctx.lineTo(cx + 6.5, cy + 7.2);
      ctx.lineTo(cx - 6.5, cy + 7.2);
      ctx.closePath();
      ctx.fill();
      break;
    }
    case "raven-poi-park": {
      // Stylized tree
      ctx.beginPath();
      ctx.arc(cx, cy - 2.2, 5.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillRect(cx - 1.5, cy + 2.5, 3.0, 5.8);
      break;
    }
    case "raven-poi-lodging": {
      // Minimalist bed
      ctx.fillRect(cx - 8.0, cy - 5.2, 2.2, 11.4);
      ctx.fillRect(cx - 8.0, cy + 1.2, 16.0, 2.4);
      ctx.fillRect(cx + 5.8, cy + 1.2, 2.2, 5.0);
      ctx.beginPath();
      ctx.arc(cx - 3.2, cy - 1.8, 2.0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillRect(cx - 0.2, cy - 3.2, 7.8, 3.8);
      break;
    }
    case "raven-poi-finance": {
      // Building / civic / bank box
      ctx.beginPath();
      ctx.roundRect(cx - 6.6, cy - 6.2, 13.2, 12.6, 1.8);
      ctx.fill();
      ctx.fillStyle = "#3f3f46";
      ctx.fillRect(cx - 4.2, cy - 3.8, 2.8, 2.8);
      ctx.fillRect(cx + 1.4, cy - 3.8, 2.8, 2.8);
      ctx.fillRect(cx - 4.2, cy + 0.6, 2.8, 2.8);
      ctx.fillRect(cx + 1.4, cy + 0.6, 2.8, 2.8);
      break;
    }
    default: {
      // Crisp building/place marker dot inside ring
      ctx.beginPath();
      ctx.arc(cx, cy, 4.4, 0, Math.PI * 2);
      ctx.fill();
      break;
    }
  }

  return ctx.getImageData(0, 0, BADGE_SIZE, BADGE_SIZE);
}

const ALL_BADGE_IDS: RavenPoiBadgeId[] = [
  "raven-poi-hospital",
  "raven-poi-food",
  "raven-poi-shop",
  "raven-poi-transit",
  "raven-poi-parking",
  "raven-poi-school",
  "raven-poi-culture",
  "raven-poi-worship",
  "raven-poi-park",
  "raven-poi-lodging",
  "raven-poi-finance",
  "raven-poi-place",
];

export function getCandidateBadgeId(rank: number, selected: boolean, confirmed: boolean): string {
  const safeRank = Math.max(1, Math.min(9, Math.round(rank)));
  return `raven-cand-${safeRank}-${selected ? "sel" : "unsel"}${confirmed ? "-conf" : ""}`;
}

function drawCandidateBadgeCanvas(rank: number, selected: boolean, confirmed: boolean): ImageData | null {
  if (typeof document === "undefined") return null;
  const size = 76; // 2x HiDPI -> 38x38 logical px (room for outer halo ring + shadow)
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;

  const cx = size / 2;
  const cy = size / 2;
  const coreR = selected ? 26 : 24;

  // Soft outer tactical halo ring
  if (selected || confirmed) {
    ctx.beginPath();
    ctx.arc(cx, cy, coreR + 8.5, 0, Math.PI * 2);
    ctx.fillStyle = confirmed
      ? "rgba(16, 185, 129, 0.34)"
      : "rgba(255, 255, 255, 0.24)";
    ctx.fill();
  }

  // Ground shadow ring for sharp separation on 3D mountains
  ctx.beginPath();
  ctx.arc(cx, cy, coreR + 3.2, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(0, 0, 0, 0.65)";
  ctx.fill();

  // Main circular pastille fill
  ctx.beginPath();
  ctx.arc(cx, cy, coreR, 0, Math.PI * 2);
  ctx.fillStyle = selected ? "#ffffff" : "rgba(20, 20, 24, 0.94)";
  ctx.fill();

  // Crisp perimeter border
  ctx.lineWidth = selected ? 2.5 : 2.6;
  ctx.strokeStyle = confirmed
    ? "#34d399"
    : selected
      ? "rgba(255, 255, 255, 0.95)"
      : "rgba(228, 228, 236, 0.52)";
  ctx.stroke();

  // Crisp centered monospace numeral
  ctx.font = `${selected ? "700" : "600"} 23px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = selected ? "#09090b" : "#f4f4f6";
  ctx.fillText(String(rank), cx, cy + 1.2);

  return ctx.getImageData(0, 0, size, size);
}

function drawTargetLockBadgeCanvas(): ImageData | null {
  if (typeof document === "undefined") return null;
  const size = 128; // 2x HiDPI -> 64x64 logical px GPU target reticle
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;

  const cx = size / 2;
  const cy = size / 2;

  // Outer emerald radar glow
  const glow = ctx.createRadialGradient(cx, cy, 4, cx, cy, 56);
  glow.addColorStop(0, "rgba(16, 185, 129, 0.45)");
  glow.addColorStop(0.55, "rgba(16, 185, 129, 0.14)");
  glow.addColorStop(1, "rgba(16, 185, 129, 0)");
  ctx.fillStyle = glow;
  ctx.beginPath();
  ctx.arc(cx, cy, 56, 0, Math.PI * 2);
  ctx.fill();

  // Outer tactical ring
  ctx.beginPath();
  ctx.arc(cx, cy, 46, 0, Math.PI * 2);
  ctx.strokeStyle = "rgba(255, 255, 255, 0.58)";
  ctx.lineWidth = 2.0;
  ctx.stroke();

  // Dashed inner reticle ring
  ctx.save();
  ctx.setLineDash([7, 5]);
  ctx.beginPath();
  ctx.arc(cx, cy, 31, 0, Math.PI * 2);
  ctx.strokeStyle = "rgba(110, 231, 183, 0.88)";
  ctx.lineWidth = 2.2;
  ctx.stroke();
  ctx.restore();

  // Cardinal crosshair ticks
  ctx.strokeStyle = "rgba(255, 255, 255, 0.78)";
  ctx.lineWidth = 2.0;
  for (const [dx, dy] of [
    [0, -1],
    [1, 0],
    [0, 1],
    [-1, 0],
  ]) {
    ctx.beginPath();
    ctx.moveTo(cx + dx * 20, cy + dy * 20);
    ctx.lineTo(cx + dx * 52, cy + dy * 52);
    ctx.stroke();
  }

  // Center locked emerald core
  ctx.beginPath();
  ctx.arc(cx, cy, 13, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(255, 255, 255, 0.28)";
  ctx.fill();

  ctx.beginPath();
  ctx.arc(cx, cy, 8.5, 0, Math.PI * 2);
  ctx.fillStyle = "#34d399";
  ctx.fill();
  ctx.lineWidth = 2.2;
  ctx.strokeStyle = "#09090b";
  ctx.stroke();

  return ctx.getImageData(0, 0, size, size);
}

function drawExplorePinBadgeCanvas(): ImageData | null {
  if (typeof document === "undefined") return null;
  const size = 92; // 2x HiDPI -> 46x46 logical px
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;

  const cx = size / 2;
  const cy = size / 2;

  ctx.beginPath();
  ctx.arc(cx, cy, 34, 0, Math.PI * 2);
  ctx.strokeStyle = "rgba(255, 255, 255, 0.45)";
  ctx.lineWidth = 2.0;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(cx, cy, 14, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(255, 255, 255, 0.24)";
  ctx.fill();

  ctx.beginPath();
  ctx.arc(cx, cy, 7.5, 0, Math.PI * 2);
  ctx.fillStyle = "#ffffff";
  ctx.fill();
  ctx.lineWidth = 2.0;
  ctx.strokeStyle = "#09090b";
  ctx.stroke();

  return ctx.getImageData(0, 0, size, size);
}

export function registerRavenPoiBadges(map: maplibregl.Map): void {
  for (const id of ALL_BADGE_IDS) {
    if (map.hasImage(id)) continue;
    const imgData = drawBadgeCanvas(id);
    if (!imgData) continue;
    try {
      map.addImage(id, imgData, { pixelRatio: 2 });
    } catch {
      // Ignore if map style is mid-transition
    }
  }

  // Pre-register GPU terrain-locked candidate pastilles (#1..#5, selected/unselected, confirmed/normal)
  for (let rank = 1; rank <= 5; rank++) {
    for (const selected of [false, true]) {
      for (const confirmed of [false, true]) {
        const cid = getCandidateBadgeId(rank, selected, confirmed);
        if (map.hasImage(cid)) continue;
        const img = drawCandidateBadgeCanvas(rank, selected, confirmed);
        if (img) {
          try {
            map.addImage(cid, img, { pixelRatio: 2 });
          } catch {
            // Ignore
          }
        }
      }
    }
  }

  if (!map.hasImage("raven-target-lock")) {
    const tImg = drawTargetLockBadgeCanvas();
    if (tImg) {
      try {
        map.addImage("raven-target-lock", tImg, { pixelRatio: 2 });
      } catch {
        // Ignore
      }
    }
  }

  if (!map.hasImage("raven-explore-pin")) {
    const eImg = drawExplorePinBadgeCanvas();
    if (eImg) {
      try {
        map.addImage("raven-explore-pin", eImg, { pixelRatio: 2 });
      } catch {
        // Ignore
      }
    }
  }
}

export function registerSingleRavenPoiBadge(map: maplibregl.Map, id: string): void {
  if (map.hasImage(id)) return;

  if (id === "raven-target-lock") {
    const tImg = drawTargetLockBadgeCanvas();
    if (tImg) {
      try {
        map.addImage(id, tImg, { pixelRatio: 2 });
      } catch {
        // Ignore
      }
    }
    return;
  }

  if (id === "raven-explore-pin") {
    const eImg = drawExplorePinBadgeCanvas();
    if (eImg) {
      try {
        map.addImage(id, eImg, { pixelRatio: 2 });
      } catch {
        // Ignore
      }
    }
    return;
  }

  const candMatch = /^raven-cand-(\d+)-(sel|unsel)(-conf)?$/.exec(id);
  if (candMatch) {
    const rank = Number(candMatch[1]);
    const selected = candMatch[2] === "sel";
    const confirmed = Boolean(candMatch[3]);
    const cImg = drawCandidateBadgeCanvas(rank, selected, confirmed);
    if (cImg) {
      try {
        map.addImage(id, cImg, { pixelRatio: 2 });
      } catch {
        // Ignore
      }
    }
    return;
  }

  if (!ALL_BADGE_IDS.includes(id as RavenPoiBadgeId)) return;
  const imgData = drawBadgeCanvas(id as RavenPoiBadgeId);
  if (!imgData) return;
  try {
    map.addImage(id, imgData, { pixelRatio: 2 });
  } catch {
    // Ignore
  }
}

/**
 * MapLibre expression mapping OpenMapTiles `poi` (`subclass` / `class`) to our monochrome circular pastilles.
 */
export function buildPoiIconMatchExpression(): maplibregl.ExpressionSpecification {
  return [
    "match",
    ["coalesce", ["get", "subclass"], ["get", "class"], ""],
    ["hospital", "clinic", "doctors", "dentist", "pharmacy", "veterinary"],
    "raven-poi-hospital",
    ["restaurant", "cafe", "fast_food", "bar", "pub", "biergarten", "bakery", "ice_cream", "beer"],
    "raven-poi-food",
    [
      "supermarket",
      "grocery",
      "convenience",
      "mall",
      "department_store",
      "clothes",
      "clothing_store",
      "shop",
      "marketplace",
      "shoes",
      "electronics",
      "books",
      "butcher",
      "florist",
      "furniture",
      "hardware",
      "jewelry",
      "optician",
      "alcohol",
    ],
    "raven-poi-shop",
    [
      "station",
      "railway",
      "halt",
      "tram_stop",
      "subway",
      "bus_station",
      "bus",
      "ferry_terminal",
      "aerodrome",
      "airport",
    ],
    "raven-poi-transit",
    ["parking", "parking_entrance", "bicycle_parking", "fuel", "charging_station"],
    "raven-poi-parking",
    ["school", "college", "university", "kindergarten", "library"],
    "raven-poi-school",
    ["museum", "art_gallery", "gallery", "theatre", "cinema", "arts_centre", "monument", "castle", "attraction", "memorial"],
    "raven-poi-culture",
    ["place_of_worship", "church", "cathedral", "chapel", "mosque", "synagogue", "temple"],
    "raven-poi-worship",
    ["park", "garden", "stadium", "pitch", "sports_centre", "swimming_pool", "zoo", "playground", "cemetery"],
    "raven-poi-park",
    ["hotel", "hostel", "motel", "guest_house", "lodging", "campsite"],
    "raven-poi-lodging",
    ["bank", "atm", "post", "post_office", "police", "fire_station", "town_hall", "courthouse", "embassy", "office"],
    "raven-poi-finance",
    // Fallback to broad `class` matching if `subclass` was specific
    [
      "match",
      ["coalesce", ["get", "class"], ""],
      "hospital",
      "raven-poi-hospital",
      ["cafe", "restaurant", "fast_food", "bar", "beer"],
      "raven-poi-food",
      ["shop", "grocery", "clothing_store"],
      "raven-poi-shop",
      ["railway", "bus", "transit", "harbor"],
      "raven-poi-transit",
      ["school", "college", "library"],
      "raven-poi-school",
      ["museum", "art_gallery", "theatre", "cinema", "castle", "monument"],
      "raven-poi-culture",
      "place_of_worship",
      "raven-poi-worship",
      ["park", "stadium", "pitch", "zoo", "garden", "cemetery"],
      "raven-poi-park",
      "lodging",
      "raven-poi-lodging",
      ["bank", "post", "police", "town_hall", "office"],
      "raven-poi-finance",
      "raven-poi-place",
    ],
  ];
}
