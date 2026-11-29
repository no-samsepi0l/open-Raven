import { useEffect, useRef } from "react";

interface OceanIrStarfieldCanvasProps {
  lng: number;
  lat: number;
  bearing: number;
  pitch: number;
  zoom: number;
  isGlobe: boolean;
}

interface Star3D {
  x: number;
  y: number;
  z: number;
  radius: number;
  alpha: number;
  softGlow: boolean;
}

const OCEAN_IR_SPACE_BG = "#353535";
const STAR_COUNT = 3200;

/**
 * Générateur déterministe (Mulberry32) répartissant uniformément les étoiles
 * sur toute la sphère céleste 3D (360° complet, sans couture à l'antiméridien ±180°).
 */
function createSeededStars(count: number): Star3D[] {
  let seed = 0x6f636561; // "ocea"
  const nextRand = () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const stars: Star3D[] = [];
  for (let i = 0; i < count; i++) {
    const u = nextRand() * 2 - 1;
    const theta = nextRand() * Math.PI * 2;
    const rXY = Math.sqrt(Math.max(0, 1 - u * u));
    const x = rXY * Math.cos(theta);
    const y = u;
    const z = rXY * Math.sin(theta);

    const tier = nextRand();
    let radius: number;
    let alpha: number;
    let softGlow = false;

    if (tier < 0.66) {
      radius = 0.52 + nextRand() * 0.34;
      alpha = 0.18 + nextRand() * 0.24;
    } else if (tier < 0.92) {
      radius = 0.85 + nextRand() * 0.38;
      alpha = 0.44 + nextRand() * 0.28;
    } else {
      radius = 1.22 + nextRand() * 0.55;
      alpha = 0.74 + nextRand() * 0.22;
      softGlow = tier > 0.968;
    }

    stars.push({ x, y, z, radius, alpha, softGlow });
  }
  return stars;
}

const CELESTIAL_STARS = createSeededStars(STAR_COUNT);

/**
 * Voûte céleste 3D réelle (skybox à l'infini) projetée dans le repère exact de la caméra
 * orbitale autour du globe (longitude, latitude, cap `bearing` et inclinaison `pitch`).
 * - Les étoiles étant à l'infini DERRIÈRE la Terre, faire tourner la face avant de la Terre
 *   vers la droite fait défiler la voûte céleste derrière elle vers la gauche (optique 3D réelle
 *   identique à OceanIR / Mapbox Globe), avec un champ angulaire constant indépendant du zoom.
 */
export function OceanIrStarfieldCanvas({
  lng,
  lat,
  bearing,
  pitch,
  zoom,
  isGlobe,
}: OceanIrStarfieldCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const sizeRef = useRef<{ width: number; height: number; dpr: number }>({
    width: 0,
    height: 0,
    dpr: 1,
  });
  const cameraRef = useRef({ lng, lat, bearing, pitch, zoom, isGlobe });
  cameraRef.current = { lng, lat, bearing, pitch, zoom, isGlobe };

  const drawStars = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) return;

    const { width, height, dpr } = sizeRef.current;
    if (width <= 0 || height <= 0) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = OCEAN_IR_SPACE_BG;
    ctx.fillRect(0, 0, width, height);

    const cam = cameraRef.current;
    const zoomVisibility = !cam.isGlobe
      ? 0
      : cam.zoom <= 5.2
        ? 1
        : Math.max(0, 1 - (cam.zoom - 5.2) / 1.8);

    if (zoomVisibility <= 0.01) return;

    // Base orthonormée exacte de la caméra orbitale placée en (lng, lat) et visant le centre de la Terre (0,0,0)
    const lam = (cam.lng * Math.PI) / 180;
    const phi = (cam.lat * Math.PI) / 180;
    const bear = (cam.bearing * Math.PI) / 180;
    const pit = (cam.pitch * Math.PI) / 180;

    const cosPhi = Math.cos(phi);
    const sinPhi = Math.sin(phi);
    const cosLam = Math.cos(lam);
    const sinLam = Math.sin(lam);

    // Vecteur visée vers la Terre (-U_cam), Est (droite à cap 0°) et Nord (haut à cap 0°)
    const fx = -cosPhi * sinLam;
    const fy = -sinPhi;
    const fz = -cosPhi * cosLam;

    const ex = cosLam;
    const ey = 0;
    const ez = -sinLam;

    const nx = -sinPhi * sinLam;
    const ny = cosPhi;
    const nz = -sinPhi * cosLam;

    // Application du cap (bearing)
    const cosB = Math.cos(bear);
    const sinB = Math.sin(bear);
    const rx = ex * cosB - nx * sinB;
    const ry = ey * cosB - ny * sinB;
    const rz = ez * cosB - nz * sinB;

    const ux0 = ex * sinB + nx * cosB;
    const uy0 = ey * sinB + ny * cosB;
    const uz0 = ez * sinB + nz * cosB;

    // Application de l'inclinaison (pitch) vers l'horizon
    const cosP = Math.cos(pit);
    const sinP = Math.sin(pit);
    const lx = fx * cosP + ux0 * sinP;
    const ly = fy * cosP + uy0 * sinP;
    const lz = fz * cosP + uz0 * sinP;

    const ux = -fx * sinP + ux0 * cosP;
    const uy = -fy * sinP + uy0 * cosP;
    const uz = -fz * sinP + uz0 * cosP;

    const cx = width * 0.5;
    const cy = height * 0.5;
    // Champ angulaire constant : les étoiles à l'infini ne grossissent pas lorsqu'on zoome sur la Terre
    const focal = Math.hypot(width, height) * 0.62;

    for (let i = 0; i < CELESTIAL_STARS.length; i++) {
      const s = CELESTIAL_STARS[i];

      const camZ = s.x * lx + s.y * ly + s.z * lz;
      if (camZ <= 0.05) continue;

      const camX = s.x * rx + s.y * ry + s.z * rz;
      const camY = s.x * ux + s.y * uy + s.z * uz;

      const inv = focal / (1 + camZ);
      const sx = cx + camX * inv;
      const sy = cy - camY * inv;

      if (sx < -4 || sx > width + 4 || sy < -4 || sy > height + 4) continue;

      const a = s.alpha * zoomVisibility;
      if (s.softGlow) {
        ctx.fillStyle = `rgba(255, 255, 255, ${(a * 0.22).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(sx, sy, s.radius * 2.15, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.fillStyle = `rgba(255, 255, 255, ${a.toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(sx, sy, s.radius, 0, Math.PI * 2);
      ctx.fill();
    }
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const updateSize = () => {
      const parent = canvas.parentElement;
      if (!parent) return;
      const rect = parent.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.max(1, Math.round(rect.width));
      const height = Math.max(1, Math.round(rect.height));

      sizeRef.current = { width, height, dpr };
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      drawStars();
    };

    updateSize();
    const ro = new ResizeObserver(updateSize);
    if (canvas.parentElement) ro.observe(canvas.parentElement);
    return () => ro.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    drawStars();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lng, lat, bearing, pitch, zoom, isGlobe]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 z-0 h-full w-full select-none"
    />
  );
}
