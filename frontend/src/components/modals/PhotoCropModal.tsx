import { Check, Crop, Maximize2, RotateCcw, Scan, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

interface PhotoCropModalProps {
  files: File[];
  title?: string;
  subtitle?: string;
  onComplete: (croppedFiles: File[]) => void;
  onCancel: () => void;
}

interface NormalizedRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

type AspectPreset = "free" | "16:9" | "4:3" | "1:1";
type DragMode = "draw" | "move" | "nw" | "ne" | "sw" | "se" | "n" | "s" | "e" | "w";

const FULL_RECT: NormalizedRect = { x: 0, y: 0, w: 1, h: 1 };
const MIN_FRAC = 0.05;

const ASPECT_RATIOS: Record<AspectPreset, number | null> = {
  free: null,
  "16:9": 16 / 9,
  "4:3": 4 / 3,
  "1:1": 1,
};

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function isFullFrame(r: NormalizedRect): boolean {
  return r.x <= 0.004 && r.y <= 0.004 && r.w >= 0.992 && r.h >= 0.992;
}

function buildCenteredAspectRect(
  naturalW: number,
  naturalH: number,
  targetRatio: number
): NormalizedRect {
  if (naturalW <= 0 || naturalH <= 0) return FULL_RECT;
  const imgRatio = naturalW / naturalH;
  let w = 0.86;
  let h = (w * imgRatio) / targetRatio;
  if (h > 0.86) {
    h = 0.86;
    w = (h * targetRatio) / imgRatio;
  }
  w = clamp(w, MIN_FRAC, 1);
  h = clamp(h, MIN_FRAC, 1);
  return {
    x: (1 - w) / 2,
    y: (1 - h) / 2,
    w,
    h,
  };
}

async function renderCroppedFile(
  file: File,
  imgEl: HTMLImageElement,
  rect: NormalizedRect
): Promise<File> {
  // Preserve original bytes & raw EXIF metadata untouched when full frame is kept!
  if (isFullFrame(rect)) {
    return file;
  }
  const natW = imgEl.naturalWidth;
  const natH = imgEl.naturalHeight;
  if (natW <= 0 || natH <= 0) return file;

  const sx = Math.max(0, Math.round(rect.x * natW));
  const sy = Math.max(0, Math.round(rect.y * natH));
  const sw = Math.max(16, Math.min(natW - sx, Math.round(rect.w * natW)));
  const sh = Math.max(16, Math.min(natH - sy, Math.round(rect.h * natH)));

  const canvas = document.createElement("canvas");
  canvas.width = sw;
  canvas.height = sh;
  const ctx = canvas.getContext("2d");
  if (!ctx) return file;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(imgEl, sx, sy, sw, sh, 0, 0, sw, sh);

  const outMime = file.type === "image/png" ? "image/png" : "image/jpeg";
  const ext = outMime === "image/png" ? ".png" : ".jpg";
  const baseName = file.name.replace(/\.[^.]+$/, "");
  const croppedName = `${baseName}_crop${ext}`;

  const blob = await new Promise<Blob | null>((resolve) =>
    canvas.toBlob(resolve, outMime, outMime === "image/jpeg" ? 0.95 : undefined)
  );
  if (!blob) return file;
  return new File([blob], croppedName, { type: outMime, lastModified: Date.now() });
}

export function PhotoCropModal({
  files,
  title = "Select Scan Area",
  subtitle = "Drag on the photo or adjust the corners to focus the AI scan on a specific zone — or keep the full frame.",
  onComplete,
  onCancel,
}: PhotoCropModalProps) {
  const [currentIdx, setCurrentIdx] = useState(0);
  const [processedFiles, setProcessedFiles] = useState<File[]>([]);
  const [rect, setRect] = useState<NormalizedRect>(FULL_RECT);
  const [aspect, setAspect] = useState<AspectPreset>("free");
  const [naturalSize, setNaturalSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [exporting, setExporting] = useState(false);

  const stageRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const dragRef = useRef<{
    mode: DragMode;
    startX: number;
    startY: number;
    startRect: NormalizedRect;
    stageW: number;
    stageH: number;
  } | null>(null);

  const activeFile = files[currentIdx] ?? null;

  const previewUrl = useMemo(() => {
    if (!activeFile) return null;
    return URL.createObjectURL(activeFile);
  }, [activeFile]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  // Reset crop state whenever we advance to the next file
  useEffect(() => {
    setRect(FULL_RECT);
    setAspect("free");
    setNaturalSize({ w: 0, h: 0 });
  }, [currentIdx, activeFile]);

  const applyAspectPreset = (preset: AspectPreset) => {
    setAspect(preset);
    const ratio = ASPECT_RATIOS[preset];
    if (ratio === null) return;
    setRect(buildCenteredAspectRect(naturalSize.w || 16, naturalSize.h || 9, ratio));
  };

  const getRelativePoint = (clientX: number, clientY: number) => {
    const el = stageRef.current;
    if (!el) return { rx: 0, ry: 0, w: 1, h: 1 };
    const box = el.getBoundingClientRect();
    const w = Math.max(1, box.width);
    const h = Math.max(1, box.height);
    return {
      rx: clamp((clientX - box.left) / w, 0, 1),
      ry: clamp((clientY - box.top) / h, 0, 1),
      w,
      h,
    };
  };

  const startDrag = (e: React.PointerEvent, mode: DragMode) => {
    e.preventDefault();
    e.stopPropagation();
    const el = stageRef.current;
    if (!el) return;
    el.setPointerCapture(e.pointerId);
    const { rx, ry, w, h } = getRelativePoint(e.clientX, e.clientY);
    dragRef.current = {
      mode,
      startX: rx,
      startY: ry,
      startRect: { ...rect },
      stageW: w,
      stageH: h,
    };
    if (mode === "draw") {
      setRect({ x: rx, y: ry, w: 0.001, h: 0.001 });
    }
  };

  const onStagePointerMove = (e: React.PointerEvent) => {
    const d = dragRef.current;
    if (!d) return;
    const { rx, ry } = getRelativePoint(e.clientX, e.clientY);
    const dx = rx - d.startX;
    const dy = ry - d.startY;
    const targetRatio = ASPECT_RATIOS[aspect];
    const stageRatio = d.stageW / Math.max(1, d.stageH);

    if (d.mode === "move") {
      const nx = clamp(d.startRect.x + dx, 0, 1 - d.startRect.w);
      const ny = clamp(d.startRect.y + dy, 0, 1 - d.startRect.h);
      setRect({ ...d.startRect, x: nx, y: ny });
      return;
    }

    if (d.mode === "draw") {
      let x0 = Math.min(d.startX, rx);
      let y0 = Math.min(d.startY, ry);
      let nw = Math.abs(rx - d.startX);
      let nh = Math.abs(ry - d.startY);
      if (targetRatio !== null) {
        nh = (nw * stageRatio) / targetRatio;
        if (y0 + nh > 1) {
          nh = 1 - y0;
          nw = (nh * targetRatio) / stageRatio;
        }
        if (rx < d.startX) x0 = clamp(d.startX - nw, 0, 1 - nw);
        if (ry < d.startY) y0 = clamp(d.startY - nh, 0, 1 - nh);
      }
      setRect({
        x: clamp(x0, 0, 1 - MIN_FRAC),
        y: clamp(y0, 0, 1 - MIN_FRAC),
        w: clamp(nw, MIN_FRAC, 1 - x0),
        h: clamp(nh, MIN_FRAC, 1 - y0),
      });
      return;
    }

    // Resize from edges / corners
    let left = d.startRect.x;
    let top = d.startRect.y;
    let right = d.startRect.x + d.startRect.w;
    let bottom = d.startRect.y + d.startRect.h;

    if (d.mode.includes("w")) left = clamp(d.startRect.x + dx, 0, right - MIN_FRAC);
    if (d.mode.includes("e")) right = clamp(d.startRect.x + d.startRect.w + dx, left + MIN_FRAC, 1);
    if (d.mode.includes("n")) top = clamp(d.startRect.y + dy, 0, bottom - MIN_FRAC);
    if (d.mode.includes("s")) bottom = clamp(d.startRect.y + d.startRect.h + dy, top + MIN_FRAC, 1);

    let nw = right - left;
    let nh = bottom - top;

    if (targetRatio !== null) {
      if (d.mode === "n" || d.mode === "s") {
        nw = (nh * targetRatio) / stageRatio;
        const cx = (left + right) / 2;
        left = clamp(cx - nw / 2, 0, 1 - nw);
        right = left + nw;
      } else {
        nh = (nw * stageRatio) / targetRatio;
        if (d.mode.includes("n")) {
          top = clamp(bottom - nh, 0, bottom - MIN_FRAC);
          nh = bottom - top;
          nw = (nh * targetRatio) / stageRatio;
          if (d.mode.includes("w")) left = clamp(right - nw, 0, right - MIN_FRAC);
          else right = clamp(left + nw, left + MIN_FRAC, 1);
        } else {
          bottom = clamp(top + nh, top + MIN_FRAC, 1);
          nh = bottom - top;
          nw = (nh * targetRatio) / stageRatio;
          if (d.mode.includes("w")) left = clamp(right - nw, 0, right - MIN_FRAC);
          else right = clamp(left + nw, left + MIN_FRAC, 1);
        }
      }
    }

    setRect({
      x: clamp(left, 0, 1 - MIN_FRAC),
      y: clamp(top, 0, 1 - MIN_FRAC),
      w: clamp(right - left, MIN_FRAC, 1),
      h: clamp(bottom - top, MIN_FRAC, 1),
    });
  };

  const onStagePointerUp = (e: React.PointerEvent) => {
    const d = dragRef.current;
    if (!d) return;
    if (stageRef.current?.hasPointerCapture(e.pointerId)) {
      stageRef.current.releasePointerCapture(e.pointerId);
    }
    dragRef.current = null;
    // If user just single-clicked without dragging a meaningful box during draw, restore full frame
    if (d.mode === "draw" && (rect.w < 0.025 || rect.h < 0.025)) {
      setRect(FULL_RECT);
    }
  };

  const commitCurrent = useCallback(
    async (useFullOverride = false) => {
      if (!activeFile || exporting) return;
      setExporting(true);
      try {
        const finalFile =
          useFullOverride || !imgRef.current
            ? activeFile
            : await renderCroppedFile(activeFile, imgRef.current, rect);
        const nextList = [...processedFiles, finalFile];
        if (currentIdx + 1 < files.length) {
          setProcessedFiles(nextList);
          setCurrentIdx(currentIdx + 1);
        } else {
          onComplete(nextList);
        }
      } finally {
        setExporting(false);
      }
    },
    [activeFile, currentIdx, exporting, files.length, onComplete, processedFiles, rect]
  );

  const handleUseAllFull = () => {
    const remaining = files.slice(currentIdx);
    onComplete([...processedFiles, ...remaining]);
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onCancel();
      } else if (e.key === "Enter" && !exporting) {
        e.preventDefault();
        void commitCurrent(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [commitCurrent, exporting, onCancel]);

  if (!activeFile || !previewUrl) return null;

  const fullSelected = isFullFrame(rect);
  const cropPxW = naturalSize.w ? Math.max(1, Math.round(rect.w * naturalSize.w)) : 0;
  const cropPxH = naturalSize.h ? Math.max(1, Math.round(rect.h * naturalSize.h)) : 0;
  const areaPct = Math.max(1, Math.round(rect.w * rect.h * 100));
  const isLast = currentIdx + 1 >= files.length;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-xl">
      <div className="flex max-h-[92vh] w-[920px] max-w-[95vw] flex-col overflow-hidden rounded-2xl raven-glass text-zinc-100 shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between gap-3 border-b border-white/10 px-5 py-3.5">
          <div className="flex items-center gap-3 min-w-0">
            <div className="flex h-8 w-10 shrink-0 items-center justify-center rounded-lg border border-white/15 bg-black/80 px-1.5">
              <img
                src="/open-raven-mark.png"
                alt="Open-Raven"
                className="h-4.5 w-auto object-contain select-none"
                draggable={false}
              />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h2 className="text-xs font-semibold uppercase tracking-[0.18em] text-zinc-100">
                  {title}
                </h2>
                {files.length > 1 && (
                  <span className="rounded-md border border-white/15 bg-white/10 px-1.5 py-0.5 font-mono text-[10px] text-zinc-200">
                    Photo {currentIdx + 1} / {files.length}
                  </span>
                )}
              </div>
              <p className="mt-0.5 truncate text-[11px] text-zinc-400">
                <span className="font-mono text-zinc-300">{activeFile.name}</span>
                {" · "}
                {subtitle}
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onCancel}
            className="rounded-lg p-1.5 text-zinc-400 hover:bg-white/10 hover:text-white transition-colors cursor-pointer shrink-0"
            title="Cancel (Esc)"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Interactive Crop Stage */}
        <div className="relative flex flex-1 min-h-[280px] items-center justify-center overflow-hidden bg-black/75 p-5 select-none">
          <div
            ref={stageRef}
            onPointerDown={(e) => startDrag(e, "draw")}
            onPointerMove={onStagePointerMove}
            onPointerUp={onStagePointerUp}
            onPointerCancel={onStagePointerUp}
            className="relative inline-block max-h-[58vh] max-w-full cursor-crosshair touch-none rounded-lg overflow-hidden ring-1 ring-white/15 shadow-[0_20px_60px_rgba(0,0,0,0.9)]"
          >
            <img
              ref={imgRef}
              src={previewUrl}
              alt={activeFile.name}
              draggable={false}
              onLoad={(e) => {
                const el = e.currentTarget;
                setNaturalSize({ w: el.naturalWidth, h: el.naturalHeight });
              }}
              className="block max-h-[58vh] max-w-[84vw] w-auto h-auto object-contain select-none"
            />

            {/* 4-panel dark mask outside the active selection */}
            {!fullSelected && (
              <>
                <div
                  className="pointer-events-none absolute left-0 right-0 top-0 bg-black/70"
                  style={{ height: `${rect.y * 100}%` }}
                />
                <div
                  className="pointer-events-none absolute left-0 right-0 bottom-0 bg-black/70"
                  style={{ top: `${(rect.y + rect.h) * 100}%` }}
                />
                <div
                  className="pointer-events-none absolute left-0 bg-black/70"
                  style={{
                    top: `${rect.y * 100}%`,
                    height: `${rect.h * 100}%`,
                    width: `${rect.x * 100}%`,
                  }}
                />
                <div
                  className="pointer-events-none absolute right-0 bg-black/70"
                  style={{
                    top: `${rect.y * 100}%`,
                    height: `${rect.h * 100}%`,
                    left: `${(rect.x + rect.w) * 100}%`,
                  }}
                />
              </>
            )}

            {/* Active Selection Box */}
            <div
              onPointerDown={(e) => startDrag(e, fullSelected ? "draw" : "move")}
              className={`absolute border-[1.5px] border-white/90 shadow-[0_0_0_1px_rgba(0,0,0,0.65)] ${
                fullSelected ? "cursor-crosshair" : "cursor-move"
              }`}
              style={{
                left: `${rect.x * 100}%`,
                top: `${rect.y * 100}%`,
                width: `${rect.w * 100}%`,
                height: `${rect.h * 100}%`,
              }}
            >
              {/* Rule-of-thirds tactical grid */}
              <div className="pointer-events-none absolute inset-0">
                <div className="absolute left-1/3 top-0 bottom-0 w-px bg-white/18" />
                <div className="absolute left-2/3 top-0 bottom-0 w-px bg-white/18" />
                <div className="absolute top-1/3 left-0 right-0 h-px bg-white/18" />
                <div className="absolute top-2/3 left-0 right-0 h-px bg-white/18" />
                <div className="absolute left-1/2 top-1/2 h-3 w-px -translate-x-1/2 -translate-y-1/2 bg-white/40" />
                <div className="absolute left-1/2 top-1/2 h-px w-3 -translate-x-1/2 -translate-y-1/2 bg-white/40" />
              </div>

              {/* 4 Corner L-bracket handles */}
              <div
                onPointerDown={(e) => startDrag(e, "nw")}
                className="absolute -left-1.5 -top-1.5 h-5 w-5 cursor-nwse-resize"
              >
                <span className="absolute left-1 top-1 h-3.5 w-[2.5px] bg-white shadow" />
                <span className="absolute left-1 top-1 h-[2.5px] w-3.5 bg-white shadow" />
              </div>
              <div
                onPointerDown={(e) => startDrag(e, "ne")}
                className="absolute -right-1.5 -top-1.5 h-5 w-5 cursor-nesw-resize"
              >
                <span className="absolute right-1 top-1 h-3.5 w-[2.5px] bg-white shadow" />
                <span className="absolute right-1 top-1 h-[2.5px] w-3.5 bg-white shadow" />
              </div>
              <div
                onPointerDown={(e) => startDrag(e, "sw")}
                className="absolute -bottom-1.5 -left-1.5 h-5 w-5 cursor-nesw-resize"
              >
                <span className="absolute bottom-1 left-1 h-3.5 w-[2.5px] bg-white shadow" />
                <span className="absolute bottom-1 left-1 h-[2.5px] w-3.5 bg-white shadow" />
              </div>
              <div
                onPointerDown={(e) => startDrag(e, "se")}
                className="absolute -bottom-1.5 -right-1.5 h-5 w-5 cursor-nwse-resize"
              >
                <span className="absolute bottom-1 right-1 h-3.5 w-[2.5px] bg-white shadow" />
                <span className="absolute bottom-1 right-1 h-[2.5px] w-3.5 bg-white shadow" />
              </div>

              {/* 4 Edge mid-handles */}
              <div
                onPointerDown={(e) => startDrag(e, "n")}
                className="absolute -top-1.5 left-1/2 flex h-3 w-10 -translate-x-1/2 cursor-ns-resize items-center justify-center"
              >
                <span className="h-[2.5px] w-6 rounded-full bg-white/85 shadow" />
              </div>
              <div
                onPointerDown={(e) => startDrag(e, "s")}
                className="absolute -bottom-1.5 left-1/2 flex h-3 w-10 -translate-x-1/2 cursor-ns-resize items-center justify-center"
              >
                <span className="h-[2.5px] w-6 rounded-full bg-white/85 shadow" />
              </div>
              <div
                onPointerDown={(e) => startDrag(e, "w")}
                className="absolute -left-1.5 top-1/2 flex h-10 w-3 -translate-y-1/2 cursor-ew-resize items-center justify-center"
              >
                <span className="h-6 w-[2.5px] rounded-full bg-white/85 shadow" />
              </div>
              <div
                onPointerDown={(e) => startDrag(e, "e")}
                className="absolute -right-1.5 top-1/2 flex h-10 w-3 -translate-y-1/2 cursor-ew-resize items-center justify-center"
              >
                <span className="h-6 w-[2.5px] rounded-full bg-white/85 shadow" />
              </div>
            </div>
          </div>
        </div>

        {/* Footer Controls */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/10 bg-black/55 px-5 py-3">
          {/* Left: Ratio Presets + Live Pixel Readout */}
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1 rounded-lg border border-white/10 bg-black/60 p-0.5">
              {(["free", "16:9", "4:3", "1:1"] as AspectPreset[]).map((preset) => (
                <button
                  key={preset}
                  type="button"
                  onClick={() => applyAspectPreset(preset)}
                  className={`rounded-md px-2 py-1 font-mono text-[10px] uppercase transition-colors cursor-pointer ${
                    aspect === preset
                      ? "bg-white/15 text-white font-semibold"
                      : "text-zinc-400 hover:text-zinc-200"
                  }`}
                >
                  {preset}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={() => {
                setAspect("free");
                setRect(FULL_RECT);
              }}
              className="flex items-center gap-1 rounded-lg border border-white/12 bg-white/[0.04] px-2.5 py-1 text-[11px] text-zinc-300 hover:border-white/25 hover:text-white transition-colors cursor-pointer"
              title="Reset to full photo"
            >
              <RotateCcw className="h-3 w-3" />
              <span>Full Frame</span>
            </button>

            {naturalSize.w > 0 && (
              <span className="rounded-lg border border-white/10 bg-black/50 px-2 py-1 font-mono text-[10px] text-zinc-300">
                {fullSelected
                  ? `Full · ${naturalSize.w}×${naturalSize.h} px (EXIF kept)`
                  : `Crop · ${cropPxW}×${cropPxH} px (${areaPct}%)`}
              </span>
            )}
          </div>

          {/* Right: Actions */}
          <div className="flex items-center gap-2">
            {files.length > 1 && (
              <button
                type="button"
                onClick={handleUseAllFull}
                className="flex items-center gap-1.5 rounded-xl border border-white/12 bg-white/[0.04] px-3 py-2 text-xs text-zinc-300 hover:border-white/25 hover:text-white transition-colors cursor-pointer"
              >
                <Maximize2 className="h-3.5 w-3.5" />
                <span>Use All Full</span>
              </button>
            )}

            {!fullSelected && (
              <button
                type="button"
                disabled={exporting}
                onClick={() => void commitCurrent(true)}
                className="rounded-xl border border-white/12 bg-white/[0.05] px-3 py-2 text-xs text-zinc-300 hover:border-white/25 hover:text-white transition-colors cursor-pointer"
              >
                Use Full Photo
              </button>
            )}

            <button
              type="button"
              disabled={exporting}
              onClick={() => void commitCurrent(false)}
              className="flex items-center gap-1.5 rounded-xl bg-zinc-100 px-4 py-2 text-xs font-semibold text-zinc-950 hover:bg-white transition-colors shadow-lg cursor-pointer disabled:opacity-50"
            >
              {fullSelected ? (
                <Scan className="h-3.5 w-3.5" />
              ) : isLast ? (
                <Crop className="h-3.5 w-3.5" />
              ) : (
                <Check className="h-3.5 w-3.5" />
              )}
              <span>
                {exporting
                  ? "Cropping..."
                  : isLast
                    ? fullSelected
                      ? "Scan Full Photo"
                      : "Scan Selection"
                    : fullSelected
                      ? "Keep Full & Next"
                      : "Crop & Next"}
              </span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
