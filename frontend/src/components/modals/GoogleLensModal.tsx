import {
  Check,
  ClipboardCheck,
  ExternalLink,
  KeyRound,
  Loader2,
  Maximize2,
  ScanSearch,
  Sparkles,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { resolveApiUrl } from "../../config";
import { runGoogleLensSearch } from "../../services/api";
import type {
  GoogleLensKnowledgeGraph,
  GoogleLensSearchResponse,
  GoogleLensSearchType,
  ReverseImageSample,
} from "../../types/geoint";

interface GoogleLensModalProps {
  open: boolean;
  imageUrl: string | null;
  imageFile: File | null;
  filename: string | null;
  investigationId: string | null;
  sessionSamples: ReverseImageSample[];
  serpapiApiKey: string;
  googleVisionApiKey: string;
  onSaveSerpapiKey: (key: string) => void;
  onSamplesReceived?: (samples: ReverseImageSample[]) => void;
  onDecideReverseSample: (sampleId: string, decision: "pending" | "confirmed" | "rejected") => void;
  onClose: () => void;
}

interface NormRect {
  x: number; // 0..1
  y: number; // 0..1
  w: number; // 0..1
  h: number; // 0..1
}

type DragMode = "draw" | "move" | "nw" | "ne" | "sw" | "se";

const FULL_RECT: NormRect = { x: 0, y: 0, w: 1, h: 1 };
const MIN_BOX = 0.06;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function isFullRect(r: NormRect): boolean {
  return r.x <= 0.01 && r.y <= 0.01 && r.w >= 0.98 && r.h >= 0.98;
}

async function renderCroppedBlob(
  imgEl: HTMLImageElement,
  rect: NormRect,
  mime: "image/png" | "image/jpeg" = "image/png",
  quality = 0.92
): Promise<Blob | null> {
  const natW = imgEl.naturalWidth;
  const natH = imgEl.naturalHeight;
  if (!natW || !natH) return null;

  const sx = Math.round(rect.x * natW);
  const sy = Math.round(rect.y * natH);
  const sw = Math.max(16, Math.round(rect.w * natW));
  const sh = Math.max(16, Math.round(rect.h * natH));

  const maxSide = 1440;
  const scale = Math.min(1, maxSide / Math.max(sw, sh));
  const dw = Math.max(16, Math.round(sw * scale));
  const dh = Math.max(16, Math.round(sh * scale));

  const canvas = document.createElement("canvas");
  canvas.width = dw;
  canvas.height = dh;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.drawImage(imgEl, sx, sy, sw, sh, 0, 0, dw, dh);

  return new Promise((resolve) => {
    canvas.toBlob((blob) => resolve(blob), mime, quality);
  });
}

export function GoogleLensModal({
  open,
  imageUrl,
  imageFile,
  filename,
  investigationId,
  sessionSamples,
  serpapiApiKey,
  googleVisionApiKey,
  onSaveSerpapiKey,
  onSamplesReceived,
  onDecideReverseSample,
  onClose,
}: GoogleLensModalProps) {
  const [rect, setRect] = useState<NormRect>(FULL_RECT);
  const [searchType, setSearchType] = useState<GoogleLensSearchType>("all");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<GoogleLensSearchResponse | null>(null);
  const [clipboardNotice, setClipboardNotice] = useState<string | null>(null);
  const [quickKeyInput, setQuickKeyInput] = useState("");
  const imgRef = useRef<HTMLImageElement>(null);
  const frameRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<{
    mode: DragMode;
    startX: number;
    startY: number;
    orig: NormRect;
  } | null>(null);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  useEffect(() => {
    if (!open) return;
    setRect(FULL_RECT);
    setError(null);
    setClipboardNotice(null);
  }, [open, imageUrl]);

  // Merge latest user decisions from sessionSamples into displayed results
  const displayedSamples = useMemo<ReverseImageSample[]>(() => {
    const decisionById = new Map(sessionSamples.map((s) => [s.id, s.user_decision]));
    const decisionByUrl = new Map(sessionSamples.map((s) => [s.page_url, s.user_decision]));
    const base = response?.samples ?? (investigationId ? sessionSamples : []);
    return base.map((s) => ({
      ...s,
      user_decision: decisionById.get(s.id) ?? decisionByUrl.get(s.page_url) ?? s.user_decision,
    }));
  }, [response, sessionSamples, investigationId]);

  const knowledgeGraph = useMemo<GoogleLensKnowledgeGraph[]>(
    () => response?.knowledge_graph ?? [],
    [response]
  );

  const exactSamples = useMemo(
    () => displayedSamples.filter((s) => s.match_type === "exact_match"),
    [displayedSamples]
  );
  const visualSamples = useMemo(
    () => displayedSamples.filter((s) => s.match_type !== "exact_match"),
    [displayedSamples]
  );

  const getPointerNorm = (clientX: number, clientY: number): { nx: number; ny: number } | null => {
    const box = frameRef.current?.getBoundingClientRect();
    if (!box || box.width <= 0 || box.height <= 0) return null;
    return {
      nx: clamp((clientX - box.left) / box.width, 0, 1),
      ny: clamp((clientY - box.top) / box.height, 0, 1),
    };
  };

  const beginDrag = (mode: DragMode, e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const pt = getPointerNorm(e.clientX, e.clientY);
    if (!pt) return;
    dragRef.current = {
      mode,
      startX: pt.nx,
      startY: pt.ny,
      orig: { ...rect },
    };
    if (mode === "draw") {
      setRect({ x: pt.nx, y: pt.ny, w: 0.01, h: 0.01 });
    }
  };

  useEffect(() => {
    if (!open) return;
    const onMove = (e: MouseEvent) => {
      const drag = dragRef.current;
      if (!drag) return;
      const pt = getPointerNorm(e.clientX, e.clientY);
      if (!pt) return;
      const dx = pt.nx - drag.startX;
      const dy = pt.ny - drag.startY;
      const o = drag.orig;

      if (drag.mode === "draw") {
        const x0 = Math.min(drag.startX, pt.nx);
        const y0 = Math.min(drag.startY, pt.ny);
        const w = Math.max(MIN_BOX, Math.abs(pt.nx - drag.startX));
        const h = Math.max(MIN_BOX, Math.abs(pt.ny - drag.startY));
        setRect({
          x: clamp(x0, 0, 1 - MIN_BOX),
          y: clamp(y0, 0, 1 - MIN_BOX),
          w: Math.min(w, 1 - x0),
          h: Math.min(h, 1 - y0),
        });
      } else if (drag.mode === "move") {
        setRect({
          x: clamp(o.x + dx, 0, 1 - o.w),
          y: clamp(o.y + dy, 0, 1 - o.h),
          w: o.w,
          h: o.h,
        });
      } else if (drag.mode === "nw") {
        const nx = clamp(o.x + dx, 0, o.x + o.w - MIN_BOX);
        const ny = clamp(o.y + dy, 0, o.y + o.h - MIN_BOX);
        setRect({ x: nx, y: ny, w: o.x + o.w - nx, h: o.y + o.h - ny });
      } else if (drag.mode === "ne") {
        const ny = clamp(o.y + dy, 0, o.y + o.h - MIN_BOX);
        const nw = clamp(o.w + dx, MIN_BOX, 1 - o.x);
        setRect({ x: o.x, y: ny, w: nw, h: o.y + o.h - ny });
      } else if (drag.mode === "sw") {
        const nx = clamp(o.x + dx, 0, o.x + o.w - MIN_BOX);
        const nh = clamp(o.h + dy, MIN_BOX, 1 - o.y);
        setRect({ x: nx, y: o.y, w: o.x + o.w - nx, h: nh });
      } else if (drag.mode === "se") {
        setRect({
          x: o.x,
          y: o.y,
          w: clamp(o.w + dx, MIN_BOX, 1 - o.x),
          h: clamp(o.h + dy, MIN_BOX, 1 - o.y),
        });
      }
    };

    const onUp = () => {
      if (dragRef.current) {
        dragRef.current = null;
      }
    };

    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [open]);

  const executeLensSearch = useCallback(
    async (overrideSerpapiKey?: string, overrideType?: GoogleLensSearchType) => {
      if (!imageUrl && !imageFile && !investigationId) return;
      setLoading(true);
      setError(null);
      setClipboardNotice(null);

      try {
        const activeType = overrideType ?? searchType;
        const useCrop = !isFullRect(rect);
        const cropBbox: [number, number, number, number] | null = useCrop
          ? [
              Math.round(rect.y * 1000),
              Math.round(rect.x * 1000),
              Math.round((rect.y + rect.h) * 1000),
              Math.round((rect.x + rect.w) * 1000),
            ]
          : null;

        // If the user is before Cycle 1 (no investigationId) OR viewing an extra photo,
        // send the image blob directly; otherwise backend can read session image directly.
        let uploadBlob: File | Blob | null = imageFile;
        if (!uploadBlob && imgRef.current && !investigationId) {
          uploadBlob = await renderCroppedBlob(imgRef.current, FULL_RECT, "image/jpeg", 0.92);
        }

        const res = await runGoogleLensSearch({
          image: uploadBlob,
          investigationId,
          cropBbox,
          searchType: activeType,
          engine: "auto",
          serpapiApiKey: overrideSerpapiKey ?? serpapiApiKey,
          googleVisionApiKey,
        });
        setResponse(res);
        if (res.samples.length > 0 && onSamplesReceived) {
          onSamplesReceived(res.samples);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Google Lens search failed.");
      } finally {
        setLoading(false);
      }
    },
    [
      imageUrl,
      imageFile,
      investigationId,
      rect,
      searchType,
      serpapiApiKey,
      googleVisionApiKey,
      onSamplesReceived,
    ]
  );

  const handleCopyAndOpenGoogleLens = useCallback(async () => {
    setClipboardNotice(null);
    setError(null);
    try {
      const img = imgRef.current;
      if (img && navigator.clipboard && "ClipboardItem" in window) {
        const blob = await renderCroppedBlob(img, rect, "image/png", 0.95);
        if (blob) {
          await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
          setClipboardNotice(
            isFullRect(rect)
              ? "Full image copied to clipboard! Press Ctrl+V inside Google Lens."
              : "Selected crop copied to clipboard! Press Ctrl+V inside Google Lens."
          );
        }
      } else {
        setClipboardNotice("Google Lens opened — drag or paste your photo directly inside lens.google.com.");
      }
    } catch {
      setClipboardNotice("Google Lens opened — paste or upload your image directly inside lens.google.com.");
    }
    window.open("https://lens.google.com/", "_blank", "noopener,noreferrer");
  }, [rect]);

  if (!open || !imageUrl) return null;

  const isCropped = !isFullRect(rect);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-md p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="flex h-[84vh] max-h-[780px] w-full max-w-[1060px] flex-col overflow-hidden rounded-2xl raven-glass border border-white/15 text-zinc-100 shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between gap-3 border-b border-white/10 bg-black/50 px-4 py-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="flex h-8 w-8 items-center justify-center rounded-xl border border-sky-400/40 bg-sky-500/15 text-sky-300 shrink-0">
              <ScanSearch className="h-4 w-4" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-semibold text-white truncate">
                  Google Lens Reverse Image Search
                </h2>
                <span className="rounded border border-sky-400/35 bg-sky-500/15 px-1.5 py-0.5 font-mono text-[9px] uppercase tracking-wider text-sky-200">
                  On-Demand · 0 Gemini Quota
                </span>
              </div>
              <p className="text-[11px] text-zinc-400 truncate">
                {filename || "Active target image"} — Drag a box on the photo to search a specific building, storefront, or landmark.
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-white/10 bg-white/[0.04] p-1.5 text-zinc-400 hover:bg-white/12 hover:text-white transition-colors cursor-pointer shrink-0"
            title="Close Google Lens"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Body: Left Visual Selector + Right Google Lens Results */}
        <div className="grid flex-1 min-h-0 grid-cols-1 lg:grid-cols-12">
          {/* Left: Interactive Crop & Controls */}
          <div className="flex flex-col border-b lg:border-b-0 lg:border-r border-white/10 bg-black/45 p-4 lg:col-span-5 min-h-0">
            <div className="mb-2 flex items-center justify-between text-[10px] font-mono">
              <span className="uppercase tracking-wider text-zinc-400">
                {isCropped
                  ? `Selection · ${Math.round(rect.w * 100)}% × ${Math.round(rect.h * 100)}%`
                  : "Full Image Selected"}
              </span>
              {isCropped && (
                <button
                  type="button"
                  onClick={() => setRect(FULL_RECT)}
                  className="flex items-center gap-1 rounded border border-white/15 bg-white/[0.06] px-2 py-0.5 text-[10px] text-zinc-200 hover:bg-white/14 cursor-pointer"
                >
                  <Maximize2 className="h-2.5 w-2.5" />
                  <span>Full Image</span>
                </button>
              )}
            </div>

            <div className="relative flex flex-1 min-h-[220px] items-center justify-center overflow-hidden rounded-xl border border-white/10 bg-black/80 p-2 select-none">
              <div
                ref={frameRef}
                onMouseDown={(e) => beginDrag("draw", e)}
                className="relative inline-block max-h-full max-w-full cursor-crosshair"
              >
                <img
                  ref={imgRef}
                  src={imageUrl}
                  alt="Google Lens target"
                  crossOrigin="anonymous"
                  draggable={false}
                  className="block max-h-[42vh] lg:max-h-[48vh] max-w-full w-auto h-auto object-contain rounded"
                />

                {/* Dimmed exterior mask when cropped */}
                {isCropped && (
                  <>
                    <div
                      className="pointer-events-none absolute inset-x-0 top-0 bg-black/60"
                      style={{ height: `${rect.y * 100}%` }}
                    />
                    <div
                      className="pointer-events-none absolute inset-x-0 bottom-0 bg-black/60"
                      style={{ height: `${Math.max(0, (1 - rect.y - rect.h) * 100)}%` }}
                    />
                    <div
                      className="pointer-events-none absolute left-0 bg-black/60"
                      style={{
                        top: `${rect.y * 100}%`,
                        height: `${rect.h * 100}%`,
                        width: `${rect.x * 100}%`,
                      }}
                    />
                    <div
                      className="pointer-events-none absolute right-0 bg-black/60"
                      style={{
                        top: `${rect.y * 100}%`,
                        height: `${rect.h * 100}%`,
                        width: `${Math.max(0, (1 - rect.x - rect.w) * 100)}%`,
                      }}
                    />
                  </>
                )}

                {/* Google Lens Tactical Corner Frame */}
                <div
                  onMouseDown={(e) => beginDrag("move", e)}
                  style={{
                    left: `${rect.x * 100}%`,
                    top: `${rect.y * 100}%`,
                    width: `${rect.w * 100}%`,
                    height: `${rect.h * 100}%`,
                  }}
                  className="absolute border border-sky-300/75 shadow-[0_0_20px_rgba(56,189,248,0.22)] cursor-move"
                >
                  {/* 4 Corner Handles */}
                  <div
                    onMouseDown={(e) => beginDrag("nw", e)}
                    className="absolute -left-1.5 -top-1.5 h-4 w-4 border-l-[3px] border-t-[3px] border-white rounded-tl-sm cursor-nwse-resize"
                  />
                  <div
                    onMouseDown={(e) => beginDrag("ne", e)}
                    className="absolute -right-1.5 -top-1.5 h-4 w-4 border-r-[3px] border-t-[3px] border-white rounded-tr-sm cursor-nesw-resize"
                  />
                  <div
                    onMouseDown={(e) => beginDrag("sw", e)}
                    className="absolute -bottom-1.5 -left-1.5 h-4 w-4 border-b-[3px] border-l-[3px] border-white rounded-bl-sm cursor-nesw-resize"
                  />
                  <div
                    onMouseDown={(e) => beginDrag("se", e)}
                    className="absolute -bottom-1.5 -right-1.5 h-4 w-4 border-b-[3px] border-r-[3px] border-white rounded-br-sm cursor-nwse-resize"
                  />
                </div>
              </div>
            </div>

            {/* Search Type Tabs (Google Lens native tabs) */}
            <div className="mt-3 grid grid-cols-3 gap-1 rounded-xl border border-white/10 bg-black/60 p-1 font-mono text-[10px]">
              {(
                [
                  { id: "all", label: "All Lens" },
                  { id: "exact_matches", label: "Exact Matches" },
                  { id: "visual_matches", label: "Visual Matches" },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setSearchType(tab.id)}
                  className={`rounded-lg py-1.5 transition-all cursor-pointer ${
                    searchType === tab.id
                      ? "bg-sky-500/25 text-sky-100 border border-sky-400/45 font-semibold"
                      : "text-zinc-400 hover:text-zinc-200 border border-transparent"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            {/* Action Buttons */}
            <div className="mt-3 space-y-2">
              <button
                type="button"
                disabled={loading}
                onClick={() => void executeLensSearch()}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-sky-400 px-4 py-2.5 text-xs font-semibold text-zinc-950 shadow-[0_0_24px_rgba(56,189,248,0.28)] hover:bg-sky-300 disabled:opacity-60 transition-all cursor-pointer"
              >
                {loading ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>Querying Google Lens...</span>
                  </>
                ) : (
                  <>
                    <ScanSearch className="h-4 w-4" />
                    <span>
                      {isCropped ? "Search Selected Area on Google Lens" : "Run Google Lens Search"}
                    </span>
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={() => void handleCopyAndOpenGoogleLens()}
                className="flex w-full items-center justify-center gap-2 rounded-xl border border-white/15 bg-white/[0.06] px-4 py-2 text-xs font-medium text-zinc-100 hover:bg-white/[0.12] hover:border-white/30 transition-all cursor-pointer"
                title="Copies your exact image or crop to clipboard and opens official lens.google.com ($0, no API key needed)"
              >
                <ExternalLink className="h-3.5 w-3.5 text-sky-300" />
                <span>Copy {isCropped ? "Crop" : "Image"} &amp; Open lens.google.com ($0)</span>
              </button>
            </div>

            {clipboardNotice && (
              <div className="mt-2 flex items-center gap-2 rounded-lg border border-emerald-400/35 bg-emerald-500/12 px-2.5 py-1.5 text-[11px] text-emerald-200">
                <ClipboardCheck className="h-3.5 w-3.5 shrink-0 text-emerald-300" />
                <span>{clipboardNotice}</span>
              </div>
            )}
          </div>

          {/* Right: Structured Google Lens Results */}
          <div className="flex flex-col lg:col-span-7 min-h-0 overflow-hidden bg-zinc-950/60">
            <div className="flex items-center justify-between border-b border-white/10 px-4 py-2.5 text-[10px] font-mono text-zinc-400">
              <span>
                {response && !response.needs_configuration
                  ? `${response.engine_used === "google_lens_serpapi" ? "GOOGLE LENS (SERPAPI)" : "GOOGLE CLOUD VISION"} · ${(response.duration_ms / 1000).toFixed(1)}s · ${displayedSamples.length} RESULT${displayedSamples.length === 1 ? "" : "S"}`
                  : "GOOGLE LENS RESULTS"}
              </span>
              {investigationId && displayedSamples.length > 0 && (
                <span className="text-emerald-300/90">
                  Click &quot;Confirm Match&quot; to anchor the next cycle
                </span>
              )}
            </div>

            <div className="flex-1 overflow-y-auto p-4 space-y-4">
              {error && (
                <div className="rounded-xl border border-red-500/40 bg-red-500/10 p-3 text-xs text-red-200">
                  {error}
                </div>
              )}

              {/* Needs API Key configuration helper (with inline save + instant $0 alternative) */}
              {response?.needs_configuration && (
                <div className="rounded-2xl border border-sky-400/30 bg-sky-500/[0.06] p-4 space-y-3">
                  <div className="flex items-center gap-2 text-xs font-semibold text-sky-200">
                    <KeyRound className="h-4 w-4 text-sky-300 shrink-0" />
                    <span>Connect Exact Google Lens In-App (Free Tier)</span>
                  </div>
                  <p className="text-[11px] leading-relaxed text-zinc-300">
                    {response.message}
                  </p>
                  <div className="flex flex-wrap items-center gap-2 text-[11px]">
                    <a
                      href="https://serpapi.com/users/sign_up"
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 rounded-lg border border-sky-400/40 bg-sky-500/15 px-2.5 py-1 font-mono text-[10px] text-sky-200 hover:bg-sky-500/25"
                    >
                      <span>Get Free SerpApi Key (250/mo)</span>
                      <ExternalLink className="h-3 w-3" />
                    </a>
                    <span className="text-zinc-500">or use the $0 browser button on the left.</span>
                  </div>
                  <div className="flex gap-2">
                    <input
                      type="password"
                      value={quickKeyInput}
                      onChange={(e) => setQuickKeyInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && quickKeyInput.trim()) {
                          e.preventDefault();
                          const k = quickKeyInput.trim();
                          onSaveSerpapiKey(k);
                          setQuickKeyInput("");
                          void executeLensSearch(k);
                        }
                      }}
                      placeholder="Paste your SerpApi key here to search immediately..."
                      className="flex-1 min-w-0 rounded-lg border border-white/15 bg-black/65 px-3 py-1.5 font-mono text-[11px] text-zinc-100 placeholder:text-zinc-500 focus:border-sky-400/55 focus:outline-none"
                    />
                    <button
                      type="button"
                      disabled={!quickKeyInput.trim() || loading}
                      onClick={() => {
                        const k = quickKeyInput.trim();
                        if (!k) return;
                        onSaveSerpapiKey(k);
                        setQuickKeyInput("");
                        void executeLensSearch(k);
                      }}
                      className="rounded-lg bg-sky-400 px-3 py-1.5 text-xs font-semibold text-zinc-950 hover:bg-sky-300 disabled:opacity-50 cursor-pointer shrink-0"
                    >
                      Save &amp; Search
                    </button>
                  </div>
                </div>
              )}

              {/* Knowledge Graph Entity Cards */}
              {knowledgeGraph.length > 0 && (
                <div className="space-y-2">
                  <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-sky-300">
                    <Sparkles className="h-3 w-3" />
                    <span>Google Knowledge Graph</span>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    {knowledgeGraph.map((kg, idx) => (
                      <div
                        key={`${kg.title}-${idx}`}
                        className="flex items-center gap-2.5 rounded-xl border border-sky-400/25 bg-sky-500/[0.06] p-2.5"
                      >
                        {kg.thumbnail && (
                          <img
                            src={kg.thumbnail}
                            alt={kg.title}
                            className="h-11 w-11 rounded-lg object-cover border border-white/10 shrink-0"
                          />
                        )}
                        <div className="min-w-0 flex-1">
                          <div className="text-xs font-semibold text-white truncate">{kg.title}</div>
                          {kg.subtitle && (
                            <div className="text-[10px] text-zinc-400 truncate">{kg.subtitle}</div>
                          )}
                        </div>
                        {kg.link && (
                          <a
                            href={kg.link}
                            target="_blank"
                            rel="noreferrer"
                            className="rounded-lg border border-white/10 bg-white/[0.04] p-1.5 text-zinc-300 hover:bg-white/12 hover:text-white shrink-0"
                            title="Open Google Knowledge Graph source"
                          >
                            <ExternalLink className="h-3.5 w-3.5" />
                          </a>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Exact Matches Section */}
              {exactSamples.length > 0 && (
                <div className="space-y-2">
                  <div className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-wider text-emerald-300">
                    <span className="h-2 w-2 rounded-full bg-emerald-400" />
                    <span>Exact Matches ({exactSamples.length})</span>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                    {exactSamples.map((sample) => (
                      <LensResultCard
                        key={sample.id}
                        sample={sample}
                        canConfirm={Boolean(investigationId)}
                        onDecide={onDecideReverseSample}
                      />
                    ))}
                  </div>
                </div>
              )}

              {/* Visual Matches Section */}
              {visualSamples.length > 0 && (
                <div className="space-y-2">
                  <div className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-wider text-zinc-300">
                    <span>Visual Matches ({visualSamples.length})</span>
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                    {visualSamples.map((sample) => (
                      <LensResultCard
                        key={sample.id}
                        sample={sample}
                        canConfirm={Boolean(investigationId)}
                        onDecide={onDecideReverseSample}
                      />
                    ))}
                  </div>
                </div>
              )}

              {/* Empty / Initial State */}
              {!loading &&
                !error &&
                !response?.needs_configuration &&
                displayedSamples.length === 0 &&
                knowledgeGraph.length === 0 && (
                  <div className="flex h-full min-h-[260px] flex-col items-center justify-center text-center px-6">
                    <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-white/10 bg-white/[0.03] text-sky-300 mb-3">
                      <ScanSearch className="h-6 w-6" />
                    </div>
                    <div className="text-xs font-semibold text-zinc-100">
                      {response?.message || "Ready for On-Demand Google Lens Search"}
                    </div>
                    <p className="mt-1.5 max-w-sm text-[11px] leading-relaxed text-zinc-400">
                      Frame a building, storefront sign, monument, or leave the full image selected, then click{" "}
                      <strong className="text-zinc-200">Run Google Lens Search</strong> (or{" "}
                      <strong className="text-zinc-200">Copy &amp; Open lens.google.com</strong> for $0 keyless search).
                    </p>
                  </div>
                )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function LensResultCard({
  sample,
  canConfirm,
  onDecide,
}: {
  sample: ReverseImageSample;
  canConfirm: boolean;
  onDecide: (sampleId: string, decision: "pending" | "confirmed" | "rejected") => void;
}) {
  const imgSrc = resolveApiUrl(sample.proxy_url || sample.image_url);
  const isConf = sample.user_decision === "confirmed";
  const isRej = sample.user_decision === "rejected";
  const isExact = sample.match_type === "exact_match";

  return (
    <div
      className={`flex flex-col rounded-xl border p-2 transition-all ${
        isConf
          ? "border-emerald-400/60 bg-emerald-500/12"
          : isRej
            ? "border-white/5 bg-black/40 opacity-45"
            : isExact
              ? "border-emerald-400/25 bg-white/[0.03]"
              : "border-white/10 bg-white/[0.025]"
      }`}
    >
      <div className="relative h-28 w-full overflow-hidden rounded-lg bg-black">
        <img
          src={imgSrc}
          alt={sample.title}
          loading="lazy"
          className="h-full w-full object-cover"
          onError={(e) => {
            (e.currentTarget as HTMLImageElement).style.display = "none";
          }}
        />
        <span
          className={`absolute left-1.5 top-1.5 rounded px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase ${
            isExact
              ? "bg-emerald-500/90 text-black"
              : "bg-black/85 text-zinc-200 border border-white/15"
          }`}
        >
          {isExact ? "Exact" : "Visual"}
        </span>
        {sample.page_url && (
          <a
            href={sample.page_url}
            target="_blank"
            rel="noreferrer"
            className="absolute right-1.5 top-1.5 rounded-md bg-black/80 p-1 text-zinc-200 hover:bg-black hover:text-white border border-white/15"
            title="Open source page in new tab"
          >
            <ExternalLink className="h-3 w-3" />
          </a>
        )}
      </div>

      <div className="mt-2 flex-1 min-w-0">
        <a
          href={sample.page_url || "#"}
          target="_blank"
          rel="noreferrer"
          className="block text-[11px] font-medium text-zinc-100 hover:text-sky-300 line-clamp-2 leading-snug"
          title={sample.title}
        >
          {sample.title}
        </a>
        {(sample.source_domain || sample.snippet) && (
          <div className="mt-0.5 font-mono text-[9px] text-zinc-400 truncate">
            {sample.snippet || sample.source_domain}
          </div>
        )}
      </div>

      {canConfirm && (
        <div className="mt-2 grid grid-cols-2 gap-1.5">
          <button
            type="button"
            onClick={() => onDecide(sample.id, isConf ? "pending" : "confirmed")}
            className={`flex items-center justify-center gap-1 rounded-lg border py-1 font-mono text-[10px] transition-colors cursor-pointer ${
              isConf
                ? "border-emerald-400/65 bg-emerald-500/25 text-emerald-200 font-semibold"
                : "border-white/15 bg-white/[0.05] text-zinc-200 hover:bg-emerald-500/15 hover:border-emerald-400/40"
            }`}
            title="Confirm this exact location so the next cycle targets it"
          >
            <Check className="h-3 w-3" />
            <span>{isConf ? "Confirmed" : "Confirm Match"}</span>
          </button>
          <button
            type="button"
            onClick={() => onDecide(sample.id, isRej ? "pending" : "rejected")}
            className={`flex items-center justify-center gap-1 rounded-lg border py-1 font-mono text-[10px] transition-colors cursor-pointer ${
              isRej
                ? "border-white/25 bg-white/15 text-zinc-200"
                : "border-white/10 bg-black/50 text-zinc-400 hover:text-zinc-200"
            }`}
          >
            <X className="h-3 w-3" />
            <span>Ignore</span>
          </button>
        </div>
      )}
    </div>
  );
}
