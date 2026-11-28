import { Eye, EyeOff, Maximize2, Move, ZoomIn, ZoomOut } from "lucide-react";
import { useCallback, useMemo, useRef, useState } from "react";
import type { VisualClue } from "../../types/geoint";

interface ImageViewerProps {
  imageUrl: string;
  clues: VisualClue[];
  selectedClueId: string | null;
  onSelectClue: (clueId: string | null) => void;
  isScanning: boolean;
}

export function ImageViewer({
  imageUrl,
  clues,
  selectedClueId,
  onSelectClue,
  isScanning,
}: ImageViewerProps) {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [showBoxes, setShowBoxes] = useState(true);
  const [hoveredClueId, setHoveredClueId] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const dragStartRef = useRef({ x: 0, y: 0, panX: 0, panY: 0 });

  const indexByClueId = useMemo(() => {
    const m = new Map<string, number>();
    clues.forEach((c, idx) => m.set(c.id, idx + 1));
    return m;
  }, [clues]);

  const boxedClues = useMemo(() => clues.filter((c) => c.bbox !== null), [clues]);

  const resetView = useCallback(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, []);

  const handleWheel = useCallback((e: React.WheelEvent) => {
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.18 : -0.18;
    setZoom((z) => {
      const next = Math.min(6, Math.max(0.85, Number((z + delta).toFixed(2))));
      if (next <= 1) setPan({ x: 0, y: 0 });
      return next;
    });
  }, []);

  const handleMouseDown = (e: React.MouseEvent) => {
    if (e.button !== 0) return;
    setDragging(true);
    dragStartRef.current = { x: e.clientX, y: e.clientY, panX: pan.x, panY: pan.y };
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!dragging) return;
    setPan({
      x: dragStartRef.current.panX + (e.clientX - dragStartRef.current.x),
      y: dragStartRef.current.panY + (e.clientY - dragStartRef.current.y),
    });
  };

  const stopDrag = () => setDragging(false);

  return (
    <div className="flex flex-col flex-1 min-h-0">
      <div className="flex items-center justify-between border-b border-white/[0.07] bg-black/40 px-2.5 py-1.5">
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.85, Number((z - 0.25).toFixed(2))))}
            className="rounded p-1 text-zinc-400 hover:bg-white/10 hover:text-zinc-100 cursor-pointer"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <span className="font-mono text-[10px] text-zinc-400 w-10 text-center">
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(6, Number((z + 0.25).toFixed(2))))}
            className="rounded p-1 text-zinc-400 hover:bg-white/10 hover:text-zinc-100 cursor-pointer"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={resetView}
            className="rounded p-1 text-zinc-400 hover:bg-white/10 hover:text-zinc-100 cursor-pointer"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
        </div>

        <button
          type="button"
          onClick={() => setShowBoxes((v) => !v)}
          className={`flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-[10px] font-mono transition-colors cursor-pointer ${
            showBoxes
              ? "border-white/30 bg-white/12 text-zinc-100"
              : "border-white/8 bg-white/[0.03] text-zinc-500 hover:text-zinc-300"
          }`}
          title="Afficher ou masquer les cadres d'indices sur la photo"
        >
          {showBoxes ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
          <span>Indices ({clues.length})</span>
        </button>
      </div>

      <div
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={stopDrag}
        onMouseLeave={stopDrag}
        className={`relative flex-1 min-h-0 overflow-hidden bg-black/60 flex items-center justify-center select-none ${
          dragging ? "cursor-grabbing" : "cursor-grab"
        }`}
      >
        <div
          style={{
            transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
            transformOrigin: "center center",
          }}
          className="relative inline-flex max-h-full max-w-full items-center justify-center transition-transform duration-75"
        >
          <img
            src={imageUrl}
            alt="Image cible"
            draggable={false}
            className="block max-h-[calc(100vh-380px)] max-w-full w-auto h-auto object-contain rounded-sm"
          />

          {isScanning && (
            <div className="pointer-events-none absolute inset-0 overflow-hidden">
              <div className="raven-scan-overlay h-1/3 w-full" />
            </div>
          )}

          {showBoxes && boxedClues.length > 0 && (
            <svg
              viewBox="0 0 1000 1000"
              preserveAspectRatio="none"
              className="absolute inset-0 h-full w-full pointer-events-none"
            >
              {boxedClues.map((clue) => {
                const b = clue.bbox!;
                const isSelected = clue.id === selectedClueId;
                const isHovered = clue.id === hoveredClueId;
                const active = isSelected || isHovered;
                const dimmed = selectedClueId !== null && !active;
                const w = b.xmax - b.xmin;
                const h = b.ymax - b.ymin;

                return (
                  <g
                    key={clue.id}
                    className="pointer-events-auto cursor-pointer"
                    onMouseEnter={() => setHoveredClueId(clue.id)}
                    onMouseLeave={() => setHoveredClueId((prev) => (prev === clue.id ? null : prev))}
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelectClue(isSelected ? null : clue.id);
                    }}
                  >
                    <rect
                      x={b.xmin}
                      y={b.ymin}
                      width={w}
                      height={h}
                      fill={
                        active
                          ? "rgba(255, 255, 255, 0.16)"
                          : dimmed
                            ? "rgba(255, 255, 255, 0.01)"
                            : "rgba(255, 255, 255, 0.035)"
                      }
                      stroke={
                        active
                          ? "#ffffff"
                          : dimmed
                            ? "rgba(212, 212, 216, 0.28)"
                            : "rgba(228, 228, 231, 0.68)"
                      }
                      strokeWidth={active ? 2.4 : 1.2}
                      vectorEffect="non-scaling-stroke"
                    />
                  </g>
                );
              })}
            </svg>
          )}

          {showBoxes &&
            boxedClues.map((clue) => {
              const b = clue.bbox!;
              const num = indexByClueId.get(clue.id) ?? 0;
              const isSelected = clue.id === selectedClueId;
              const isHovered = clue.id === hoveredClueId;
              const expanded = isSelected || isHovered || boxedClues.length <= 6;
              const topPct = b.ymin / 10;
              const leftPct = b.xmin / 10;

              return (
                <button
                  key={`${clue.id}-tag`}
                  type="button"
                  onMouseEnter={() => setHoveredClueId(clue.id)}
                  onMouseLeave={() => setHoveredClueId((prev) => (prev === clue.id ? null : prev))}
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelectClue(isSelected ? null : clue.id);
                  }}
                  style={{
                    top: `${Math.max(1.2, topPct)}%`,
                    left: `${Math.min(expanded ? 74 : 94, Math.max(0.5, leftPct))}%`,
                  }}
                  className={`absolute -translate-y-full rounded font-mono leading-tight whitespace-nowrap shadow-md transition-all cursor-pointer ${
                    isSelected
                      ? "z-30 bg-white px-1.5 py-0.5 text-[9px] text-black font-semibold scale-105"
                      : isHovered
                        ? "z-30 bg-zinc-900/95 px-1.5 py-0.5 text-[9px] text-white border border-white/50"
                        : expanded
                          ? "z-20 bg-black/85 px-1.5 py-0.5 text-[9px] text-zinc-200 border border-white/25 hover:bg-white/15"
                          : "z-20 bg-black/85 px-1 py-0.2 text-[8px] text-zinc-200 border border-white/30 hover:border-white"
                  }`}
                >
                  {expanded
                    ? `#${num} ${clue.label.slice(0, 22)} · ${Math.round(clue.confidence * 100)}%`
                    : `${num}`}
                </button>
              );
            })}
        </div>

        <div className="pointer-events-none absolute bottom-2 left-2 flex items-center gap-1 rounded bg-black/70 px-1.5 py-0.5 font-mono text-[9px] text-zinc-500">
          <Move className="h-2.5 w-2.5" />
          <span>Molette zoom · Survoler ou cliquer un indice</span>
        </div>
      </div>
    </div>
  );
}
