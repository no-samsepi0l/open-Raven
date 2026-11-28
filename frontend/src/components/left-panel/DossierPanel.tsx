import { FileImage, RefreshCw, UploadCloud } from "lucide-react";
import { useCallback, useRef, useState } from "react";
import type { ExifMetadata, InvestigationStatus, VisualClue } from "../../types/geoint";
import { ExifDrawer } from "./ExifDrawer";
import { ImageViewer } from "./ImageViewer";

interface DossierPanelProps {
  imageUrl: string | null;
  filename: string | null;
  status: InvestigationStatus;
  exif: ExifMetadata | null;
  clues: VisualClue[];
  selectedClueId: string | null;
  onSelectClue: (id: string | null) => void;
  onUploadFile: (file: File) => void;
}

export function DossierPanel({
  imageUrl,
  filename,
  status,
  exif,
  clues,
  selectedClueId,
  onSelectClue,
  onUploadFile,
}: DossierPanelProps) {
  const [dragActive, setDragActive] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFiles = useCallback(
    (files: FileList | null) => {
      if (!files || files.length === 0) return;
      const file = files[0];
      if (!file.type.startsWith("image/")) return;
      onUploadFile(file);
    },
    [onUploadFile]
  );

  const isScanning = status === "running" || status === "queued";

  return (
    <aside className="flex h-full flex-col border-r border-white/[0.08] bg-zinc-950/65 backdrop-blur-2xl">
      <div className="flex items-center justify-between border-b border-white/[0.08] px-3 py-2">
        <div className="flex items-center gap-2 min-w-0">
          <FileImage className="h-3.5 w-3.5 text-zinc-300 shrink-0" />
          <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-200 truncate">
            {filename ? filename : "Dossier Cible"}
          </span>
        </div>

        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          className="hidden"
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = "";
          }}
        />
        {imageUrl && (
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            className="flex items-center gap-1 rounded-md border border-white/12 bg-white/[0.04] px-2 py-0.5 text-[10px] text-zinc-300 hover:border-white/30 hover:text-white transition-colors cursor-pointer shrink-0"
          >
            <RefreshCw className="h-3 w-3" />
            <span>Nouvelle</span>
          </button>
        )}
      </div>

      {!imageUrl ? (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            handleFiles(e.dataTransfer.files);
          }}
          onClick={() => inputRef.current?.click()}
          className={`m-3 flex flex-1 flex-col items-center justify-center rounded-2xl border border-dashed p-6 text-center transition-all cursor-pointer ${
            dragActive
              ? "border-white/60 bg-white/10"
              : "border-white/14 bg-white/[0.02] hover:border-white/35 hover:bg-white/[0.05]"
          }`}
        >
          <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-full border border-white/15 bg-white/[0.05]">
            <UploadCloud className="h-5 w-5 text-zinc-200" />
          </div>
          <p className="text-xs font-medium text-zinc-100">Dépose une photo à géolocaliser</p>
          <p className="mt-1 text-[11px] text-zinc-500">ou clique pour importer</p>
        </div>
      ) : (
        <ImageViewer
          imageUrl={imageUrl}
          clues={clues}
          selectedClueId={selectedClueId}
          onSelectClue={onSelectClue}
          isScanning={isScanning}
        />
      )}

      {selectedClueId && (() => {
        const active = clues.find((c) => c.id === selectedClueId);
        if (!active) return null;
        return (
          <div className="border-t border-white/12 bg-white/[0.04] px-3 py-2 text-[11px]">
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold text-white truncate">{active.label}</span>
              <span className="font-mono text-[10px] text-zinc-300">
                {Math.round(active.confidence * 100)}%
              </span>
            </div>
            <p className="mt-0.5 text-zinc-400 leading-snug">{active.geo_implication}</p>
            {active.ocr_text && (
              <div className="mt-1 font-mono text-[10px] text-zinc-200">OCR : &quot;{active.ocr_text}&quot;</div>
            )}
          </div>
        );
      })()}

      <ExifDrawer exif={exif} />
    </aside>
  );
}
