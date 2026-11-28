import { ChevronDown, ChevronUp, FileImage, Layers, RefreshCw, UploadCloud } from "lucide-react";
import { useCallback, useRef, useState } from "react";
import type { ClueCategory, ExifMetadata, InvestigationStatus, VisualClue } from "../../types/geoint";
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

const CATEGORY_LABELS: Record<ClueCategory, string> = {
  business_sign: "Enseigne",
  road_sign: "Signalisation",
  road_marking: "Marquage sol",
  drainage_curb: "Voirie / Égout",
  architecture: "Architecture",
  building_fixture: "Menuiserie / CVC",
  reflection_interior: "Reflet / Vitrine",
  utility_pole: "Poteau / Câbles",
  street_furniture: "Mobilier urbain",
  bollard: "Bollard",
  vehicle: "Véhicule",
  license_plate: "Plaque",
  vegetation: "Végétation",
  soil_geology: "Sol / Roche",
  topography: "Topographie",
  sun_shadow: "Lumière / Ombre",
  language_script: "Écriture",
  transit: "Transport",
  landmark: "Repère",
  atmosphere_camera: "Atmosphère / Cam",
  other: "Indice",
};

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
  const [cluesOpen, setCluesOpen] = useState(true);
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
  const activeClue = selectedClueId ? clues.find((c) => c.id === selectedClueId) ?? null : null;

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

      {activeClue && (
        <div className="border-t border-white/15 bg-white/[0.06] px-3 py-2 text-[11px]">
          <div className="flex items-center justify-between gap-2">
            <span className="font-semibold text-white truncate">{activeClue.label}</span>
            <span className="font-mono text-[10px] text-zinc-300 shrink-0">
              {CATEGORY_LABELS[activeClue.category] ?? activeClue.category} · {Math.round(activeClue.confidence * 100)}%
            </span>
          </div>
          <p className="mt-0.5 text-zinc-300 leading-snug">{activeClue.geo_implication}</p>
          {activeClue.ocr_text && (
            <div className="mt-1 rounded bg-black/50 px-1.5 py-0.5 font-mono text-[10px] text-zinc-100">
              OCR : &quot;{activeClue.ocr_text}&quot;
            </div>
          )}
        </div>
      )}

      {clues.length > 0 && (
        <div className="flex flex-col border-t border-white/[0.08] bg-black/35">
          <button
            type="button"
            onClick={() => setCluesOpen((v) => !v)}
            className="flex items-center justify-between px-3 py-1.5 text-left hover:bg-white/[0.04] transition-colors cursor-pointer"
          >
            <div className="flex items-center gap-1.5">
              <Layers className="h-3.5 w-3.5 text-zinc-300" />
              <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-200">
                Inventaire Forensique
              </span>
              <span className="rounded-full border border-white/15 bg-white/[0.07] px-1.5 py-0.2 font-mono text-[10px] text-zinc-200">
                {clues.length}
              </span>
            </div>
            {cluesOpen ? (
              <ChevronDown className="h-3.5 w-3.5 text-zinc-400" />
            ) : (
              <ChevronUp className="h-3.5 w-3.5 text-zinc-400" />
            )}
          </button>

          {cluesOpen && (
            <div className="max-h-52 overflow-y-auto divide-y divide-white/[0.05] px-1.5 pb-1.5">
              {clues.map((clue, idx) => {
                const isSel = clue.id === selectedClueId;
                return (
                  <button
                    key={clue.id}
                    type="button"
                    onClick={() => onSelectClue(isSel ? null : clue.id)}
                    className={`w-full rounded-lg px-2 py-1.5 text-left transition-colors cursor-pointer ${
                      isSel ? "bg-white/14 text-white" : "hover:bg-white/[0.05] text-zinc-300"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1.5">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span className="font-mono text-[10px] text-zinc-400 shrink-0">#{idx + 1}</span>
                        <span className="text-[11px] font-medium truncate">{clue.label}</span>
                      </div>
                      <span className="font-mono text-[9px] text-zinc-400 shrink-0">
                        {CATEGORY_LABELS[clue.category] ?? clue.category} · {Math.round(clue.confidence * 100)}%
                      </span>
                    </div>
                    {clue.ocr_text && (
                      <div className="mt-0.5 truncate font-mono text-[10px] text-zinc-200">
                        OCR: {clue.ocr_text}
                      </div>
                    )}
                    <div className="mt-0.5 line-clamp-1 text-[10px] text-zinc-500">
                      {clue.geo_implication}
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      )}

      <ExifDrawer exif={exif} />
    </aside>
  );
}
