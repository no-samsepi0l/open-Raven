import {
  ChevronDown,
  ChevronUp,
  Crosshair,
  FileImage,
  ImagePlus,
  Layers,
  MapPin,
  RefreshCw,
  UploadCloud,
  X,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import type {
  AdditionalPhotoItem,
  ClueCategory,
  ExifMetadata,
  InvestigationStatus,
  PhotoProximityRelation,
  VisualClue,
} from "../../types/geoint";
import { ExifDrawer } from "./ExifDrawer";
import { ImageViewer } from "./ImageViewer";

interface DossierPanelProps {
  imageUrl: string | null;
  filename: string | null;
  additionalPhotos: AdditionalPhotoItem[];
  status: InvestigationStatus;
  exif: ExifMetadata | null;
  clues: VisualClue[];
  selectedClueId: string | null;
  onSelectClue: (id: string | null) => void;
  onUploadFiles: (files: File[], defaultProximity: PhotoProximityRelation) => void;
  onAddAdditionalPhoto: (file: File, proximity: PhotoProximityRelation) => void;
  onUpdateAdditionalPhotoProximity: (photoId: string, proximity: PhotoProximityRelation) => void;
  onRemoveAdditionalPhoto: (photoId: string) => void;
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
  additionalPhotos,
  status,
  exif,
  clues,
  selectedClueId,
  onSelectClue,
  onUploadFiles,
  onAddAdditionalPhoto,
  onUpdateAdditionalPhotoProximity,
  onRemoveAdditionalPhoto,
}: DossierPanelProps) {
  const [dragActive, setDragActive] = useState(false);
  const [cluesOpen, setCluesOpen] = useState(true);
  const [defaultProximity, setDefaultProximity] = useState<PhotoProximityRelation>("exact_spot");
  const [activePhotoId, setActivePhotoId] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const extraInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (activePhotoId && !additionalPhotos.some((p) => p.id === activePhotoId)) {
      setActivePhotoId(null);
    }
  }, [activePhotoId, additionalPhotos]);

  const handleFiles = useCallback(
    (files: FileList | null) => {
      if (!files || files.length === 0) return;
      const images = Array.from(files)
        .filter((f) => f.type.startsWith("image/"))
        .slice(0, 5);
      if (images.length === 0) return;
      setActivePhotoId(null);
      onUploadFiles(images, defaultProximity);
    },
    [defaultProximity, onUploadFiles]
  );

  const handleExtraFiles = useCallback(
    (files: FileList | null) => {
      if (!files || files.length === 0) return;
      const images = Array.from(files)
        .filter((f) => f.type.startsWith("image/"))
        .slice(0, Math.max(0, 4 - additionalPhotos.length));
      for (const file of images) {
        onAddAdditionalPhoto(file, defaultProximity);
      }
    },
    [additionalPhotos.length, defaultProximity, onAddAdditionalPhoto]
  );

  const isScanning = status === "running" || status === "queued";
  const activeClue = selectedClueId ? clues.find((c) => c.id === selectedClueId) ?? null : null;
  const activeExtra = activePhotoId
    ? additionalPhotos.find((p) => p.id === activePhotoId) ?? null
    : null;
  const viewerImageUrl = activeExtra ? activeExtra.image_url : imageUrl;
  const viewerClues = activeExtra ? [] : clues;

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
          multiple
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
          <p className="text-xs font-medium text-zinc-100">
            Dépose une photo ou une pile (jusqu&apos;à 5)
          </p>
          <p className="mt-1 text-[11px] text-zinc-500">
            ou clique pour importer une ou plusieurs images
          </p>
        </div>
      ) : (
        <>
          <ImageViewer
            imageUrl={viewerImageUrl!}
            clues={viewerClues}
            selectedClueId={activeExtra ? null : selectedClueId}
            onSelectClue={onSelectClue}
            isScanning={isScanning}
          />

          {/* Section Photos supplémentaires (Même endroit pile <= 30 m OU Zone < 500 m) */}
          <div className="border-t border-white/[0.08] bg-black/40 px-2.5 py-2 space-y-1.5">
            <input
              ref={extraInputRef}
              type="file"
              multiple
              accept="image/jpeg,image/png,image/webp"
              className="hidden"
              onChange={(e) => {
                handleExtraFiles(e.target.files);
                e.target.value = "";
              }}
            />

            <div className="flex items-center justify-between gap-1.5">
              <div className="flex items-center gap-1.5 min-w-0">
                <ImagePlus className="h-3 w-3 text-zinc-300 shrink-0" />
                <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-300 truncate">
                  Multi-photos ({1 + additionalPhotos.length}/5)
                </span>
              </div>

              {!isScanning && additionalPhotos.length < 4 && (
                <div className="flex items-center gap-1 shrink-0">
                  <div className="flex rounded-md border border-white/12 bg-black/50 p-0.5 text-[9px] font-mono">
                    <button
                      type="button"
                      onClick={() => setDefaultProximity("exact_spot")}
                      title="La prochaine photo ajoutée est prise au même endroit pile (<= 30 m)"
                      className={`rounded px-1.5 py-0.5 transition-colors cursor-pointer ${
                        defaultProximity === "exact_spot"
                          ? "bg-emerald-500/25 text-emerald-200"
                          : "text-zinc-500 hover:text-zinc-300"
                      }`}
                    >
                      Même lieu
                    </button>
                    <button
                      type="button"
                      onClick={() => setDefaultProximity("within_500m")}
                      title="La prochaine photo ajoutée est prise à moins de 500 m"
                      className={`rounded px-1.5 py-0.5 transition-colors cursor-pointer ${
                        defaultProximity === "within_500m"
                          ? "bg-white/18 text-white"
                          : "text-zinc-500 hover:text-zinc-300"
                      }`}
                    >
                      &lt; 500 m
                    </button>
                  </div>
                  <button
                    type="button"
                    onClick={() => extraInputRef.current?.click()}
                    className="flex items-center gap-1 rounded-md border border-white/18 bg-white/[0.08] px-2 py-0.5 text-[10px] font-medium text-zinc-100 hover:bg-white/16 transition-colors cursor-pointer"
                  >
                    <span>+ Photo</span>
                  </button>
                </div>
              )}
            </div>

            {additionalPhotos.length > 0 && (
              <div className="space-y-1">
                {/* Sélecteur rapide Photo #1 (Principale) */}
                <div className="flex items-center gap-1 overflow-x-auto pb-0.5">
                  <button
                    type="button"
                    onClick={() => setActivePhotoId(null)}
                    className={`flex items-center gap-1.5 rounded-md border px-1.5 py-1 text-[10px] font-mono transition-colors cursor-pointer shrink-0 ${
                      activePhotoId === null
                        ? "border-white/45 bg-white/15 text-white"
                        : "border-white/10 bg-white/[0.03] text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    <img
                      src={imageUrl}
                      alt="Principale"
                      className="h-5 w-7 rounded object-cover border border-white/10"
                    />
                    <span>#1 Principale</span>
                  </button>

                  {additionalPhotos.map((extra, idx) => {
                    const isSelected = activePhotoId === extra.id;
                    return (
                      <button
                        key={extra.id}
                        type="button"
                        onClick={() => setActivePhotoId(extra.id)}
                        className={`flex items-center gap-1.5 rounded-md border px-1.5 py-1 text-[10px] font-mono transition-colors cursor-pointer shrink-0 ${
                          isSelected
                            ? "border-emerald-400/50 bg-emerald-500/15 text-white"
                            : "border-white/10 bg-white/[0.03] text-zinc-400 hover:text-zinc-200"
                        }`}
                      >
                        <img
                          src={extra.image_url}
                          alt={extra.filename}
                          className="h-5 w-7 rounded object-cover border border-white/10"
                        />
                        <span>#{idx + 2}</span>
                      </button>
                    );
                  })}
                </div>

                {/* Contrôle de proximité individuel pour chaque photo supplémentaire */}
                <div className="space-y-1 max-h-28 overflow-y-auto pr-0.5">
                  {additionalPhotos.map((extra, idx) => (
                    <div
                      key={extra.id}
                      className="flex items-center justify-between gap-1.5 rounded-lg border border-white/10 bg-white/[0.03] px-2 py-1 text-[10px]"
                    >
                      <button
                        type="button"
                        onClick={() => setActivePhotoId(extra.id)}
                        className="flex items-center gap-1.5 min-w-0 text-left cursor-pointer"
                      >
                        <span className="font-mono text-zinc-400 shrink-0">#{idx + 2}</span>
                        <span className="truncate text-zinc-200">{extra.filename}</span>
                      </button>

                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          disabled={isScanning}
                          onClick={() => onUpdateAdditionalPhotoProximity(extra.id, "exact_spot")}
                          title="Même endroit pile (<= 30 m)"
                          className={`flex items-center gap-0.5 rounded px-1.5 py-0.5 font-mono text-[9px] border transition-colors cursor-pointer disabled:opacity-50 ${
                            extra.proximity === "exact_spot"
                              ? "border-emerald-400/50 bg-emerald-500/20 text-emerald-200"
                              : "border-white/10 bg-transparent text-zinc-500 hover:text-zinc-300"
                          }`}
                        >
                          <Crosshair className="h-2.5 w-2.5" />
                          <span>Même pile</span>
                        </button>
                        <button
                          type="button"
                          disabled={isScanning}
                          onClick={() => onUpdateAdditionalPhotoProximity(extra.id, "within_500m")}
                          title="Prise dans un rayon de moins de 500 m"
                          className={`flex items-center gap-0.5 rounded px-1.5 py-0.5 font-mono text-[9px] border transition-colors cursor-pointer disabled:opacity-50 ${
                            extra.proximity === "within_500m"
                              ? "border-white/35 bg-white/15 text-white"
                              : "border-white/10 bg-transparent text-zinc-500 hover:text-zinc-300"
                          }`}
                        >
                          <MapPin className="h-2.5 w-2.5" />
                          <span>&lt; 500 m</span>
                        </button>
                        {!isScanning && (
                          <button
                            type="button"
                            onClick={() => onRemoveAdditionalPhoto(extra.id)}
                            title="Retirer cette photo"
                            className="rounded p-0.5 text-zinc-500 hover:bg-white/10 hover:text-zinc-200 cursor-pointer"
                          >
                            <X className="h-3 w-3" />
                          </button>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </>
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
