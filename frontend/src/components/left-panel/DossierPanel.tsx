import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Crop,
  Crosshair,
  FileImage,
  Film,
  Globe2,
  ImagePlus,
  Layers,
  MapPin,
  RefreshCw,
  ScanSearch,
  UploadCloud,
  X,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import type {
  AdditionalPhotoItem,
  CausalSceneReconstruction,
  ClueCategory,
  ClueConvergenceZone,
  ExifMetadata,
  InvestigationStatus,
  NeuralGeoCluster,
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
  causalScene: CausalSceneReconstruction | null;
  neuralGeoClusters: NeuralGeoCluster[];
  convergenceSummary?: ClueConvergenceZone | null;
  selectedClueId: string | null;
  onSelectClue: (id: string | null) => void;
  onUploadFiles: (files: File[], defaultProximity: PhotoProximityRelation) => void;
  onAddAdditionalPhoto: (file: File, proximity: PhotoProximityRelation) => void;
  onUpdateAdditionalPhotoProximity: (photoId: string, proximity: PhotoProximityRelation) => void;
  onRemoveAdditionalPhoto: (photoId: string) => void;
  onRecropPrimary?: () => void;
  onOpenGoogleLens?: (target: { imageUrl: string; filename: string | null; isPrimary: boolean }) => void;
}

function formatPlatformLabel(raw: string): string {
  if (!raw || raw === "unknown") return "Unknown Platform";
  return raw
    .split("_")
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

const CATEGORY_LABELS: Record<ClueCategory, string> = {
  business_sign: "Storefront Sign",
  road_sign: "Road Sign",
  road_marking: "Road Marking",
  drainage_curb: "Drainage / Curb",
  architecture: "Architecture",
  building_fixture: "Fixtures / HVAC",
  reflection_interior: "Reflection / Window",
  utility_pole: "Utility Pole / Wires",
  street_furniture: "Street Furniture",
  bollard: "Bollard",
  vehicle: "Vehicle",
  license_plate: "License Plate",
  vegetation: "Vegetation",
  soil_geology: "Soil / Rock",
  topography: "Topography",
  sun_shadow: "Sun / Shadow",
  language_script: "Script / Language",
  transit: "Transit",
  landmark: "Landmark",
  atmosphere_camera: "Atmosphere / Cam",
  other: "Clue",
};

export function DossierPanel({
  imageUrl,
  filename,
  additionalPhotos,
  status,
  exif,
  clues,
  causalScene,
  neuralGeoClusters,
  convergenceSummary,
  selectedClueId,
  onSelectClue,
  onUploadFiles,
  onAddAdditionalPhoto,
  onUpdateAdditionalPhotoProximity,
  onRemoveAdditionalPhoto,
  onRecropPrimary,
  onOpenGoogleLens,
}: DossierPanelProps) {
  const [dragActive, setDragActive] = useState(false);
  const [cluesOpen, setCluesOpen] = useState(true);
  const [causalOpen, setCausalOpen] = useState(false);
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
            {filename ? filename : "Target Dossier"}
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
          <div className="flex items-center gap-1 shrink-0">
            {onOpenGoogleLens && viewerImageUrl && (
              <button
                type="button"
                onClick={() =>
                  onOpenGoogleLens({
                    imageUrl: viewerImageUrl,
                    filename: activeExtra ? activeExtra.filename : filename,
                    isPrimary: activeExtra === null,
                  })
                }
                className="flex items-center gap-1 rounded-md border border-sky-400/35 bg-sky-500/15 px-2 py-0.5 text-[10px] font-medium text-sky-200 hover:border-sky-300/60 hover:bg-sky-500/25 hover:text-white transition-colors cursor-pointer"
                title="Open on-demand Google Lens reverse image search (available at any time)"
              >
                <ScanSearch className="h-3 w-3" />
                <span>Lens</span>
              </button>
            )}
            {onRecropPrimary && status === "idle" && (
              <button
                type="button"
                onClick={onRecropPrimary}
                className="flex items-center gap-1 rounded-md border border-white/15 bg-white/[0.06] px-2 py-0.5 text-[10px] text-zinc-200 hover:border-white/35 hover:bg-white/12 hover:text-white transition-colors cursor-pointer"
                title="Re-open crop window on the full original photo"
              >
                <Crop className="h-3 w-3" />
                <span>Crop</span>
              </button>
            )}
            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              className="flex items-center gap-1 rounded-md border border-white/12 bg-white/[0.04] px-2 py-0.5 text-[10px] text-zinc-300 hover:border-white/30 hover:text-white transition-colors cursor-pointer"
            >
              <RefreshCw className="h-3 w-3" />
              <span>New</span>
            </button>
          </div>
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
          className={`group m-3 flex flex-1 flex-col items-center justify-center rounded-2xl border border-dashed p-6 text-center transition-all cursor-pointer ${
            dragActive
              ? "border-white/60 bg-white/10"
              : "border-white/14 bg-white/[0.02] hover:border-white/35 hover:bg-white/[0.05]"
          }`}
        >
          <div className="mb-4 flex h-16 w-24 items-center justify-center rounded-2xl border border-white/12 bg-black/80 px-3 shadow-[0_0_28px_rgba(255,255,255,0.06)] transition-transform duration-300 group-hover:scale-105 group-hover:border-white/25">
            <img
              src="/open-raven-mark.png"
              alt="Open-Raven"
              className="h-10 w-auto object-contain opacity-90 group-hover:opacity-100 select-none"
              draggable={false}
            />
          </div>
          <p className="text-xs font-medium text-zinc-100">
            Drop a photo or stack (up to 5)
          </p>
          <p className="mt-1 flex items-center gap-1.5 text-[11px] text-zinc-500">
            <UploadCloud className="h-3.5 w-3.5 text-zinc-400" />
            <span>or click to import one or more images</span>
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

          {/* Additional photos section (Exact spot <= 30 m OR Area < 500 m) */}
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
                  Multi-photo ({1 + additionalPhotos.length}/5)
                </span>
              </div>

              {!isScanning && additionalPhotos.length < 4 && (
                <div className="flex items-center gap-1 shrink-0">
                  <div className="flex rounded-md border border-white/12 bg-black/50 p-0.5 text-[9px] font-mono">
                    <button
                      type="button"
                      onClick={() => setDefaultProximity("exact_spot")}
                      title="Next added photo was taken at the exact same spot (<= 30 m)"
                      className={`rounded px-1.5 py-0.5 transition-colors cursor-pointer ${
                        defaultProximity === "exact_spot"
                          ? "bg-emerald-500/25 text-emerald-200"
                          : "text-zinc-500 hover:text-zinc-300"
                      }`}
                    >
                      Same spot
                    </button>
                    <button
                      type="button"
                      onClick={() => setDefaultProximity("within_500m")}
                      title="Next added photo was taken within 500 m"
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
                {/* Quick selector for Photo #1 (Primary) */}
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
                      alt="Primary"
                      className="h-5 w-7 rounded object-cover border border-white/10"
                    />
                    <span>#1 Primary</span>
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

                {/* Per-photo proximity control for each additional photo */}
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
                          title="Exact same spot (<= 30 m)"
                          className={`flex items-center gap-0.5 rounded px-1.5 py-0.5 font-mono text-[9px] border transition-colors cursor-pointer disabled:opacity-50 ${
                            extra.proximity === "exact_spot"
                              ? "border-emerald-400/50 bg-emerald-500/20 text-emerald-200"
                              : "border-white/10 bg-transparent text-zinc-500 hover:text-zinc-300"
                          }`}
                        >
                          <Crosshair className="h-2.5 w-2.5" />
                          <span>Exact spot</span>
                        </button>
                        <button
                          type="button"
                          disabled={isScanning}
                          onClick={() => onUpdateAdditionalPhotoProximity(extra.id, "within_500m")}
                          title="Taken within a 500 m radius"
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
                            title="Remove this photo"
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
              OCR: &quot;{activeClue.ocr_text}&quot;
            </div>
          )}
        </div>
      )}

      {neuralGeoClusters.length > 0 && (
        <div className="border-t border-white/[0.08] bg-sky-950/20 px-2.5 py-2 space-y-1.5">
          <div className="flex items-center justify-between gap-1.5">
            <div className="flex items-center gap-1.5 min-w-0">
              <Globe2 className="h-3.5 w-3.5 text-sky-300 shrink-0" />
              <span className="text-[10px] font-semibold uppercase tracking-wider text-sky-200 truncate">
                Neural Geo-Prior (PLONK / GeoCLIP)
              </span>
            </div>
            <span className="rounded-full border border-sky-400/25 bg-sky-500/10 px-1.5 py-0.2 font-mono text-[9px] text-sky-200 shrink-0">
              {neuralGeoClusters.length} clusters
            </span>
          </div>

          <div className="space-y-1 max-h-28 overflow-y-auto pr-0.5">
            {neuralGeoClusters.slice(0, 3).map((cluster) => {
              const lat = cluster.lat ?? cluster.center_lat;
              const lng = cluster.lng ?? cluster.center_lng;
              const prob = cluster.probability_mass ?? cluster.probability ?? 0;
              const sources = cluster.consensus_models ?? cluster.sources ?? [];
              const supportCount = cluster.sample_count ?? cluster.support_count;
              const label =
                cluster.label ||
                (lat !== undefined && lng !== undefined
                  ? `${lat.toFixed(2)}, ${lng.toFixed(2)}`
                  : `Cluster #${cluster.rank}`);
              return (
                <div
                  key={`${cluster.rank}-${label}`}
                  className="rounded-lg border border-sky-400/15 bg-black/45 px-2 py-1 text-[10px]"
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className="font-mono text-sky-300 shrink-0">#{cluster.rank}</span>
                      <span className="truncate font-medium text-zinc-100" title={label}>
                        {label}
                      </span>
                    </div>
                    <span className="rounded bg-sky-500/15 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-sky-200 shrink-0">
                      {Math.round(prob * 100)}% · ±{Math.round(cluster.radius_km)} km
                    </span>
                  </div>
                  <div className="mt-0.5 flex flex-wrap items-center justify-between gap-1 font-mono text-[9px] text-zinc-400">
                    <span>
                      {lat !== undefined && lng !== undefined
                        ? `${lat.toFixed(3)}, ${lng.toFixed(3)}`
                        : "Spatial cluster"}
                      {supportCount ? ` · n=${supportCount}` : ""}
                    </span>
                    {sources.length > 0 && (
                      <span className="truncate text-sky-300/80">{sources.join(" + ")}</span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {causalScene && (
        <div className="flex flex-col border-t border-white/[0.08] bg-black/40">
          <button
            type="button"
            onClick={() => setCausalOpen((v) => !v)}
            className="flex items-center justify-between gap-2 px-3 py-1.5 text-left hover:bg-white/[0.04] transition-colors cursor-pointer"
          >
            <div className="flex items-center gap-1.5 min-w-0">
              <Film className="h-3.5 w-3.5 text-violet-300 shrink-0" />
              <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-200 truncate">
                Causal Scene Context
              </span>
              <span className="rounded-full border border-violet-400/30 bg-violet-500/12 px-1.5 py-0.2 font-mono text-[9px] text-violet-200 truncate max-w-[115px]">
                {formatPlatformLabel(causalScene.camera_platform)}
              </span>
            </div>
            {causalOpen ? (
              <ChevronDown className="h-3.5 w-3.5 text-zinc-400 shrink-0" />
            ) : (
              <ChevronUp className="h-3.5 w-3.5 text-zinc-400 shrink-0" />
            )}
          </button>

          {causalOpen && (
            <div className="max-h-56 overflow-y-auto border-t border-white/[0.06] px-3 py-2 space-y-2 text-[10px] text-zinc-300">
              {causalScene.scene_activity_narrative && (
                <div>
                  <div className="font-mono text-[9px] uppercase tracking-wider text-violet-300/90">
                    Play the Scene
                  </div>
                  <p className="mt-0.5 leading-snug text-zinc-200">
                    {causalScene.scene_activity_narrative}
                  </p>
                </div>
              )}

              {causalScene.photographer_position && (
                <div>
                  <div className="font-mono text-[9px] uppercase tracking-wider text-zinc-400">
                    Camera Vantage
                  </div>
                  <p className="mt-0.5 leading-snug text-zinc-300">
                    {causalScene.photographer_position}
                  </p>
                </div>
              )}

              {(causalScene.time_of_day_cue ||
                causalScene.season_weather_cue ||
                causalScene.socioeconomic_era_cue) && (
                <div className="flex flex-wrap gap-1">
                  {causalScene.time_of_day_cue && (
                    <span className="rounded border border-white/10 bg-white/[0.04] px-1.5 py-0.5 font-mono text-[9px] text-zinc-200">
                      Time: {causalScene.time_of_day_cue}
                    </span>
                  )}
                  {causalScene.season_weather_cue && (
                    <span className="rounded border border-white/10 bg-white/[0.04] px-1.5 py-0.5 font-mono text-[9px] text-zinc-200">
                      Season: {causalScene.season_weather_cue}
                    </span>
                  )}
                  {causalScene.socioeconomic_era_cue && (
                    <span className="rounded border border-white/10 bg-white/[0.04] px-1.5 py-0.5 font-mono text-[9px] text-zinc-300">
                      Era: {causalScene.socioeconomic_era_cue}
                    </span>
                  )}
                </div>
              )}

              {causalScene.how_and_why_construction.length > 0 && (
                <div>
                  <div className="font-mono text-[9px] uppercase tracking-wider text-zinc-400">
                    How &amp; Why Construction
                  </div>
                  <ul className="mt-0.5 list-disc pl-3.5 space-y-0.5 text-zinc-300">
                    {causalScene.how_and_why_construction.map((item, idx) => (
                      <li key={idx} className="leading-snug">
                        {item}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {causalScene.absent_expected_features.length > 0 && (
                <div className="rounded-lg border border-amber-400/20 bg-amber-500/[0.06] px-2 py-1.5">
                  <div className="font-mono text-[9px] uppercase tracking-wider text-amber-300">
                    Absent Expected Features (Negative Evidence)
                  </div>
                  <ul className="mt-0.5 list-disc pl-3.5 space-y-0.5 text-amber-100/90">
                    {causalScene.absent_expected_features.map((item, idx) => (
                      <li key={idx} className="leading-snug">
                        {item}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {causalScene.clue_contradictions_to_resolve.length > 0 && (
                <div className="rounded-lg border border-orange-400/25 bg-orange-500/[0.07] px-2 py-1.5">
                  <div className="flex items-center gap-1 font-mono text-[9px] uppercase tracking-wider text-orange-300">
                    <AlertTriangle className="h-3 w-3 shrink-0" />
                    <span>Contradictions to Resolve</span>
                  </div>
                  <ul className="mt-0.5 list-disc pl-3.5 space-y-0.5 text-orange-100/90">
                    {causalScene.clue_contradictions_to_resolve.map((item, idx) => (
                      <li key={idx} className="leading-snug">
                        {item}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {causalScene.causal_geo_constraints.length > 0 && (
                <div className="rounded-lg border border-emerald-400/20 bg-emerald-500/[0.06] px-2 py-1.5">
                  <div className="font-mono text-[9px] uppercase tracking-wider text-emerald-300">
                    Causal Geo Constraints
                  </div>
                  <ul className="mt-0.5 list-disc pl-3.5 space-y-0.5 text-emerald-100/90">
                    {causalScene.causal_geo_constraints.map((item, idx) => (
                      <li key={idx} className="leading-snug">
                        {item}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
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
            <div className="flex items-center gap-1.5 min-w-0">
              <Layers className="h-3.5 w-3.5 text-zinc-300 shrink-0" />
              <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-200 truncate">
                Forensic Inventory
              </span>
              <span className="rounded-full border border-white/15 bg-white/[0.07] px-1.5 py-0.2 font-mono text-[10px] text-zinc-200 shrink-0">
                {clues.length}
              </span>
              {convergenceSummary && (
                <span
                  className="rounded-full border border-emerald-400/25 bg-emerald-500/10 px-1.5 py-0.2 font-mono text-[9px] text-emerald-200 truncate"
                  title={`Convergence peak: ${convergenceSummary.label}`}
                >
                  {convergenceSummary.matched_clues_count}/{convergenceSummary.total_zoned_clues} conv ·{" "}
                  {Math.round(convergenceSummary.convergence_score * 100)}%
                </span>
              )}
            </div>
            {cluesOpen ? (
              <ChevronDown className="h-3.5 w-3.5 text-zinc-400 shrink-0" />
            ) : (
              <ChevronUp className="h-3.5 w-3.5 text-zinc-400 shrink-0" />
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
