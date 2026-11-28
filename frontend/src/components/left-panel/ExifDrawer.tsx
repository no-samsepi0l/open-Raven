import { Camera, ChevronDown, ChevronRight } from "lucide-react";
import { useState } from "react";
import type { ExifMetadata } from "../../types/geoint";

export function ExifDrawer({ exif }: { exif: ExifMetadata | null }) {
  const [open, setOpen] = useState(false);
  const rawEntries = exif ? Object.entries(exif.raw_tags) : [];

  return (
    <div className="border-t border-white/[0.08] bg-black/50">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between px-3 py-2 text-left hover:bg-white/5 transition-colors cursor-pointer"
      >
        <div className="flex items-center gap-2 text-xs font-medium text-zinc-300">
          {open ? (
            <ChevronDown className="h-3.5 w-3.5 text-zinc-200" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 text-zinc-500" />
          )}
          <Camera className="h-3.5 w-3.5 text-zinc-400" />
          <span>Métadonnées EXIF</span>
        </div>
        <span className="font-mono text-[10px] text-zinc-400">
          {exif ? (exif.gps_lat !== null ? "GPS" : exif.has_exif ? `${rawEntries.length} tags` : "Aucun") : "—"}
        </span>
      </button>

      {open && exif && (
        <div className="max-h-44 overflow-y-auto border-t border-white/6 px-3 py-2 font-mono text-[10px] space-y-1 text-zinc-400">
          <div>
            Dimensions : <span className="text-zinc-200">{exif.width}×{exif.height} ({exif.format})</span>
          </div>
          {exif.datetime_original && (
            <div>
              Date : <span className="text-zinc-200">{exif.datetime_original}</span>
            </div>
          )}
          {exif.gps_lat !== null && exif.gps_lng !== null && (
            <div>
              GPS : <span className="text-emerald-400">{exif.gps_lat.toFixed(6)}, {exif.gps_lng.toFixed(6)}</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
