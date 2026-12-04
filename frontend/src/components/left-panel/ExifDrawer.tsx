import { Camera, ChevronDown, ChevronRight } from "lucide-react";
import { useState } from "react";
import type { ExifMetadata } from "../../types/geoint";

export function ExifDrawer({ exif }: { exif: ExifMetadata | null }) {
  const [open, setOpen] = useState(false);
  const [showRawTags, setShowRawTags] = useState(false);
  const rawEntries = exif ? Object.entries(exif.raw_tags ?? {}) : [];
  const cameraLabel = exif
    ? [exif.camera_make, exif.camera_model].filter((v): v is string => Boolean(v && v.trim())).join(" ")
    : "";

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
          <span>EXIF Metadata</span>
        </div>
        <span className="font-mono text-[10px] text-zinc-400">
          {exif
            ? exif.gps_lat !== null
              ? rawEntries.length > 0
                ? `GPS · ${rawEntries.length} tags`
                : "GPS"
              : exif.has_exif
                ? `${rawEntries.length} tags`
                : "None"
            : "—"}
        </span>
      </button>

      {open && exif && (
        <div className="max-h-56 overflow-y-auto border-t border-white/6 px-3 py-2 font-mono text-[10px] space-y-1 text-zinc-400">
          <div>
            Dimensions:{" "}
            <span className="text-zinc-200">
              {exif.width}×{exif.height} ({exif.format})
            </span>
          </div>
          {cameraLabel && (
            <div>
              Camera: <span className="text-zinc-200">{cameraLabel}</span>
            </div>
          )}
          {exif.focal_length_mm !== null && (
            <div>
              Focal length: <span className="text-zinc-200">{exif.focal_length_mm} mm</span>
            </div>
          )}
          {exif.datetime_original && (
            <div>
              Date: <span className="text-zinc-200">{exif.datetime_original}</span>
            </div>
          )}
          {exif.gps_lat !== null && exif.gps_lng !== null && (
            <div>
              GPS:{" "}
              <span className="text-emerald-400">
                {exif.gps_lat.toFixed(6)}, {exif.gps_lng.toFixed(6)}
              </span>
            </div>
          )}
          {exif.gps_altitude_m !== null && (
            <div>
              Altitude: <span className="text-zinc-200">{exif.gps_altitude_m.toFixed(1)} m</span>
            </div>
          )}
          {exif.gps_img_direction_deg !== null && (
            <div>
              Direction:{" "}
              <span className="text-zinc-200">{exif.gps_img_direction_deg.toFixed(1)}°</span>
            </div>
          )}

          {rawEntries.length > 0 && (
            <div className="pt-1.5 border-t border-white/[0.06]">
              <button
                type="button"
                onClick={() => setShowRawTags((v) => !v)}
                className="flex w-full items-center justify-between rounded bg-white/[0.04] px-2 py-1 text-[9px] uppercase tracking-wider text-zinc-300 hover:bg-white/[0.08] transition-colors cursor-pointer"
              >
                <span>Raw EXIF Tags ({rawEntries.length})</span>
                {showRawTags ? (
                  <ChevronDown className="h-3 w-3 text-zinc-300" />
                ) : (
                  <ChevronRight className="h-3 w-3 text-zinc-500" />
                )}
              </button>

              {showRawTags && (
                <div className="mt-1.5 max-h-32 overflow-y-auto rounded border border-white/[0.07] bg-black/60 divide-y divide-white/[0.04]">
                  {rawEntries.map(([tagKey, tagVal]) => (
                    <div
                      key={tagKey}
                      className="flex items-start justify-between gap-2 px-2 py-1 text-[9px]"
                    >
                      <span className="text-zinc-500 shrink-0 max-w-[48%] truncate" title={tagKey}>
                        {tagKey}
                      </span>
                      <span className="text-zinc-200 text-right break-all">{String(tagVal)}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
