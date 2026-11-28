import { Download, FileJson, FileText } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { getExportUrl } from "../../services/api";

export function ExportMenu({ investigationId }: { investigationId: string | null }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onOutside = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    window.addEventListener("mousedown", onOutside);
    return () => window.removeEventListener("mousedown", onOutside);
  }, []);

  const disabled = !investigationId;

  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        disabled={disabled}
        onClick={() => setOpen((o) => !o)}
        className="flex items-center gap-1.5 rounded-lg border border-white/12 bg-white/[0.04] px-2.5 py-1.5 text-xs font-medium text-zinc-200 hover:border-white/25 hover:bg-white/[0.08] disabled:opacity-35 disabled:cursor-not-allowed transition-colors cursor-pointer"
      >
        <Download className="h-3.5 w-3.5 text-zinc-300" />
        <span className="hidden sm:inline">Exporter</span>
      </button>

      {open && investigationId && (
        <div className="absolute right-0 top-full z-50 mt-1.5 w-48 rounded-xl ocean-glass p-1">
          <a
            href={getExportUrl(investigationId, "markdown")}
            download={`open-raven-${investigationId}.md`}
            onClick={() => setOpen(false)}
            className="flex items-center gap-2 rounded-lg px-2.5 py-2 text-xs text-zinc-200 hover:bg-white/10 transition-colors"
          >
            <FileText className="h-3.5 w-3.5 text-zinc-300" />
            <span>Rapport Markdown (.md)</span>
          </a>
          <a
            href={getExportUrl(investigationId, "json")}
            download={`open-raven-${investigationId}.json`}
            onClick={() => setOpen(false)}
            className="flex items-center gap-2 rounded-lg px-2.5 py-2 text-xs text-zinc-200 hover:bg-white/10 transition-colors"
          >
            <FileJson className="h-3.5 w-3.5 text-zinc-400" />
            <span>Données JSON (.json)</span>
          </a>
        </div>
      )}
    </div>
  );
}
