import { ChevronDown, ChevronRight, Code2, Search } from "lucide-react";
import { useState } from "react";
import type { OverpassQueryRecord, WebSearchRecord } from "../../types/geoint";

export function WebSearchAccordion({ record }: { record: WebSearchRecord }) {
  const [open, setOpen] = useState(false);

  return (
    <div className="rounded-md border border-white/8 bg-black text-[11px]">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left hover:bg-white/5 cursor-pointer"
      >
        <div className="flex items-center gap-1.5 min-w-0">
          {open ? (
            <ChevronDown className="h-3 w-3 text-orange-400 shrink-0" />
          ) : (
            <ChevronRight className="h-3 w-3 text-zinc-500 shrink-0" />
          )}
          <Search className="h-3 w-3 text-orange-400 shrink-0" />
          <span className="font-mono text-[10px] uppercase text-orange-300 shrink-0">{record.source}</span>
          <span className="font-mono text-[11px] text-zinc-200 truncate">{record.query}</span>
        </div>
        <span className="font-mono text-[10px] text-zinc-500 shrink-0">
          {record.result_count} rés · {record.duration_ms}ms
        </span>
      </button>

      {open && (
        <div className="border-t border-white/6 px-2.5 py-2 space-y-1.5 max-h-48 overflow-y-auto">
          {record.snippets.length === 0 ? (
            <div className="font-mono text-[10px] text-zinc-500">Aucun résultat retourné.</div>
          ) : (
            record.snippets.map((s, idx) => (
              <div key={idx} className="rounded bg-[#08080a] p-1.5 border border-white/5">
                {s.url ? (
                  <a
                    href={s.url}
                    target="_blank"
                    rel="noreferrer"
                    className="font-medium text-orange-300 hover:underline block truncate"
                  >
                    {s.title || s.url}
                  </a>
                ) : (
                  <div className="font-medium text-zinc-200 truncate">{s.title}</div>
                )}
                {s.snippet && <p className="mt-0.5 text-[10px] text-zinc-400 leading-snug">{s.snippet}</p>}
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
}

export function OverpassAccordion({ record }: { record: OverpassQueryRecord }) {
  const [open, setOpen] = useState(false);

  return (
    <div className="rounded-md border border-white/8 bg-black text-[11px]">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left hover:bg-white/5 cursor-pointer"
      >
        <div className="flex items-center gap-1.5 min-w-0">
          {open ? (
            <ChevronDown className="h-3 w-3 text-emerald-400 shrink-0" />
          ) : (
            <ChevronRight className="h-3 w-3 text-zinc-500 shrink-0" />
          )}
          <Code2 className="h-3 w-3 text-emerald-400 shrink-0" />
          <span className="text-zinc-200 truncate">{record.purpose}</span>
        </div>
        <span
          className={`rounded px-1.5 py-0.5 font-mono text-[9px] shrink-0 ${
            record.validated ? "bg-emerald-500/15 text-emerald-400" : "bg-red-500/15 text-red-400"
          }`}
        >
          {record.validated ? `${record.elements_found} pts` : "REJETÉE"}
        </span>
      </button>

      {open && (
        <div className="border-t border-white/6 px-2.5 py-2 space-y-2">
          <pre className="overflow-x-auto rounded bg-[#050507] p-2 font-mono text-[10px] text-emerald-300 leading-relaxed">
            {record.query_ql}
          </pre>
          {record.error && <div className="font-mono text-[10px] text-red-400">Note : {record.error}</div>}
          {record.extracted_points.length > 0 && (
            <div className="space-y-1 max-h-36 overflow-y-auto">
              {record.extracted_points.slice(0, 10).map((pt, i) => (
                <div key={i} className="font-mono text-[10px] text-zinc-300 truncate">
                  • ({pt.lat}, {pt.lng}) — {String(pt.label || pt.osm_id || "")}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
