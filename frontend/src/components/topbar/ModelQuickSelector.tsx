import { ChevronDown, Cpu, Sparkles } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { ModelInfo } from "../../types/geoint";

interface ModelQuickSelectorProps {
  models: ModelInfo[];
  selectedModel: string;
  runtimeActiveModel: string | null;
  onSelect: (modelId: string) => void;
}

function tierBadgeClass(tier: ModelInfo["tier"]): string {
  if (tier === "free") {
    return "bg-white/[0.07] text-zinc-200 border border-white/15";
  }
  return "bg-white/[0.04] text-zinc-400 border border-white/10";
}

export function ModelQuickSelector({
  models,
  selectedModel,
  runtimeActiveModel,
  onSelect,
}: ModelQuickSelectorProps) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onOutside = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    window.addEventListener("mousedown", onOutside);
    return () => window.removeEventListener("mousedown", onOutside);
  }, []);

  const currentInfo = models.find((m) => m.id === selectedModel);
  const switched = Boolean(runtimeActiveModel && runtimeActiveModel !== selectedModel);

  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex items-center gap-2 rounded-lg border border-white/12 bg-white/[0.04] px-2.5 py-1.5 text-xs hover:border-white/25 hover:bg-white/[0.08] transition-colors cursor-pointer"
      >
        <Cpu className="h-3.5 w-3.5 text-zinc-300 shrink-0" />
        <span className="font-mono text-zinc-100 max-w-[175px] truncate">
          {currentInfo ? currentInfo.display_name : selectedModel}
        </span>
        <span
          className={`rounded px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wider ${tierBadgeClass(
            currentInfo?.tier ?? "custom"
          )}`}
        >
          {currentInfo?.badge_label ?? "Custom"}
        </span>
        {switched && (
          <span
            className="rounded border border-orange-400/35 bg-orange-500/10 px-1.5 py-0.5 font-mono text-[10px] text-orange-300"
            title={`Actif en cours d'enquête : ${runtimeActiveModel}`}
          >
            {runtimeActiveModel}
          </span>
        )}
        <ChevronDown className="h-3.5 w-3.5 text-zinc-400" />
      </button>

      {open && (
        <div className="absolute left-0 top-full z-50 mt-1.5 w-80 rounded-xl ocean-glass p-1.5">
          <div className="px-2 py-1 text-[10px] font-semibold uppercase tracking-widest text-zinc-400">
            Modèles Prédéfinis
          </div>
          <div className="space-y-0.5 max-h-72 overflow-y-auto">
            {models.map((m) => {
              const active = m.id === selectedModel;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => {
                    onSelect(m.id);
                    setOpen(false);
                  }}
                  className={`w-full rounded-lg px-2.5 py-2 text-left transition-colors cursor-pointer ${
                    active
                      ? "bg-white/12 border border-white/25"
                      : "border border-transparent hover:bg-white/[0.06]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium text-zinc-100 flex items-center gap-1.5">
                      {active && <Sparkles className="h-3 w-3 text-white" />}
                      {m.display_name}
                    </span>
                    <span className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${tierBadgeClass(m.tier)}`}>
                      {m.badge_label}
                    </span>
                  </div>
                  <div className="mt-0.5 font-mono text-[10px] text-zinc-400">{m.id}</div>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
