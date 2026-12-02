import { ChevronDown, Cpu, RefreshCw, Sparkles } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { ModelInfo } from "../../types/geoint";

interface ModelQuickSelectorProps {
  models: ModelInfo[];
  selectedModel: string;
  runtimeActiveModel: string | null;
  usePaidApi?: boolean;
  hasPaidGeminiKey?: boolean;
  hasOpenRouterKey?: boolean;
  refreshingOpenRouter?: boolean;
  onRefreshOpenRouter?: () => void;
  onSelect: (modelId: string) => void;
}

function tierBadgeClass(tier: ModelInfo["tier"]): string {
  if (tier === "free") {
    return "bg-white/[0.07] text-zinc-200 border border-white/15";
  }
  if (tier === "paid") {
    return "bg-amber-500/12 text-amber-200 border border-amber-400/30";
  }
  return "bg-white/[0.04] text-zinc-400 border border-white/10";
}

function tierBadgeLabel(tier: ModelInfo["tier"]): string {
  if (tier === "free") return "Free";
  if (tier === "paid") return "Paid";
  return "Custom";
}

function isOpenRouterInfo(m: ModelInfo | undefined, id: string): boolean {
  return m?.provider === "openrouter" || id.includes("/");
}

export function ModelQuickSelector({
  models,
  selectedModel,
  runtimeActiveModel,
  usePaidApi = false,
  hasPaidGeminiKey = false,
  hasOpenRouterKey = false,
  refreshingOpenRouter = false,
  onRefreshOpenRouter,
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
  const currentIsOR = isOpenRouterInfo(currentInfo, selectedModel);
  const isTier1Active = !currentIsOR && (usePaidApi || currentInfo?.tier === "paid");
  const switched = Boolean(
    runtimeActiveModel &&
      runtimeActiveModel !== selectedModel &&
      runtimeActiveModel !== `${selectedModel} (OpenRouter)` &&
      runtimeActiveModel !== `${selectedModel} (Paid · Tier 1)`
  );

  const openRouterFree = models.filter((m) => isOpenRouterInfo(m, m.id) && m.tier === "free");
  const geminiFree = models.filter((m) => !isOpenRouterInfo(m, m.id) && m.tier === "free");
  const frontierPaid = models.filter((m) => m.tier === "paid");

  const renderGroup = (title: string, items: ModelInfo[], extraRight?: React.ReactNode) => {
    if (items.length === 0) return null;
    return (
      <div className="mb-1.5 last:mb-0">
        <div className="flex items-center justify-between px-2 py-1 text-[10px] font-semibold uppercase tracking-widest text-zinc-400">
          <span>{title}</span>
          {extraRight}
        </div>
        <div className="space-y-0.5">
          {items.map((m) => {
            const active = m.id === selectedModel;
            const orBadge = isOpenRouterInfo(m, m.id);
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
                  <span className="text-xs font-medium text-zinc-100 flex items-center gap-1.5 truncate">
                    {active && <Sparkles className="h-3 w-3 text-white shrink-0" />}
                    <span className="truncate">{m.display_name}</span>
                  </span>
                  <div className="flex items-center gap-1 shrink-0">
                    {orBadge && (
                      <span className="rounded border border-emerald-400/25 bg-emerald-500/10 px-1 py-0.5 font-mono text-[9px] text-emerald-300">
                        OR
                      </span>
                    )}
                    <span className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${tierBadgeClass(m.tier)}`}>
                      {tierBadgeLabel(m.tier)}
                    </span>
                  </div>
                </div>
                <div className="mt-0.5 font-mono text-[10px] text-zinc-400 truncate">{m.id}</div>
              </button>
            );
          })}
        </div>
      </div>
    );
  };

  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex items-center gap-2 rounded-lg border border-white/12 bg-white/[0.04] px-2.5 py-1.5 text-xs hover:border-white/25 hover:bg-white/[0.08] transition-colors cursor-pointer"
      >
        <Cpu className="h-3.5 w-3.5 text-zinc-300 shrink-0" />
        <span className="font-mono text-zinc-100 max-w-[185px] truncate">
          {currentInfo ? currentInfo.display_name : selectedModel}
        </span>
        {currentIsOR && (
          <span className="rounded border border-emerald-400/30 bg-emerald-500/10 px-1 py-0.5 font-mono text-[9px] text-emerald-300">
            OR
          </span>
        )}
        {isTier1Active && (
          <span className="rounded border border-amber-400/35 bg-amber-500/15 px-1.5 py-0.5 font-mono text-[9px] font-medium text-amber-200">
            TIER 1
          </span>
        )}
        {!isTier1Active && (
          <span
            className={`rounded px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wider ${tierBadgeClass(
              currentInfo?.tier ?? "custom"
            )}`}
          >
            {currentInfo ? tierBadgeLabel(currentInfo.tier) : "Custom"}
          </span>
        )}
        {switched && (
          <span
            className="rounded border border-orange-400/35 bg-orange-500/10 px-1.5 py-0.5 font-mono text-[10px] text-orange-300 max-w-[190px] truncate"
            title={`Active during investigation: ${runtimeActiveModel}`}
          >
            {runtimeActiveModel}
          </span>
        )}
        <ChevronDown className="h-3.5 w-3.5 text-zinc-400" />
      </button>

      {open && (
        <div className="absolute left-0 top-full z-50 mt-1.5 w-[355px] rounded-xl ocean-glass p-2">
          {!hasOpenRouterKey && (
            <div className="mb-2 rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1.5 text-[10px] text-zinc-400 leading-snug">
              Add an <span className="text-zinc-200 font-medium">OpenRouter</span> key in{" "}
              <span className="text-zinc-200 font-medium">AI Settings</span> to enable{" "}
              <span className="font-mono text-emerald-300">:free</span> Vision models (no Google 503 errors).
            </div>
          )}
          <div className="max-h-80 overflow-y-auto pr-0.5">
            {renderGroup(
              "OpenRouter Vision · Free",
              openRouterFree,
              onRefreshOpenRouter ? (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    onRefreshOpenRouter();
                  }}
                  disabled={refreshingOpenRouter}
                  className="flex items-center gap-1 rounded border border-white/12 bg-white/[0.05] px-1.5 py-0.5 font-mono text-[9px] text-zinc-300 hover:bg-white/10 hover:text-white disabled:opacity-50 cursor-pointer"
                  title="Fetch the live list of active free Vision models on OpenRouter"
                >
                  <RefreshCw className={`h-2.5 w-2.5 ${refreshingOpenRouter ? "animate-spin" : ""}`} />
                  <span>Live</span>
                </button>
              ) : undefined
            )}
            {renderGroup("Gemini Direct · Free", geminiFree)}
            {!hasPaidGeminiKey && frontierPaid.length > 0 && (
              <div className="mb-1.5 mt-1 rounded-lg border border-amber-400/20 bg-amber-500/[0.06] px-2.5 py-1.5 text-[10px] text-amber-200/85 leading-snug">
                Add your <span className="font-medium text-amber-100">Paid Gemini (Tier 1)</span> key in{" "}
                <span className="font-medium text-amber-100">AI Settings</span> to unlock{" "}
                <span className="font-mono">Gemini 4 Neon</span> (no Free Tier 503s).
              </div>
            )}
            {renderGroup("Frontier Models · Paid (Tier 1)", frontierPaid)}
          </div>
        </div>
      )}
    </div>
  );
}
