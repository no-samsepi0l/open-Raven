import { Columns2, Network, OctagonX } from "lucide-react";
import type { StoredAiSettings } from "../../hooks/useModelSettings";
import type { InvestigationStatus, ModelInfo, ProviderStatusItem } from "../../types/geoint";
import { AiSettingsPanel } from "./AiSettingsPanel";
import { ExportMenu } from "./ExportMenu";
import { ModelQuickSelector } from "./ModelQuickSelector";
import { ProviderStatusBar } from "./ProviderStatusBar";

interface TopBarProps {
  models: ModelInfo[];
  providers: ProviderStatusItem[];
  backendOnline: boolean;
  refreshingOpenRouter: boolean;
  config: StoredAiSettings;
  runtimeActiveModel: string | null;
  status: InvestigationStatus;
  investigationId: string | null;
  drawerOpen: boolean;
  onToggleDrawer: () => void;
  onOpenAgentGraph: () => void;
  onUpdateConfig: (patch: Partial<StoredAiSettings>) => void;
  onRefreshOpenRouter: () => void;
  onCancel: () => void;
}

export function TopBar({
  models,
  providers,
  backendOnline,
  refreshingOpenRouter,
  config,
  runtimeActiveModel,
  status,
  investigationId,
  drawerOpen,
  onToggleDrawer,
  onOpenAgentGraph,
  onUpdateConfig,
  onRefreshOpenRouter,
  onCancel,
}: TopBarProps) {
  const isRunning = status === "running" || status === "queued";
  const hasOpenRouterKey =
    config.openrouter_api_keys.some((k) => k.trim().length > 0) ||
    providers.some((p) => p.id === "openrouter" && p.configured);
  const backendHasPaidKey = providers.some((p) => p.id === "gemini" && p.detail.includes("Tier 1"));
  const hasPaidGeminiKey = config.paid_api_key.trim().length > 0 || backendHasPaidKey;

  const handleQuickSelectModel = (modelId: string) => {
    const info = models.find((m) => m.id === modelId);
    const isOR = info?.provider === "openrouter" || modelId.includes("/");
    if (isOR) {
      onUpdateConfig({ reasoning_model: modelId, use_paid_api: false });
    } else if (info?.tier === "paid") {
      onUpdateConfig({ reasoning_model: modelId, use_paid_api: true });
    } else {
      onUpdateConfig({ reasoning_model: modelId });
    }
  };

  return (
    <header className="relative z-40 flex h-12 shrink-0 items-center justify-between gap-3 border-b border-white/[0.08] bg-black/80 px-3.5 backdrop-blur-2xl">
      <div className="flex items-center gap-3">
        <div className="flex items-center gap-2.5">
          <div className="relative flex h-7 w-10 items-center justify-center rounded-lg border border-white/15 bg-black/85 px-1.5 shadow-[0_0_16px_rgba(255,255,255,0.08)]">
            <img
              src="/open-raven-mark.png"
              alt="Open-Raven"
              className="h-4.5 w-auto object-contain select-none"
              draggable={false}
            />
            {isRunning && (
              <span className="absolute -right-0.5 -top-0.5 h-2 w-2 rounded-full bg-white animate-ping" />
            )}
          </div>
          <div className="leading-none">
            <div className="flex items-center gap-1.5">
              <span className="text-xs font-semibold tracking-[0.2em] text-zinc-100">OPEN-RAVEN</span>
              <span className="rounded border border-white/12 bg-white/[0.05] px-1 py-0.5 font-mono text-[9px] text-zinc-300">
                RAVEN·3D
              </span>
            </div>
            <div className="mt-0.5 font-mono text-[9px] tracking-wider text-zinc-500">
              GEOINT MULTI-AGENT SYSTEM
            </div>
          </div>
        </div>

        <div className="h-5 w-px bg-white/10" />

        <ModelQuickSelector
          models={models}
          selectedModel={config.reasoning_model}
          runtimeActiveModel={runtimeActiveModel}
          usePaidApi={config.use_paid_api}
          hasPaidGeminiKey={hasPaidGeminiKey}
          hasOpenRouterKey={hasOpenRouterKey}
          refreshingOpenRouter={refreshingOpenRouter}
          onRefreshOpenRouter={onRefreshOpenRouter}
          onSelect={handleQuickSelectModel}
        />
      </div>

      <ProviderStatusBar providers={providers} backendOnline={backendOnline} />

      <div className="flex items-center gap-2">
        {isRunning && (
          <button
            type="button"
            onClick={onCancel}
            className="flex items-center gap-1.5 rounded-lg border border-white/15 bg-white/[0.06] px-2.5 py-1.5 text-xs font-medium text-zinc-200 hover:bg-white/12 transition-colors cursor-pointer"
          >
            <OctagonX className="h-3.5 w-3.5 text-zinc-300" />
            <span>Stop</span>
          </button>
        )}

        {/* Live Agent Graph button */}
        <button
          type="button"
          onClick={onOpenAgentGraph}
          className="flex items-center gap-1.5 rounded-lg border border-white/12 bg-white/[0.04] px-2.5 py-1.5 text-xs font-medium text-zinc-200 hover:border-white/25 hover:bg-white/10 transition-colors cursor-pointer"
          title="Open the live agent graph and OSINT methods"
        >
          <Network className="h-3.5 w-3.5 text-zinc-300" />
          <span className="hidden md:inline">Agent Graph</span>
        </button>

        <AiSettingsPanel
          models={models}
          config={config}
          backendHasPaidKey={backendHasPaidKey}
          refreshingOpenRouter={refreshingOpenRouter}
          onRefreshOpenRouter={onRefreshOpenRouter}
          onUpdate={onUpdateConfig}
        />
        <ExportMenu investigationId={investigationId} />

        {/* Optional right drawer (hidden by default) */}
        <button
          type="button"
          onClick={onToggleDrawer}
          className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors cursor-pointer ${
            drawerOpen
              ? "border-white/35 bg-white/15 text-white"
              : "border-white/10 bg-white/[0.03] text-zinc-400 hover:text-zinc-200 hover:bg-white/8"
          }`}
          title={drawerOpen ? "Hide inspection drawer" : "Open Street-Level Comparator / Logs"}
        >
          <Columns2 className="h-3.5 w-3.5" />
        </button>
      </div>
    </header>
  );
}
