import {
  Activity,
  AlertTriangle,
  Check,
  Globe,
  KeyRound,
  Plus,
  RefreshCw,
  RotateCcw,
  ScanSearch,
  SlidersHorizontal,
  Sparkles,
  Timer,
  Trash2,
  X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { StoredAiSettings } from "../../hooks/useModelSettings";
import { testApiKeys } from "../../services/api";
import type { KeyTestItem, KeyTestResponse, ModelInfo, ThinkingLevel } from "../../types/geoint";

interface AiSettingsPanelProps {
  models: ModelInfo[];
  config: StoredAiSettings;
  backendHasPaidKey?: boolean;
  refreshingOpenRouter?: boolean;
  onRefreshOpenRouter?: () => void;
  onUpdate: (patch: Partial<StoredAiSettings>) => void;
}

const PAID_ONLY_GEMINI_IDS = new Set(["gemini-4-neon", "gemini-4-carbon"]);

const THINKING_LEVELS: Array<{ value: ThinkingLevel; label: string }> = [
  { value: "minimal", label: "Minimal" },
  { value: "low", label: "Low" },
  { value: "medium", label: "Medium" },
  { value: "high", label: "High" },
  { value: "xhigh", label: "XHigh" },
];

const TIME_BUDGET_OPTIONS: Array<{ value: number | null; label: string }> = [
  { value: 30, label: "30s" },
  { value: 60, label: "1m" },
  { value: 120, label: "2m" },
  { value: 180, label: "3m" },
  { value: null, label: "No limit" },
];

function maskKey(k: string): string {
  if (k.length <= 10) return "••••••••";
  return `${k.slice(0, 6)}••••${k.slice(-4)}`;
}

function tierBadgeLabel(tier: ModelInfo["tier"]): string {
  if (tier === "free") return "Free";
  if (tier === "paid") return "Paid";
  return "Custom";
}

export function AiSettingsPanel({
  models,
  config,
  backendHasPaidKey = false,
  refreshingOpenRouter = false,
  onRefreshOpenRouter,
  onUpdate,
}: AiSettingsPanelProps) {
  const [open, setOpen] = useState(false);
  const [customId, setCustomId] = useState("");
  const [newApiKey, setNewApiKey] = useState("");
  const [newPaidApiKey, setNewPaidApiKey] = useState("");
  const [newOpenRouterKey, setNewOpenRouterKey] = useState("");
  const [newSerpapiKey, setNewSerpapiKey] = useState("");
  const [newVisionKey, setNewVisionKey] = useState("");
  const [testingKeys, setTestingKeys] = useState(false);
  const [keyTestReport, setKeyTestReport] = useState<KeyTestResponse | null>(null);
  const [keyTestError, setKeyTestError] = useState<string | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onOutside = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    window.addEventListener("mousedown", onOutside);
    return () => window.removeEventListener("mousedown", onOutside);
  }, []);

  const isPaidOnlyGemini = (id: string) => {
    if (PAID_ONLY_GEMINI_IDS.has(id)) return true;
    const found = models.find((m) => m.id === id);
    return Boolean(found && found.tier === "paid" && found.provider !== "openrouter");
  };

  const applyCustomModel = () => {
    const trimmed = customId.trim();
    if (!trimmed) return;
    onUpdate({
      reasoning_model: trimmed,
      ...(isPaidOnlyGemini(trimmed) ? { use_paid_api: true } : {}),
    });
    setCustomId("");
  };

  const parsePastedKeys = (raw: string): string[] =>
    raw
      .split(/[\s,;]+/)
      .map((k) => k.trim().replace(/^['"]+|['"]+$/g, ""))
      .filter(Boolean);

  const addApiKey = () => {
    const incoming = parsePastedKeys(newApiKey).filter((k) => !config.api_keys.includes(k));
    if (incoming.length === 0) return;
    onUpdate({ api_keys: [...config.api_keys, ...incoming] });
    setNewApiKey("");
  };

  const savePaidApiKey = () => {
    const trimmed = newPaidApiKey.trim();
    if (!trimmed) return;
    onUpdate({ paid_api_key: trimmed });
    setNewPaidApiKey("");
  };

  const togglePaidApi = () => {
    if (!config.use_paid_api) {
      const nextModel = isPaidOnlyGemini(config.reasoning_model) ? config.reasoning_model : "gemini-4-neon";
      onUpdate({ use_paid_api: true, reasoning_model: nextModel });
    } else {
      const nextModel = isPaidOnlyGemini(config.reasoning_model) ? "gemini-helium" : config.reasoning_model;
      onUpdate({ use_paid_api: false, reasoning_model: nextModel });
    }
  };

  const addOpenRouterKey = () => {
    const incoming = parsePastedKeys(newOpenRouterKey).filter(
      (k) => !config.openrouter_api_keys.includes(k)
    );
    if (incoming.length === 0) return;
    onUpdate({ openrouter_api_keys: [...config.openrouter_api_keys, ...incoming] });
    setNewOpenRouterKey("");
  };

  const runKeysDiagnostic = async () => {
    setTestingKeys(true);
    setKeyTestError(null);
    try {
      const report = await testApiKeys({
        api_keys: config.api_keys,
        paid_api_key: config.paid_api_key.trim() || undefined,
        openrouter_api_keys: config.openrouter_api_keys,
        model: config.reasoning_model.includes("/") ? "gemini-helium" : config.reasoning_model,
        include_env_keys: true,
      });
      setKeyTestReport(report);
    } catch (err) {
      setKeyTestError(err instanceof Error ? err.message : "Failed to test API keys");
    } finally {
      setTestingKeys(false);
    }
  };

  const deadUiGeminiIndices = new Set(
    (keyTestReport?.results ?? [])
      .filter(
        (r) =>
          r.provider === "gemini_free" &&
          r.source === "ui" &&
          (r.status === "limit_zero" || r.status === "invalid_key")
      )
      .map((r) => r.index - 1)
  );

  const removeDeadUiGeminiKeys = () => {
    if (deadUiGeminiIndices.size === 0) return;
    onUpdate({
      api_keys: config.api_keys.filter((_, idx) => !deadUiGeminiIndices.has(idx)),
    });
    setKeyTestReport(null);
  };

  const keyStatusStyle = (st: KeyTestItem["status"]): { badge: string; label: string } => {
    if (st === "ok") {
      return { badge: "border-emerald-400/40 bg-emerald-500/15 text-emerald-200", label: "OK" };
    }
    if (st === "overloaded_503") {
      return { badge: "border-amber-400/40 bg-amber-500/15 text-amber-200", label: "503 Active" };
    }
    if (st === "limit_zero") {
      return { badge: "border-rose-400/45 bg-rose-500/18 text-rose-200", label: "Limit=0" };
    }
    if (st === "quota_429") {
      return { badge: "border-amber-400/40 bg-amber-500/15 text-amber-200", label: "429 Quota" };
    }
    if (st === "invalid_key") {
      return { badge: "border-rose-400/45 bg-rose-500/18 text-rose-200", label: "Invalid" };
    }
    return { badge: "border-zinc-500/40 bg-zinc-700/30 text-zinc-300", label: "Error" };
  };

  const providerTagLabel = (item: KeyTestItem): string => {
    if (item.provider === "gemini_paid") return "Tier 1";
    if (item.provider === "openrouter") return "OR";
    return item.source === "env" ? ".env" : "UI";
  };

  const hasSavedPaidKey = config.paid_api_key.trim().length > 0;
  const hasSavedSerpapiKey = config.serpapi_api_key.trim().length > 0;
  const hasSavedVisionKey = config.google_vision_api_key.trim().length > 0;
  const totalExtraKeys =
    config.api_keys.length +
    config.openrouter_api_keys.length +
    (hasSavedPaidKey ? 1 : 0) +
    (hasSavedSerpapiKey ? 1 : 0) +
    (hasSavedVisionKey ? 1 : 0);
  const openRouterFreeModels = models.filter(
    (m) => (m.provider === "openrouter" || m.id.includes("/")) && m.tier === "free"
  );
  const geminiFreeModels = models.filter(
    (m) => m.provider !== "openrouter" && !m.id.includes("/") && m.tier === "free"
  );
  const paidFrontierModels = models.filter((m) => m.tier === "paid");

  return (
    <div ref={containerRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors cursor-pointer ${
          open
            ? "border-white/35 bg-white/15 text-white"
            : config.use_paid_api
              ? "border-amber-400/35 bg-amber-500/10 text-amber-100 hover:border-amber-400/50 hover:bg-amber-500/15"
              : "border-white/12 bg-white/[0.04] text-zinc-200 hover:border-white/25 hover:bg-white/[0.08]"
        }`}
      >
        <SlidersHorizontal className={`h-3.5 w-3.5 ${config.use_paid_api ? "text-amber-300" : "text-zinc-300"}`} />
        <span className="hidden sm:inline">AI Settings</span>
        {config.use_paid_api && (
          <span className="rounded border border-amber-400/35 bg-amber-500/20 px-1 py-0.2 font-mono text-[9px] text-amber-200">
            TIER 1
          </span>
        )}
        {totalExtraKeys > 0 && (
          <span className="rounded bg-white/12 px-1.5 py-0.2 font-mono text-[9px] text-zinc-200">
            +{totalExtraKeys}
          </span>
        )}
      </button>

      {open && (
        <div className="absolute right-0 top-full z-50 mt-2 w-[410px] max-h-[82vh] overflow-y-auto rounded-2xl raven-glass p-4">
          <div className="flex items-center justify-between border-b border-white/10 pb-2.5">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-100">
                AI Settings &amp; Multi-API Keys
              </h3>
              <p className="text-[11px] text-zinc-400">Stored locally in localStorage</p>
            </div>
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="rounded-lg p-1 text-zinc-400 hover:bg-white/10 hover:text-white cursor-pointer"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          <div className="mt-3 space-y-3.5 text-xs">
            <div>
              <div className="mb-1 flex items-center justify-between">
                <label className="block text-[11px] font-medium text-zinc-300">Primary Model</label>
                {onRefreshOpenRouter && (
                  <button
                    type="button"
                    onClick={onRefreshOpenRouter}
                    disabled={refreshingOpenRouter}
                    className="flex items-center gap-1 text-[10px] font-mono text-emerald-300 hover:text-emerald-200 disabled:opacity-50 cursor-pointer"
                  >
                    <RefreshCw className={`h-2.5 w-2.5 ${refreshingOpenRouter ? "animate-spin" : ""}`} />
                    <span>Refresh OpenRouter</span>
                  </button>
                )}
              </div>
              <select
                value={models.some((m) => m.id === config.reasoning_model) ? config.reasoning_model : "__custom__"}
                onChange={(e) => {
                  const val = e.target.value;
                  if (val === "__custom__") return;
                  if (isPaidOnlyGemini(val)) {
                    onUpdate({ reasoning_model: val, use_paid_api: true });
                  } else if (val.includes("/")) {
                    onUpdate({ reasoning_model: val, use_paid_api: false });
                  } else {
                    onUpdate({ reasoning_model: val });
                  }
                }}
                className="w-full rounded-lg border border-white/12 bg-black/70 px-2.5 py-1.5 font-mono text-xs text-zinc-100 focus:border-white/35 focus:outline-none"
              >
                {openRouterFreeModels.length > 0 && (
                  <optgroup label="OpenRouter Vision (Free — $0)">
                    {openRouterFreeModels.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.display_name} [Free · OR]
                      </option>
                    ))}
                  </optgroup>
                )}
                {geminiFreeModels.length > 0 && (
                  <optgroup label="Gemini Direct (Free — $0)">
                    {geminiFreeModels.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.display_name} [{tierBadgeLabel(m.tier)}]
                      </option>
                    ))}
                  </optgroup>
                )}
                {paidFrontierModels.length > 0 && (
                  <optgroup label="Frontier Models (Paid)">
                    {paidFrontierModels.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.display_name} [{tierBadgeLabel(m.tier)}]
                      </option>
                    ))}
                  </optgroup>
                )}
                {!models.some((m) => m.id === config.reasoning_model) && (
                  <option value="__custom__">Custom: {config.reasoning_model}</option>
                )}
              </select>

              <div className="mt-1.5 flex gap-1.5">
                <input
                  type="text"
                  value={customId}
                  onChange={(e) => setCustomId(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && applyCustomModel()}
                  placeholder="Custom ID (e.g. nvidia/nemotron-3.5-super-vl:free)"
                  className="flex-1 rounded-lg border border-white/12 bg-black/60 px-2.5 py-1 font-mono text-[11px] text-zinc-200 placeholder:text-zinc-500 focus:border-white/35 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={applyCustomModel}
                  disabled={!customId.trim()}
                  className="rounded-lg border border-white/20 bg-white/10 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-white/18 disabled:opacity-40 cursor-pointer"
                >
                  OK
                </button>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <label className="mb-1 block text-[11px] font-medium text-zinc-300">Fast Model</label>
                <input
                  type="text"
                  value={config.fast_model}
                  onChange={(e) => onUpdate({ fast_model: e.target.value })}
                  className="w-full rounded-lg border border-white/12 bg-black/60 px-2 py-1.5 font-mono text-[11px] text-zinc-200 focus:border-white/35 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium text-zinc-300">Fallback Model</label>
                <input
                  type="text"
                  value={config.fallback_model}
                  onChange={(e) => onUpdate({ fallback_model: e.target.value })}
                  className="w-full rounded-lg border border-white/12 bg-black/60 px-2 py-1.5 font-mono text-[11px] text-zinc-200 focus:border-white/35 focus:outline-none"
                />
              </div>
            </div>

            {/* Dedicated Paid Gemini API option (Tier 1 + Gemini 4 Neon) */}
            <div className="rounded-xl border border-amber-400/25 bg-amber-500/[0.06] p-3 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                  <Sparkles className="h-3.5 w-3.5 text-amber-300 shrink-0" />
                  <span className="text-[11px] font-semibold text-amber-100">
                    Paid Gemini API Option (Tier 1)
                  </span>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={config.use_paid_api}
                  onClick={togglePaidApi}
                  className={`relative inline-flex h-5 w-9 shrink-0 rounded-full border transition-colors cursor-pointer ${
                    config.use_paid_api
                      ? "border-amber-300/60 bg-amber-400/40"
                      : "border-white/15 bg-zinc-900"
                  }`}
                  title={
                    config.use_paid_api
                      ? "Disable Paid API (return to $0 Free Tier)"
                      : "Enable Tier 1 Paid API with Gemini 4 Neon"
                  }
                >
                  <span
                    className={`inline-block h-3.5 w-3.5 translate-y-0.5 rounded-full transition-transform ${
                      config.use_paid_api ? "translate-x-4.5 bg-amber-200" : "translate-x-0.5 bg-zinc-500"
                    }`}
                  />
                </button>
              </div>

              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  onClick={() => onUpdate({ use_paid_api: true, reasoning_model: "gemini-4-neon" })}
                  className={`rounded-lg border px-2 py-1.5 text-left transition-colors cursor-pointer ${
                    config.use_paid_api && config.reasoning_model === "gemini-4-neon"
                      ? "border-amber-300/60 bg-amber-400/18 text-amber-50"
                      : "border-white/10 bg-black/45 text-zinc-300 hover:border-amber-400/35 hover:text-amber-100"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1 text-[11px] font-semibold">
                    <span>Gemini 4 Neon</span>
                    {config.use_paid_api && config.reasoning_model === "gemini-4-neon" && (
                      <Check className="h-3 w-3 text-amber-300 shrink-0" />
                    )}
                  </div>
                  <div className="mt-0.5 font-mono text-[9px] text-amber-200/80">$3/$15 · Max precision</div>
                </button>
                <button
                  type="button"
                  onClick={() => onUpdate({ use_paid_api: true, reasoning_model: "gemini-helium" })}
                  className={`rounded-lg border px-2 py-1.5 text-left transition-colors cursor-pointer ${
                    config.use_paid_api && config.reasoning_model === "gemini-helium"
                      ? "border-amber-300/60 bg-amber-400/18 text-amber-50"
                      : "border-white/10 bg-black/45 text-zinc-300 hover:border-amber-400/35 hover:text-amber-100"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1 text-[11px] font-semibold">
                    <span>Helium Tier 1</span>
                    {config.use_paid_api && config.reasoning_model === "gemini-helium" && (
                      <Check className="h-3 w-3 text-amber-300 shrink-0" />
                    )}
                  </div>
                  <div className="mt-0.5 font-mono text-[9px] text-zinc-400">$1.5/$7.5 · 2× cheaper, 0×503</div>
                </button>
              </div>

              <div className="flex gap-1.5">
                <input
                  type="password"
                  value={newPaidApiKey}
                  onChange={(e) => setNewPaidApiKey(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && savePaidApiKey()}
                  placeholder="AIzaSy... (Google Cloud Tier 1 project key)"
                  className="flex-1 rounded-lg border border-white/12 bg-black/70 px-2 py-1 font-mono text-[11px] text-zinc-200 placeholder:text-zinc-600 focus:border-amber-400/50 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={savePaidApiKey}
                  disabled={!newPaidApiKey.trim()}
                  className="rounded-lg border border-amber-400/35 bg-amber-500/18 px-2.5 py-1 text-[11px] font-medium text-amber-100 hover:bg-amber-500/28 disabled:opacity-40 cursor-pointer"
                >
                  {hasSavedPaidKey ? "Replace" : "Save"}
                </button>
              </div>

              {hasSavedPaidKey ? (
                <div className="flex items-center justify-between rounded-lg border border-amber-400/20 bg-black/45 px-2 py-1 font-mono text-[10px]">
                  <span className="text-amber-200">Tier 1 Key · {maskKey(config.paid_api_key.trim())}</span>
                  <button
                    type="button"
                    onClick={() => onUpdate({ paid_api_key: "" })}
                    className="text-zinc-500 hover:text-zinc-200 cursor-pointer"
                    title="Remove paid API key"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                </div>
              ) : backendHasPaidKey ? (
                <div className="rounded-lg border border-amber-400/20 bg-black/40 px-2 py-1 font-mono text-[10px] text-amber-200/90">
                  GEMINI_PAID_API_KEY active from .env
                </div>
              ) : null}

              <p className="text-[10px] text-zinc-400 leading-snug">
                Strictly isolated: billed only for reasoning when enabled (or if{" "}
                <span className="font-mono text-amber-200">Neon</span> is selected). Your free keys keep
                Forensics / Triage / Verdict at <span className="text-zinc-200 font-medium">$0 Free Tier</span>.
              </p>
            </div>

            {/* OpenRouter Multi-API Key Pool */}
            <div className="rounded-xl border border-emerald-400/20 bg-emerald-500/[0.04] p-3 space-y-2">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 text-[11px] font-medium text-emerald-200">
                  <KeyRound className="h-3.5 w-3.5 text-emerald-300" />
                  <span>OpenRouter API Keys (Vision :free &amp; frontier)</span>
                </span>
                <span className="font-mono text-[9px] text-emerald-300/80">Anti-503</span>
              </div>
              <p className="text-[10px] text-zinc-400 leading-snug">
                Free key at <span className="font-mono text-zinc-200">openrouter.ai/keys</span>. Used either as
                the primary model or as an automatic relay whenever Gemini 4 Hydrogen / 3.8-Flash hit 503
                saturation (before <span className="font-mono">flash-lite</span>).
              </p>

              <div className="flex gap-1.5">
                <input
                  type="password"
                  value={newOpenRouterKey}
                  onChange={(e) => setNewOpenRouterKey(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && addOpenRouterKey()}
                  placeholder="sk-or-v1-... (OpenRouter key)"
                  className="flex-1 rounded-lg border border-white/12 bg-black/70 px-2 py-1 font-mono text-[11px] text-zinc-200 placeholder:text-zinc-600 focus:border-emerald-400/45 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={addOpenRouterKey}
                  disabled={!newOpenRouterKey.trim()}
                  className="flex items-center gap-1 rounded-lg border border-emerald-400/30 bg-emerald-500/15 px-2.5 py-1 text-[11px] font-medium text-emerald-100 hover:bg-emerald-500/25 disabled:opacity-40 cursor-pointer"
                >
                  <Plus className="h-3 w-3" />
                  <span>Add</span>
                </button>
              </div>

              {config.openrouter_api_keys.length > 0 && (
                <div className="space-y-1 pt-1">
                  {config.openrouter_api_keys.map((k, idx) => (
                    <div
                      key={`or-${idx}-${k.slice(-4)}`}
                      className="flex items-center justify-between rounded-lg border border-emerald-400/15 bg-black/45 px-2 py-1 font-mono text-[10px]"
                    >
                      <span className="text-emerald-200">
                        OpenRouter #{idx + 1} · {maskKey(k)}
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          onUpdate({
                            openrouter_api_keys: config.openrouter_api_keys.filter((_, i) => i !== idx),
                          })
                        }
                        className="text-zinc-500 hover:text-zinc-200 cursor-pointer"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Gemini Multi-API Key Pool */}
            <div className="rounded-xl border border-white/10 bg-black/50 p-3 space-y-2">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-200">
                  <KeyRound className="h-3.5 w-3.5 text-zinc-300" />
                  <span>Gemini Multi-API Key Pool</span>
                </span>
                <span className="font-mono text-[9px] text-zinc-400">
                  {config.api_keys.length > 0
                    ? `${config.api_keys.length} UI · Round-robin`
                    : "Round-robin handoff"}
                </span>
              </div>
              <p className="text-[10px] text-zinc-400 leading-snug">
                Rotates evenly across every configured key (comma- or newline-separated paste supported)
                to prevent early 429 saturation.
              </p>

              <div className="flex gap-1.5">
                <input
                  type="password"
                  value={newApiKey}
                  onChange={(e) => setNewApiKey(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && addApiKey()}
                  placeholder="AIzaSy... (1 or multiple keys)"
                  className="flex-1 rounded-lg border border-white/12 bg-black/70 px-2 py-1 font-mono text-[11px] text-zinc-200 placeholder:text-zinc-600 focus:border-white/35 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={addApiKey}
                  disabled={!newApiKey.trim()}
                  className="flex items-center gap-1 rounded-lg border border-white/20 bg-white/10 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-white/18 disabled:opacity-40 cursor-pointer"
                >
                  <Plus className="h-3 w-3" />
                  <span>Add</span>
                </button>
              </div>

              {config.api_keys.length > 0 && (
                <div className="max-h-40 overflow-y-auto space-y-1 pt-1 pr-0.5">
                  {config.api_keys.map((k, idx) => (
                    <div
                      key={`${idx}-${k.slice(-4)}`}
                      className="flex items-center justify-between rounded-lg border border-white/8 bg-white/[0.03] px-2 py-1 font-mono text-[10px]"
                    >
                      <span className="text-zinc-300">
                        Key #{idx + 1} · {maskKey(k)}
                      </span>
                      <button
                        type="button"
                        onClick={() => onUpdate({ api_keys: config.api_keys.filter((_, i) => i !== idx) })}
                        className="text-zinc-500 hover:text-zinc-200 cursor-pointer"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </div>
                  ))}
                </div>
              )}

              {/* Live Key Diagnostic Scanner (Index + Last 4 chars + Quota Status) */}
              <div className="pt-2 border-t border-white/8 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => void runKeysDiagnostic()}
                    disabled={testingKeys}
                    className="flex items-center gap-1.5 rounded-lg border border-white/22 bg-white/10 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-white/18 disabled:opacity-50 cursor-pointer transition-colors"
                  >
                    <Activity className={`h-3.5 w-3.5 ${testingKeys ? "animate-pulse text-emerald-300" : "text-zinc-200"}`} />
                    <span>{testingKeys ? "Testing keys..." : "Test All Keys"}</span>
                  </button>

                  {deadUiGeminiIndices.size > 0 && (
                    <button
                      type="button"
                      onClick={removeDeadUiGeminiKeys}
                      className="flex items-center gap-1 rounded-lg border border-rose-400/35 bg-rose-500/15 px-2 py-1 font-mono text-[10px] text-rose-200 hover:bg-rose-500/25 cursor-pointer"
                      title="Remove UI keys that returned Limit=0 or Invalid"
                    >
                      <Trash2 className="h-3 w-3" />
                      <span>Remove {deadUiGeminiIndices.size} dead UI</span>
                    </button>
                  )}
                </div>

                {keyTestError && (
                  <div className="rounded-lg border border-rose-400/35 bg-rose-500/12 px-2 py-1.5 font-mono text-[10px] text-rose-200">
                    {keyTestError}
                  </div>
                )}

                {keyTestReport && (
                  <div className="space-y-1.5 rounded-lg border border-white/10 bg-black/65 p-2">
                    <div className="flex flex-wrap items-center justify-between gap-1 font-mono text-[10px]">
                      <span className="text-zinc-400">
                        {keyTestReport.total_tested} key{keyTestReport.total_tested > 1 ? "s" : ""} · {keyTestReport.model_tested}
                      </span>
                      <div className="flex items-center gap-1.5">
                        <span className="rounded border border-emerald-400/30 bg-emerald-500/15 px-1.5 py-0.5 text-emerald-200">
                          {keyTestReport.active_count} active
                        </span>
                        {keyTestReport.limit_zero_count > 0 && (
                          <span className="rounded border border-rose-400/35 bg-rose-500/15 px-1.5 py-0.5 text-rose-200">
                            {keyTestReport.limit_zero_count} limit=0
                          </span>
                        )}
                      </div>
                    </div>

                    {Object.keys(keyTestReport.shared_projects).length > 0 && (
                      <div className="flex items-start gap-1.5 rounded-md border border-amber-400/30 bg-amber-500/12 px-2 py-1 text-[10px] text-amber-200">
                        <AlertTriangle className="h-3.5 w-3.5 shrink-0 mt-0.5 text-amber-300" />
                        <span>
                          Shared Google Cloud project detected:{" "}
                          {Object.entries(keyTestReport.shared_projects)
                            .map(([proj, idxs]) => `Keys ${idxs.map((i) => `#${i}`).join(", ")} (${proj})`)
                            .join(" · ")}
                        </span>
                      </div>
                    )}

                    {keyTestReport.results.length === 0 ? (
                      <div className="text-[10px] text-zinc-500 py-1">
                        No Gemini or OpenRouter API keys configured in UI or .env.
                      </div>
                    ) : (
                      <div className="max-h-48 overflow-y-auto space-y-1 pr-0.5">
                        {keyTestReport.results.map((item) => {
                          const st = keyStatusStyle(item.status);
                          return (
                            <div
                              key={`${item.provider}-${item.source}-${item.index}-${item.key_suffix}`}
                              className="rounded-md border border-white/8 bg-white/[0.03] px-2 py-1 font-mono text-[10px]"
                              title={item.detail}
                            >
                              <div className="flex items-center justify-between gap-1.5">
                                <div className="flex items-center gap-1.5 min-w-0">
                                  <span className="font-semibold text-white">#{item.index}</span>
                                  <span className="text-zinc-300">{item.key_suffix}</span>
                                  <span className="rounded border border-white/12 bg-white/[0.06] px-1 py-0.2 text-[9px] text-zinc-400">
                                    {providerTagLabel(item)}
                                  </span>
                                </div>
                                <div className="flex items-center gap-1.5 shrink-0">
                                  <span className="text-[9px] text-zinc-500">{item.latency_ms}ms</span>
                                  <span className={`rounded border px-1.5 py-0.2 text-[9px] font-semibold ${st.badge}`}>
                                    {st.label}
                                  </span>
                                </div>
                              </div>
                              <div className="mt-0.5 truncate text-[9px] text-zinc-400">{item.detail}</div>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>

            <div>
              <label className="mb-1.5 block text-[11px] font-medium text-zinc-300">
                Default Thinking Level
              </label>
              <div className="grid grid-cols-5 gap-1">
                {THINKING_LEVELS.map((lvl) => (
                  <button
                    key={lvl.value}
                    type="button"
                    onClick={() => onUpdate({ thinking_level: lvl.value })}
                    className={`rounded-lg border py-1.5 font-mono text-[10px] transition-colors cursor-pointer ${
                      config.thinking_level === lvl.value
                        ? "border-white/45 bg-white/15 text-white font-semibold"
                        : "border-white/10 bg-black/50 text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    {lvl.label}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-zinc-300">
                <Timer className="h-3.5 w-3.5 text-zinc-400" />
                <span>Default Cycle Time Budget</span>
              </label>
              <div className="grid grid-cols-5 gap-1">
                {TIME_BUDGET_OPTIONS.map((opt) => (
                  <button
                    key={String(opt.value)}
                    type="button"
                    onClick={() => onUpdate({ time_budget_seconds: opt.value })}
                    className={`rounded-lg border py-1.5 font-mono text-[10px] transition-colors cursor-pointer ${
                      config.time_budget_seconds === opt.value
                        ? "border-white/45 bg-white/15 text-white font-semibold"
                        : "border-white/10 bg-black/50 text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Optional On-Demand Google Lens Reverse Image Search Keys */}
            <div className="rounded-xl border border-sky-400/20 bg-sky-500/[0.04] p-3 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold text-sky-200">
                  <ScanSearch className="h-3.5 w-3.5 text-sky-400" />
                  <span>Google Lens (On-Demand Only)</span>
                </div>
                <span className="rounded border border-sky-400/30 bg-sky-500/15 px-1.5 py-0.2 font-mono text-[9px] text-sky-200">
                  MANUAL
                </span>
              </div>
              <p className="text-[10px] leading-relaxed text-zinc-400">
                Never runs automatically. Add a free SerpApi key (250 exact Google Lens searches/mo, no card) or a Google Cloud Vision key (1,000/mo), or use the $0 browser handoff.
              </p>

              <div className="space-y-1.5">
                <label className="block text-[10px] font-mono text-zinc-300">
                  SerpApi Key (Exact Google Lens)
                </label>
                {hasSavedSerpapiKey ? (
                  <div className="flex items-center justify-between rounded-lg border border-sky-400/30 bg-black/50 px-2.5 py-1.5 font-mono text-[10px] text-sky-200">
                    <span>{maskKey(config.serpapi_api_key)}</span>
                    <button
                      type="button"
                      onClick={() => onUpdate({ serpapi_api_key: "" })}
                      className="text-zinc-400 hover:text-white cursor-pointer"
                      title="Remove SerpApi key"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                ) : (
                  <div className="flex gap-1.5">
                    <input
                      type="password"
                      value={newSerpapiKey}
                      onChange={(e) => setNewSerpapiKey(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && newSerpapiKey.trim()) {
                          e.preventDefault();
                          onUpdate({ serpapi_api_key: newSerpapiKey.trim() });
                          setNewSerpapiKey("");
                        }
                      }}
                      placeholder="SerpApi private_api_key..."
                      className="flex-1 min-w-0 rounded-lg border border-white/12 bg-black/60 px-2 py-1 font-mono text-[10px] text-zinc-100 placeholder:text-zinc-600 focus:border-sky-400/50 focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => {
                        if (!newSerpapiKey.trim()) return;
                        onUpdate({ serpapi_api_key: newSerpapiKey.trim() });
                        setNewSerpapiKey("");
                      }}
                      className="rounded-lg border border-sky-400/35 bg-sky-500/20 px-2 py-1 text-[10px] font-medium text-sky-100 hover:bg-sky-500/30 cursor-pointer"
                    >
                      Save
                    </button>
                  </div>
                )}
              </div>

              <div className="space-y-1.5">
                <label className="block text-[10px] font-mono text-zinc-300">
                  Google Cloud Vision Key (Official WEB_DETECTION)
                </label>
                {hasSavedVisionKey ? (
                  <div className="flex items-center justify-between rounded-lg border border-emerald-400/30 bg-black/50 px-2.5 py-1.5 font-mono text-[10px] text-emerald-200">
                    <span>{maskKey(config.google_vision_api_key)}</span>
                    <button
                      type="button"
                      onClick={() => onUpdate({ google_vision_api_key: "" })}
                      className="text-zinc-400 hover:text-white cursor-pointer"
                      title="Remove Google Cloud Vision key"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                ) : (
                  <div className="flex gap-1.5">
                    <input
                      type="password"
                      value={newVisionKey}
                      onChange={(e) => setNewVisionKey(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && newVisionKey.trim()) {
                          e.preventDefault();
                          onUpdate({ google_vision_api_key: newVisionKey.trim() });
                          setNewVisionKey("");
                        }
                      }}
                      placeholder="AIza... (Cloud Vision API)"
                      className="flex-1 min-w-0 rounded-lg border border-white/12 bg-black/60 px-2 py-1 font-mono text-[10px] text-zinc-100 placeholder:text-zinc-600 focus:border-emerald-400/50 focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => {
                        if (!newVisionKey.trim()) return;
                        onUpdate({ google_vision_api_key: newVisionKey.trim() });
                        setNewVisionKey("");
                      }}
                      className="rounded-lg border border-white/18 bg-white/[0.08] px-2 py-1 text-[10px] font-medium text-zinc-100 hover:bg-white/15 cursor-pointer"
                    >
                      Save
                    </button>
                  </div>
                )}
              </div>
            </div>

            <div className="flex items-center justify-between rounded-xl border border-white/8 bg-black/40 px-3 py-2">
              <div className="pr-3">
                <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-200">
                  <Globe className="h-3.5 w-3.5 text-zinc-400" />
                  <span>Google Search Grounding</span>
                </div>
                <p className="text-[10px] text-zinc-500">Off by default ($0 Free Tier via DuckDuckGo)</p>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={config.enable_search_grounding}
                onClick={() => onUpdate({ enable_search_grounding: !config.enable_search_grounding })}
                className={`relative inline-flex h-5 w-9 shrink-0 rounded-full border transition-colors cursor-pointer ${
                  config.enable_search_grounding
                    ? "border-white/40 bg-white/25"
                    : "border-white/12 bg-zinc-900"
                }`}
              >
                <span
                  className={`inline-block h-3.5 w-3.5 translate-y-0.5 rounded-full transition-transform ${
                    config.enable_search_grounding ? "translate-x-4.5 bg-white" : "translate-x-0.5 bg-zinc-500"
                  }`}
                />
              </button>
            </div>

            <div className="flex items-center justify-end pt-1 border-t border-white/8">
              <button
                type="button"
                onClick={() =>
                  onUpdate({
                    reasoning_model: "gemini-helium",
                    fast_model: "gemini-3.5-flash-lite",
                    fallback_model: "gemini-4-hydrogen",
                    thinking_level: "medium",
                    max_cycles: 1,
                    time_budget_seconds: 60,
                    enable_search_grounding: false,
                    use_paid_api: false,
                  })
                }
                className="flex items-center gap-1 text-[11px] text-zinc-400 hover:text-white cursor-pointer"
              >
                <RotateCcw className="h-3 w-3" />
                <span>Reset defaults</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
