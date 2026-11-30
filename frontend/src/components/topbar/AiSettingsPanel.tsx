import { Globe, KeyRound, Plus, RefreshCw, RotateCcw, SlidersHorizontal, Timer, Trash2, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { StoredAiSettings } from "../../hooks/useModelSettings";
import type { ModelInfo, ThinkingLevel } from "../../types/geoint";

interface AiSettingsPanelProps {
  models: ModelInfo[];
  config: StoredAiSettings;
  refreshingOpenRouter?: boolean;
  onRefreshOpenRouter?: () => void;
  onUpdate: (patch: Partial<StoredAiSettings>) => void;
}

const THINKING_LEVELS: Array<{ value: ThinkingLevel; label: string }> = [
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
  { value: null, label: "Libre" },
];

function maskKey(k: string): string {
  if (k.length <= 10) return "••••••••";
  return `${k.slice(0, 6)}••••${k.slice(-4)}`;
}

export function AiSettingsPanel({
  models,
  config,
  refreshingOpenRouter = false,
  onRefreshOpenRouter,
  onUpdate,
}: AiSettingsPanelProps) {
  const [open, setOpen] = useState(false);
  const [customId, setCustomId] = useState("");
  const [newApiKey, setNewApiKey] = useState("");
  const [newOpenRouterKey, setNewOpenRouterKey] = useState("");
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

  const applyCustomModel = () => {
    const trimmed = customId.trim();
    if (!trimmed) return;
    onUpdate({ reasoning_model: trimmed });
    setCustomId("");
  };

  const addApiKey = () => {
    const trimmed = newApiKey.trim();
    if (!trimmed || config.api_keys.includes(trimmed)) return;
    onUpdate({ api_keys: [...config.api_keys, trimmed] });
    setNewApiKey("");
  };

  const addOpenRouterKey = () => {
    const trimmed = newOpenRouterKey.trim();
    if (!trimmed || config.openrouter_api_keys.includes(trimmed)) return;
    onUpdate({ openrouter_api_keys: [...config.openrouter_api_keys, trimmed] });
    setNewOpenRouterKey("");
  };

  const totalExtraKeys = config.api_keys.length + config.openrouter_api_keys.length;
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
            : "border-white/12 bg-white/[0.04] text-zinc-200 hover:border-white/25 hover:bg-white/[0.08]"
        }`}
      >
        <SlidersHorizontal className="h-3.5 w-3.5 text-zinc-300" />
        <span className="hidden sm:inline">Paramètres IA</span>
        {totalExtraKeys > 0 && (
          <span className="rounded bg-white/12 px-1.5 py-0.2 font-mono text-[9px] text-zinc-200">
            +{totalExtraKeys}
          </span>
        )}
      </button>

      {open && (
        <div className="absolute right-0 top-full z-50 mt-2 w-[410px] max-h-[82vh] overflow-y-auto rounded-2xl ocean-glass p-4">
          <div className="flex items-center justify-between border-b border-white/10 pb-2.5">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-100">
                Paramètres IA &amp; Clés Multi-API
              </h3>
              <p className="text-[11px] text-zinc-400">Persisté localement dans localStorage</p>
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
                <label className="block text-[11px] font-medium text-zinc-300">Modèle principal</label>
                {onRefreshOpenRouter && (
                  <button
                    type="button"
                    onClick={onRefreshOpenRouter}
                    disabled={refreshingOpenRouter}
                    className="flex items-center gap-1 text-[10px] font-mono text-emerald-300 hover:text-emerald-200 disabled:opacity-50 cursor-pointer"
                  >
                    <RefreshCw className={`h-2.5 w-2.5 ${refreshingOpenRouter ? "animate-spin" : ""}`} />
                    <span>Rafraîchir OpenRouter</span>
                  </button>
                )}
              </div>
              <select
                value={models.some((m) => m.id === config.reasoning_model) ? config.reasoning_model : "__custom__"}
                onChange={(e) => e.target.value !== "__custom__" && onUpdate({ reasoning_model: e.target.value })}
                className="w-full rounded-lg border border-white/12 bg-black/70 px-2.5 py-1.5 font-mono text-xs text-zinc-100 focus:border-white/35 focus:outline-none"
              >
                {openRouterFreeModels.length > 0 && (
                  <optgroup label="OpenRouter Vision (Gratuit — 0 €)">
                    {openRouterFreeModels.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.display_name} [Gratuit · OR]
                      </option>
                    ))}
                  </optgroup>
                )}
                {geminiFreeModels.length > 0 && (
                  <optgroup label="Gemini Direct (Gratuit — 0 €)">
                    {geminiFreeModels.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.display_name} [{m.badge_label}]
                      </option>
                    ))}
                  </optgroup>
                )}
                {paidFrontierModels.length > 0 && (
                  <optgroup label="Modèles Frontier (Payant)">
                    {paidFrontierModels.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.display_name} [{m.badge_label}]
                      </option>
                    ))}
                  </optgroup>
                )}
                {!models.some((m) => m.id === config.reasoning_model) && (
                  <option value="__custom__">Personnalisé : {config.reasoning_model}</option>
                )}
              </select>

              <div className="mt-1.5 flex gap-1.5">
                <input
                  type="text"
                  value={customId}
                  onChange={(e) => setCustomId(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && applyCustomModel()}
                  placeholder="ID perso (ex. nvidia/nemotron-3.5-super-vl:free)"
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
                <label className="mb-1 block text-[11px] font-medium text-zinc-300">Modèle rapide</label>
                <input
                  type="text"
                  value={config.fast_model}
                  onChange={(e) => onUpdate({ fast_model: e.target.value })}
                  className="w-full rounded-lg border border-white/12 bg-black/60 px-2 py-1.5 font-mono text-[11px] text-zinc-200 focus:border-white/35 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium text-zinc-300">Modèle secours</label>
                <input
                  type="text"
                  value={config.fallback_model}
                  onChange={(e) => onUpdate({ fallback_model: e.target.value })}
                  className="w-full rounded-lg border border-white/12 bg-black/60 px-2 py-1.5 font-mono text-[11px] text-zinc-200 focus:border-white/35 focus:outline-none"
                />
              </div>
            </div>

            {/* Pool Multi-Clés API OpenRouter */}
            <div className="rounded-xl border border-emerald-400/20 bg-emerald-500/[0.04] p-3 space-y-2">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 text-[11px] font-medium text-emerald-200">
                  <KeyRound className="h-3.5 w-3.5 text-emerald-300" />
                  <span>Clés API OpenRouter (Vision :free &amp; frontier)</span>
                </span>
                <span className="font-mono text-[9px] text-emerald-300/80">Anti-503</span>
              </div>
              <p className="text-[10px] text-zinc-400 leading-snug">
                Clé gratuite sur <span className="font-mono text-zinc-200">openrouter.ai/keys</span>. Sert soit en
                modèle principal, soit en relais automatique dès que Gemini 4 Hydrogen / 3.8-Flash saturent en 503
                (avant <span className="font-mono">flash-lite</span>).
              </p>

              <div className="flex gap-1.5">
                <input
                  type="password"
                  value={newOpenRouterKey}
                  onChange={(e) => setNewOpenRouterKey(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && addOpenRouterKey()}
                  placeholder="sk-or-v1-... (clé OpenRouter)"
                  className="flex-1 rounded-lg border border-white/12 bg-black/70 px-2 py-1 font-mono text-[11px] text-zinc-200 placeholder:text-zinc-600 focus:border-emerald-400/45 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={addOpenRouterKey}
                  disabled={!newOpenRouterKey.trim()}
                  className="flex items-center gap-1 rounded-lg border border-emerald-400/30 bg-emerald-500/15 px-2.5 py-1 text-[11px] font-medium text-emerald-100 hover:bg-emerald-500/25 disabled:opacity-40 cursor-pointer"
                >
                  <Plus className="h-3 w-3" />
                  <span>Ajouter</span>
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

            {/* Pool Multi-Clés API Gemini */}
            <div className="rounded-xl border border-white/10 bg-black/50 p-3 space-y-2">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-200">
                  <KeyRound className="h-3.5 w-3.5 text-zinc-300" />
                  <span>Pool Multi-Clés API Gemini</span>
                </span>
                <span className="font-mono text-[9px] text-zinc-400">Handoff auto</span>
              </div>
              <p className="text-[10px] text-zinc-400 leading-snug">
                En mode hybride, Gemini Flash-Lite garde l&apos;extraction forensique ultra-rapide pendant que le
                raisonnement bascule sur OpenRouter ou Hydrogen.
              </p>

              <div className="flex gap-1.5">
                <input
                  type="password"
                  value={newApiKey}
                  onChange={(e) => setNewApiKey(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && addApiKey()}
                  placeholder="AIzaSy... (clé supplémentaire)"
                  className="flex-1 rounded-lg border border-white/12 bg-black/70 px-2 py-1 font-mono text-[11px] text-zinc-200 placeholder:text-zinc-600 focus:border-white/35 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={addApiKey}
                  disabled={!newApiKey.trim()}
                  className="flex items-center gap-1 rounded-lg border border-white/20 bg-white/10 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-white/18 disabled:opacity-40 cursor-pointer"
                >
                  <Plus className="h-3 w-3" />
                  <span>Ajouter</span>
                </button>
              </div>

              {config.api_keys.length > 0 && (
                <div className="space-y-1 pt-1">
                  {config.api_keys.map((k, idx) => (
                    <div
                      key={`${idx}-${k.slice(-4)}`}
                      className="flex items-center justify-between rounded-lg border border-white/8 bg-white/[0.03] px-2 py-1 font-mono text-[10px]"
                    >
                      <span className="text-zinc-300">
                        Clé #{idx + 1} · {maskKey(k)}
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
            </div>

            <div>
              <label className="mb-1.5 block text-[11px] font-medium text-zinc-300">
                Niveau de réflexion par défaut
              </label>
              <div className="grid grid-cols-4 gap-1.5">
                {THINKING_LEVELS.map((lvl) => (
                  <button
                    key={lvl.value}
                    type="button"
                    onClick={() => onUpdate({ thinking_level: lvl.value })}
                    className={`rounded-lg border py-1.5 font-mono text-[11px] transition-colors cursor-pointer ${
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
                <span>Durée par défaut d&apos;un cycle</span>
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

            <div className="flex items-center justify-between rounded-xl border border-white/8 bg-black/40 px-3 py-2">
              <div className="pr-3">
                <div className="flex items-center gap-1.5 text-[11px] font-medium text-zinc-200">
                  <Globe className="h-3.5 w-3.5 text-zinc-400" />
                  <span>Google Search Grounding</span>
                </div>
                <p className="text-[10px] text-zinc-500">Off par défaut (0 € via DuckDuckGo)</p>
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
                    reasoning_model: "gemini-4-hydrogen",
                    fast_model: "gemini-3.5-flash-lite",
                    fallback_model: "gemini-3.8-flash",
                    thinking_level: "medium",
                    max_cycles: 1,
                    time_budget_seconds: 60,
                    enable_search_grounding: false,
                  })
                }
                className="flex items-center gap-1 text-[11px] text-zinc-400 hover:text-white cursor-pointer"
              >
                <RotateCcw className="h-3 w-3" />
                <span>Réinitialiser défauts</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
