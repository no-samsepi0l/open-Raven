import { useCallback, useEffect, useMemo, useState } from "react";
import { LOCAL_STORAGE_KEYS } from "../config";
import { fetchModels, fetchOpenRouterModels, fetchProvidersStatus } from "../services/api";
import type {
  ModelConfigOverride,
  ModelInfo,
  ProviderStatusItem,
  ResolvedModelConfig,
  ThinkingLevel,
} from "../types/geoint";

export interface StoredAiSettings extends ResolvedModelConfig {
  use_paid_api: boolean;
  api_keys: string[];
  paid_api_key: string;
  openrouter_api_keys: string[];
  serpapi_api_key: string;
  google_vision_api_key: string;
  migrated_helium_v1?: boolean;
  migrated_helium_fast_v2?: boolean;
}

const FALLBACK_CONFIG: StoredAiSettings = {
  reasoning_model: "gemini-helium",
  fast_model: "gemini-helium",
  fallback_model: "gemini-4-hydrogen",
  thinking_level: "medium",
  max_cycles: 2,
  max_candidates: 3,
  enable_search_grounding: false,
  time_budget_seconds: null,
  use_paid_api: false,
  api_keys: [],
  paid_api_key: "",
  openrouter_api_keys: [],
  serpapi_api_key: "",
  google_vision_api_key: "",
  migrated_helium_v1: true,
  migrated_helium_fast_v2: true,
};

function splitApiKeys(raw: string | string[] | undefined): string[] {
  if (!raw) return [];
  const items = Array.isArray(raw) ? raw : [raw];
  const out: string[] = [];
  for (const item of items) {
    if (typeof item !== "string") continue;
    for (const token of item.split(/[\s,;]+/)) {
      const cleaned = token.trim().replace(/^['"]+|['"]+$/g, "");
      if (cleaned && !out.includes(cleaned)) {
        out.push(cleaned);
      }
    }
  }
  return out;
}

function readStoredConfig(): Partial<StoredAiSettings> {
  try {
    const raw = window.localStorage.getItem(LOCAL_STORAGE_KEYS.aiSettings);
    if (!raw) return {};
    return JSON.parse(raw) as Partial<StoredAiSettings>;
  } catch {
    return {};
  }
}

function saveStoredConfig(cfg: StoredAiSettings): void {
  try {
    window.localStorage.setItem(LOCAL_STORAGE_KEYS.aiSettings, JSON.stringify(cfg));
  } catch {
    // ignore storage quota errors
  }
}

export function useModelSettings() {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [rawProviders, setRawProviders] = useState<ProviderStatusItem[]>([]);
  const [backendOnline, setBackendOnline] = useState<boolean>(true);
  const [refreshingOpenRouter, setRefreshingOpenRouter] = useState<boolean>(false);
  const [config, setConfig] = useState<StoredAiSettings>(() => {
    const stored = readStoredConfig();
    const shouldUpgradeDefaultToHelium =
      !stored.migrated_helium_v1 &&
      !stored.use_paid_api &&
      stored.reasoning_model === "gemini-4-hydrogen" &&
      (stored.fallback_model === "gemini-3.8-flash" || !stored.fallback_model);
    const shouldUpgradeFastToHelium =
      !stored.migrated_helium_fast_v2 &&
      (!stored.fast_model || stored.fast_model === "gemini-3.5-flash-lite");
    const merged: StoredAiSettings = {
      ...FALLBACK_CONFIG,
      ...stored,
      reasoning_model: shouldUpgradeDefaultToHelium
        ? "gemini-helium"
        : stored.reasoning_model || FALLBACK_CONFIG.reasoning_model,
      fast_model: shouldUpgradeFastToHelium
        ? "gemini-helium"
        : stored.fast_model || FALLBACK_CONFIG.fast_model,
      fallback_model: shouldUpgradeDefaultToHelium
        ? "gemini-4-hydrogen"
        : stored.fallback_model || FALLBACK_CONFIG.fallback_model,
      use_paid_api: Boolean(stored.use_paid_api),
      api_keys: splitApiKeys(Array.isArray(stored.api_keys) ? stored.api_keys : []),
      paid_api_key: typeof stored.paid_api_key === "string" ? stored.paid_api_key : "",
      openrouter_api_keys: splitApiKeys(
        Array.isArray(stored.openrouter_api_keys) ? stored.openrouter_api_keys : []
      ),
      serpapi_api_key: typeof stored.serpapi_api_key === "string" ? stored.serpapi_api_key : "",
      google_vision_api_key:
        typeof stored.google_vision_api_key === "string" ? stored.google_vision_api_key : "",
      migrated_helium_v1: true,
      migrated_helium_fast_v2: true,
    };
    if (shouldUpgradeDefaultToHelium || shouldUpgradeFastToHelium) {
      saveStoredConfig(merged);
    }
    return merged;
  });

  const refreshMetadata = useCallback(async () => {
    try {
      const [modelsRes, providersRes] = await Promise.all([fetchModels(), fetchProvidersStatus()]);
      setModels(modelsRes.models);
      setRawProviders(providersRes.providers);
      setBackendOnline(true);

      const stored = readStoredConfig();
      if (Object.keys(stored).length === 0) {
        const merged: StoredAiSettings = {
          ...modelsRes.defaults,
          use_paid_api: Boolean(modelsRes.defaults.use_paid_api),
          api_keys: [],
          paid_api_key: "",
          openrouter_api_keys: [],
          serpapi_api_key: "",
          google_vision_api_key: "",
        };
        setConfig(merged);
        saveStoredConfig(merged);
      }
    } catch {
      setBackendOnline(false);
    }
  }, []);

  const refreshOpenRouterCatalog = useCallback(async () => {
    setRefreshingOpenRouter(true);
    try {
      const res = await fetchOpenRouterModels(true);
      setModels(res.models);
      setBackendOnline(true);
    } catch {
      // keep existing catalog on transient failure
    } finally {
      setRefreshingOpenRouter(false);
    }
  }, []);

  useEffect(() => {
    void refreshMetadata();
    const timer = window.setInterval(() => {
      void refreshMetadata();
    }, 30000);
    return () => window.clearInterval(timer);
  }, [refreshMetadata]);

  const providers = useMemo<ProviderStatusItem[]>(() => {
    const uiGeminiCount = splitApiKeys(config.api_keys).length;
    const hasUiPaidGemini = config.paid_api_key.trim().length > 0;
    const uiOrCount = splitApiKeys(config.openrouter_api_keys).length;
    const hasUiSerpapi = config.serpapi_api_key.trim().length > 0;
    const hasUiVision = config.google_vision_api_key.trim().length > 0;
    return rawProviders.map((item) => {
      if (item.id === "google_lens" && (hasUiSerpapi || hasUiVision)) {
        const sources: string[] = [];
        if (hasUiSerpapi) sources.push("SerpApi Google Lens (UI)");
        if (hasUiVision) sources.push("Google Cloud Vision (UI)");
        return {
          ...item,
          status: "ready",
          configured: true,
          detail: `Ready on-demand (${sources.join(" + ")})`,
        };
      }
      if (item.id === "openrouter" && uiOrCount > 0) {
        if (!item.configured) {
          return {
            ...item,
            status: "ready",
            configured: true,
            detail: `Active (${uiOrCount} UI key${uiOrCount > 1 ? "s" : ""} · Vision :free & frontier, anti-503 relay)`,
          };
        }
        return {
          ...item,
          detail: `${item.detail} + ${uiOrCount} UI key${uiOrCount > 1 ? "s" : ""}`,
        };
      }
      if (item.id === "gemini") {
        if (!item.configured && (uiGeminiCount > 0 || hasUiPaidGemini)) {
          const parts: string[] = [];
          if (uiGeminiCount > 0) parts.push(`${uiGeminiCount} Free UI key${uiGeminiCount > 1 ? "s" : ""}`);
          if (hasUiPaidGemini) parts.push("Paid Tier 1 Key (UI)");
          return {
            ...item,
            status: "ready",
            configured: true,
            detail: `Active (${parts.join(" + ")})`,
          };
        }
        if (item.configured && (uiGeminiCount > 0 || (hasUiPaidGemini && !item.detail.includes("Tier 1")))) {
          const extras: string[] = [];
          if (uiGeminiCount > 0) extras.push(`${uiGeminiCount} UI key${uiGeminiCount > 1 ? "s" : ""}`);
          if (hasUiPaidGemini && !item.detail.includes("Tier 1")) extras.push("Paid Tier 1 Key (UI)");
          return {
            ...item,
            detail: `${item.detail} + ${extras.join(" + ")}`,
          };
        }
      }
      return item;
    });
  }, [
    rawProviders,
    config.api_keys,
    config.paid_api_key,
    config.openrouter_api_keys,
    config.serpapi_api_key,
    config.google_vision_api_key,
  ]);

  const updateConfig = useCallback((patch: Partial<StoredAiSettings>) => {
    setConfig((prev) => {
      const next: StoredAiSettings = {
        ...prev,
        ...patch,
        max_cycles: Math.min(3, Math.max(1, patch.max_cycles ?? prev.max_cycles)),
        thinking_level: (patch.thinking_level ?? prev.thinking_level) as ThinkingLevel,
        use_paid_api: patch.use_paid_api !== undefined ? Boolean(patch.use_paid_api) : prev.use_paid_api,
        api_keys: patch.api_keys !== undefined ? splitApiKeys(patch.api_keys) : prev.api_keys,
        paid_api_key: patch.paid_api_key !== undefined ? patch.paid_api_key : prev.paid_api_key,
        openrouter_api_keys:
          patch.openrouter_api_keys !== undefined
            ? splitApiKeys(patch.openrouter_api_keys)
            : prev.openrouter_api_keys,
        serpapi_api_key:
          patch.serpapi_api_key !== undefined ? patch.serpapi_api_key : prev.serpapi_api_key,
        google_vision_api_key:
          patch.google_vision_api_key !== undefined
            ? patch.google_vision_api_key
            : prev.google_vision_api_key,
      };
      saveStoredConfig(next);
      return next;
    });
  }, []);

  const toOverridePayload = useCallback((): ModelConfigOverride => {
    const cleanKeys = splitApiKeys(config.api_keys);
    const cleanPaidKey = config.paid_api_key.trim();
    const cleanOrKeys = splitApiKeys(config.openrouter_api_keys);
    return {
      reasoning_model: config.reasoning_model.trim() || FALLBACK_CONFIG.reasoning_model,
      fast_model: config.fast_model.trim() || FALLBACK_CONFIG.fast_model,
      fallback_model: config.fallback_model.trim() || FALLBACK_CONFIG.fallback_model,
      thinking_level: config.thinking_level,
      max_cycles: config.max_cycles,
      enable_search_grounding: config.enable_search_grounding,
      time_budget_seconds: config.time_budget_seconds,
      use_paid_api: config.use_paid_api,
      api_keys: cleanKeys.length > 0 ? cleanKeys : undefined,
      paid_api_key: cleanPaidKey ? cleanPaidKey : undefined,
      openrouter_api_keys: cleanOrKeys.length > 0 ? cleanOrKeys : undefined,
    };
  }, [config]);

  return {
    models,
    providers,
    backendOnline,
    refreshingOpenRouter,
    config,
    updateConfig,
    toOverridePayload,
    refreshMetadata,
    refreshOpenRouterCatalog,
  };
}
