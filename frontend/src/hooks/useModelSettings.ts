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
  api_keys: string[];
  openrouter_api_keys: string[];
}

const FALLBACK_CONFIG: StoredAiSettings = {
  reasoning_model: "gemini-4-hydrogen",
  fast_model: "gemini-3.5-flash-lite",
  fallback_model: "gemini-3.8-flash",
  thinking_level: "medium",
  max_cycles: 2,
  max_candidates: 3,
  enable_search_grounding: false,
  time_budget_seconds: null,
  api_keys: [],
  openrouter_api_keys: [],
};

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
    return {
      ...FALLBACK_CONFIG,
      ...stored,
      api_keys: Array.isArray(stored.api_keys) ? stored.api_keys : [],
      openrouter_api_keys: Array.isArray(stored.openrouter_api_keys) ? stored.openrouter_api_keys : [],
    };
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
          api_keys: [],
          openrouter_api_keys: [],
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
    const uiGeminiCount = config.api_keys.map((k) => k.trim()).filter(Boolean).length;
    const uiOrCount = config.openrouter_api_keys.map((k) => k.trim()).filter(Boolean).length;
    return rawProviders.map((item) => {
      if (item.id === "openrouter" && uiOrCount > 0 && !item.configured) {
        return {
          ...item,
          status: "ready",
          configured: true,
          detail: `Actif (${uiOrCount} clé${uiOrCount > 1 ? "s" : ""} UI · Vision :free & frontier, relais anti-503)`,
        };
      }
      if (item.id === "gemini" && uiGeminiCount > 0 && !item.configured) {
        return {
          ...item,
          status: "ready",
          configured: true,
          detail: `Actif (${uiGeminiCount} clé${uiGeminiCount > 1 ? "s" : ""} UI)`,
        };
      }
      return item;
    });
  }, [rawProviders, config.api_keys, config.openrouter_api_keys]);

  const updateConfig = useCallback((patch: Partial<StoredAiSettings>) => {
    setConfig((prev) => {
      const next: StoredAiSettings = {
        ...prev,
        ...patch,
        max_cycles: Math.min(3, Math.max(1, patch.max_cycles ?? prev.max_cycles)),
        thinking_level: (patch.thinking_level ?? prev.thinking_level) as ThinkingLevel,
        api_keys: patch.api_keys !== undefined ? patch.api_keys : prev.api_keys,
        openrouter_api_keys:
          patch.openrouter_api_keys !== undefined
            ? patch.openrouter_api_keys
            : prev.openrouter_api_keys,
      };
      saveStoredConfig(next);
      return next;
    });
  }, []);

  const toOverridePayload = useCallback((): ModelConfigOverride => {
    const cleanKeys = config.api_keys.map((k) => k.trim()).filter(Boolean);
    const cleanOrKeys = config.openrouter_api_keys.map((k) => k.trim()).filter(Boolean);
    return {
      reasoning_model: config.reasoning_model.trim() || FALLBACK_CONFIG.reasoning_model,
      fast_model: config.fast_model.trim() || FALLBACK_CONFIG.fast_model,
      fallback_model: config.fallback_model.trim() || FALLBACK_CONFIG.fallback_model,
      thinking_level: config.thinking_level,
      max_cycles: config.max_cycles,
      enable_search_grounding: config.enable_search_grounding,
      time_budget_seconds: config.time_budget_seconds,
      api_keys: cleanKeys.length > 0 ? cleanKeys : undefined,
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
