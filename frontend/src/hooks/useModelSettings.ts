import { useCallback, useEffect, useState } from "react";
import { LOCAL_STORAGE_KEYS } from "../config";
import { fetchModels, fetchProvidersStatus } from "../services/api";
import type {
  ModelConfigOverride,
  ModelInfo,
  ProviderStatusItem,
  ResolvedModelConfig,
  ThinkingLevel,
} from "../types/geoint";

export interface StoredAiSettings extends ResolvedModelConfig {
  api_keys: string[];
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
  const [providers, setProviders] = useState<ProviderStatusItem[]>([]);
  const [backendOnline, setBackendOnline] = useState<boolean>(true);
  const [config, setConfig] = useState<StoredAiSettings>(() => ({
    ...FALLBACK_CONFIG,
    ...readStoredConfig(),
  }));

  const refreshMetadata = useCallback(async () => {
    try {
      const [modelsRes, providersRes] = await Promise.all([fetchModels(), fetchProvidersStatus()]);
      setModels(modelsRes.models);
      setProviders(providersRes.providers);
      setBackendOnline(true);

      const stored = readStoredConfig();
      if (Object.keys(stored).length === 0) {
        const merged: StoredAiSettings = { ...modelsRes.defaults, api_keys: [] };
        setConfig(merged);
        saveStoredConfig(merged);
      }
    } catch {
      setBackendOnline(false);
    }
  }, []);

  useEffect(() => {
    void refreshMetadata();
    const timer = window.setInterval(() => {
      void refreshMetadata();
    }, 30000);
    return () => window.clearInterval(timer);
  }, [refreshMetadata]);

  const updateConfig = useCallback((patch: Partial<StoredAiSettings>) => {
    setConfig((prev) => {
      const next: StoredAiSettings = {
        ...prev,
        ...patch,
        max_cycles: Math.min(3, Math.max(1, patch.max_cycles ?? prev.max_cycles)),
        thinking_level: (patch.thinking_level ?? prev.thinking_level) as ThinkingLevel,
        api_keys: patch.api_keys !== undefined ? patch.api_keys : prev.api_keys,
      };
      saveStoredConfig(next);
      return next;
    });
  }, []);

  const toOverridePayload = useCallback((): ModelConfigOverride => {
    const cleanKeys = config.api_keys.map((k) => k.trim()).filter(Boolean);
    return {
      reasoning_model: config.reasoning_model.trim() || FALLBACK_CONFIG.reasoning_model,
      fast_model: config.fast_model.trim() || FALLBACK_CONFIG.fast_model,
      fallback_model: config.fallback_model.trim() || FALLBACK_CONFIG.fallback_model,
      thinking_level: config.thinking_level,
      max_cycles: config.max_cycles,
      enable_search_grounding: config.enable_search_grounding,
      time_budget_seconds: config.time_budget_seconds,
      api_keys: cleanKeys.length > 0 ? cleanKeys : undefined,
    };
  }, [config]);

  return {
    models,
    providers,
    backendOnline,
    config,
    updateConfig,
    toOverridePayload,
    refreshMetadata,
  };
}
