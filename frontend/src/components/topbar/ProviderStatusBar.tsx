import type { ProviderStatusItem } from "../../types/geoint";

interface ProviderStatusBarProps {
  providers: ProviderStatusItem[];
  backendOnline: boolean;
}

const SHORT_LABELS: Record<ProviderStatusItem["id"], string> = {
  gemini: "Gemini",
  openrouter: "OpenRouter",
  duckduckgo: "DDG",
  osm_overpass: "OSM",
  panoramax: "Panoramax",
  kartaview: "KartaView",
  mapillary: "Mapillary",
  wikimedia: "Wiki",
  geograph: "Geograph",
  google_lens: "Lens",
  streetlevel_plugin: "StreetLvl",
  local_pytorch_vpr: "PyTorch",
};

function dotColor(status: ProviderStatusItem["status"]): string {
  switch (status) {
    case "ready":
      return "bg-emerald-400/90";
    case "degraded":
      return "bg-orange-400/90";
    case "error":
      return "bg-red-500";
    default:
      return "bg-zinc-600";
  }
}

export function ProviderStatusBar({ providers, backendOnline }: ProviderStatusBarProps) {
  if (!backendOnline) {
    return (
      <div className="hidden xl:flex items-center gap-1.5 rounded-lg border border-white/12 bg-white/[0.04] px-2.5 py-1 text-[11px] font-mono text-zinc-400">
        <span className="h-1.5 w-1.5 rounded-full bg-orange-400 animate-pulse" />
        <span>BACKEND OFFLINE</span>
      </div>
    );
  }

  return (
    <div className="hidden xl:flex items-center gap-1 rounded-lg border border-white/8 bg-white/[0.03] px-2 py-1">
      {providers.map((p) => (
        <div
          key={p.id}
          title={`${p.name} — ${p.detail}`}
          className="flex items-center gap-1.5 rounded px-1.5 py-0.5 text-[10px] font-mono text-zinc-300 hover:bg-white/[0.06] transition-colors cursor-default"
        >
          <span className={`h-1.5 w-1.5 rounded-full ${dotColor(p.status)}`} />
          <span className={p.status === "disabled" ? "text-zinc-600" : "text-zinc-300"}>
            {SHORT_LABELS[p.id] ?? p.name}
          </span>
        </div>
      ))}
    </div>
  );
}
