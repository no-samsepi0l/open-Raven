import { Activity, Columns2, Target } from "lucide-react";
import { useEffect, useState } from "react";
import type {
  DrilldownPayload,
  FinalVerdict,
  GeoCandidate,
  InvestigationStatus,
  ModelConfigOverride,
  SSEEvent,
  ThinkingLevel,
  VisualVerificationResult,
} from "../../types/geoint";
import { LiveAgentFeed } from "./LiveAgentFeed";
import { ResultsPanel } from "./ResultsPanel";
import { VisualComparator } from "./VisualComparator";

interface FeedAndComparePanelProps {
  status: InvestigationStatus;
  events: SSEEvent[];
  targetImageUrl: string | null;
  candidates: GeoCandidate[];
  verifications: VisualVerificationResult[];
  verdict: FinalVerdict | null;
  selectedClueId: string | null;
  selectedCandidateId: string | null;
  defaultThinking: ThinkingLevel;
  defaultTimeBudget: number | null;
  modelOverride: ModelConfigOverride;
  onSelectClue: (clueId: string) => void;
  onSelectCandidate: (candidateId: string) => void;
  onDrilldown: (payload: DrilldownPayload) => void;
}

export function FeedAndComparePanel({
  status,
  events,
  targetImageUrl,
  candidates,
  verifications,
  verdict,
  selectedClueId,
  selectedCandidateId,
  defaultThinking,
  defaultTimeBudget,
  modelOverride,
  onSelectClue,
  onSelectCandidate,
  onDrilldown,
}: FeedAndComparePanelProps) {
  const [activeTab, setActiveTab] = useState<"results" | "feed" | "compare">("feed");

  // Bascule automatiquement sur l'onglet clair "Résultats" dès que le verdict final est prêt
  useEffect(() => {
    if (status === "completed" && verdict) {
      setActiveTab("results");
    } else if (status === "running" && events.length <= 2) {
      setActiveTab("feed");
    }
  }, [status, verdict, events.length]);

  const handleOpenComparator = (candidateId: string) => {
    onSelectCandidate(candidateId);
    setActiveTab("compare");
  };

  return (
    <aside className="flex h-full flex-col border-l border-white/[0.07] bg-[#050507]">
      <div className="grid grid-cols-3 border-b border-white/[0.07] bg-black px-1.5 pt-1.5 gap-1">
        <button
          type="button"
          onClick={() => setActiveTab("results")}
          className={`flex items-center justify-center gap-1 rounded-t-md border-b-2 px-2 py-1.5 text-[11px] font-medium transition-colors cursor-pointer ${
            activeTab === "results"
              ? "border-emerald-500 text-emerald-400 bg-[#0b0b0e]"
              : "border-transparent text-zinc-500 hover:text-zinc-200"
          }`}
        >
          <Target className="h-3.5 w-3.5" />
          <span>Résultats</span>
        </button>

        <button
          type="button"
          onClick={() => setActiveTab("feed")}
          className={`flex items-center justify-center gap-1 rounded-t-md border-b-2 px-2 py-1.5 text-[11px] font-medium transition-colors cursor-pointer ${
            activeTab === "feed"
              ? "border-orange-500 text-orange-400 bg-[#0b0b0e]"
              : "border-transparent text-zinc-500 hover:text-zinc-200"
          }`}
        >
          <Activity className="h-3.5 w-3.5" />
          <span>Live Feed</span>
          {events.length > 0 && (
            <span className="rounded bg-white/8 px-1 font-mono text-[9px] text-zinc-400">
              {events.length}
            </span>
          )}
        </button>

        <button
          type="button"
          onClick={() => setActiveTab("compare")}
          className={`flex items-center justify-center gap-1 rounded-t-md border-b-2 px-2 py-1.5 text-[11px] font-medium transition-colors cursor-pointer ${
            activeTab === "compare"
              ? "border-red-500 text-red-400 bg-[#0b0b0e]"
              : "border-transparent text-zinc-500 hover:text-zinc-200"
          }`}
        >
          <Columns2 className="h-3.5 w-3.5" />
          <span>Visuel</span>
          {verifications.length > 0 && (
            <span className="rounded bg-emerald-500/20 px-1 font-mono text-[9px] text-emerald-400">
              {verifications.length}
            </span>
          )}
        </button>
      </div>

      {activeTab === "results" && (
        <ResultsPanel
          status={status}
          verdict={verdict}
          candidates={candidates}
          verifications={verifications}
          selectedCandidateId={selectedCandidateId}
          defaultThinking={defaultThinking}
          defaultTimeBudget={defaultTimeBudget}
          modelOverride={modelOverride}
          onSelectCandidate={onSelectCandidate}
          onOpenComparator={handleOpenComparator}
          onDrilldown={onDrilldown}
        />
      )}

      {activeTab === "feed" && (
        <LiveAgentFeed
          events={events}
          selectedClueId={selectedClueId}
          onSelectClue={onSelectClue}
          onSelectCandidate={handleOpenComparator}
        />
      )}

      {activeTab === "compare" && (
        <VisualComparator
          targetImageUrl={targetImageUrl}
          candidates={candidates}
          verifications={verifications}
          selectedCandidateId={selectedCandidateId}
          onSelectCandidate={onSelectCandidate}
        />
      )}
    </aside>
  );
}
