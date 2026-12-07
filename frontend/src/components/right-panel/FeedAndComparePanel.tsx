import { Activity, Columns2 } from "lucide-react";
import { useState } from "react";
import type {
  AdversarialAuditReport,
  CausalSceneReconstruction,
  FinalVerdict,
  GeoCandidate,
  GeoZone,
  InvestigationStatus,
  NeuralGeoCluster,
  ReverseImageSample,
  SSEEvent,
  VisualVerificationResult,
} from "../../types/geoint";
import { LiveAgentFeed } from "./LiveAgentFeed";
import { VisualComparator } from "./VisualComparator";

interface FeedAndComparePanelProps {
  status: InvestigationStatus;
  currentCycle: number;
  events: SSEEvent[];
  targetImageUrl: string | null;
  zoneHistory: GeoZone[];
  candidates: GeoCandidate[];
  verifications: VisualVerificationResult[];
  adversarialAudits: AdversarialAuditReport[];
  causalScene?: CausalSceneReconstruction | null;
  neuralGeoClusters?: NeuralGeoCluster[];
  reverseSamples: ReverseImageSample[];
  verdict: FinalVerdict | null;
  selectedClueId: string | null;
  selectedCandidateId: string | null;
  onSelectClue: (clueId: string) => void;
  onSelectCandidate: (candidateId: string) => void;
  onDecideReverseSample: (sampleId: string, decision: "pending" | "confirmed" | "rejected") => void;
}

export function FeedAndComparePanel({
  status,
  currentCycle,
  events,
  targetImageUrl,
  zoneHistory,
  candidates,
  verifications,
  adversarialAudits,
  reverseSamples,
  verdict,
  selectedClueId,
  selectedCandidateId,
  onSelectClue,
  onSelectCandidate,
  onDecideReverseSample,
}: FeedAndComparePanelProps) {
  const [activeTab, setActiveTab] = useState<"feed" | "compare">("feed");

  const handleOpenComparator = (candidateId: string) => {
    onSelectCandidate(candidateId);
    setActiveTab("compare");
  };

  return (
    <aside className="flex h-full flex-col border-l border-white/10 raven-glass-subtle">
      <div className="grid grid-cols-2 border-b border-white/10 bg-black/70 px-2 pt-2 gap-1.5">
        <button
          type="button"
          onClick={() => setActiveTab("feed")}
          className={`flex items-center justify-center gap-1.5 rounded-t-lg border-b-2 px-2.5 py-2 text-xs font-medium transition-colors cursor-pointer ${
            activeTab === "feed"
              ? "border-white text-white bg-white/[0.06]"
              : "border-transparent text-zinc-400 hover:text-zinc-200"
          }`}
        >
          <Activity className="h-3.5 w-3.5" />
          <span>Live Feed</span>
          {events.length > 0 && (
            <span className="rounded bg-white/10 px-1.5 py-0.2 font-mono text-[9px] text-zinc-300">
              {events.length}
            </span>
          )}
        </button>

        <button
          type="button"
          onClick={() => setActiveTab("compare")}
          className={`flex items-center justify-center gap-1.5 rounded-t-lg border-b-2 px-2.5 py-2 text-xs font-medium transition-colors cursor-pointer ${
            activeTab === "compare"
              ? "border-white text-white bg-white/[0.06]"
              : "border-transparent text-zinc-400 hover:text-zinc-200"
          }`}
        >
          <Columns2 className="h-3.5 w-3.5" />
          <span>Visual</span>
          {candidates.length > 0 && (
            <span className="rounded bg-white/12 px-1.5 py-0.2 font-mono text-[9px] text-zinc-200">
              C{Math.max(...candidates.map((c) => c.cycle))}
            </span>
          )}
        </button>
      </div>

      {activeTab === "feed" ? (
        <LiveAgentFeed
          events={events}
          selectedClueId={selectedClueId}
          onSelectClue={onSelectClue}
          onSelectCandidate={handleOpenComparator}
        />
      ) : (
        <VisualComparator
          status={status}
          currentCycle={currentCycle}
          targetImageUrl={targetImageUrl}
          zoneHistory={zoneHistory}
          candidates={candidates}
          verifications={verifications}
          adversarialAudits={adversarialAudits}
          reverseSamples={reverseSamples}
          verdict={verdict}
          selectedCandidateId={selectedCandidateId}
          onSelectCandidate={onSelectCandidate}
          onDecideReverseSample={onDecideReverseSample}
        />
      )}
    </aside>
  );
}
