import { useRef, useState } from "react";
import { AgentGraphModal } from "./components/agents/AgentGraphModal";
import { DossierPanel } from "./components/left-panel/DossierPanel";
import { TacticalGlobeMap } from "./components/map/TacticalGlobeMap";
import { GoogleLensModal } from "./components/modals/GoogleLensModal";
import { PhotoCropModal } from "./components/modals/PhotoCropModal";
import { FeedAndComparePanel } from "./components/right-panel/FeedAndComparePanel";
import { TopBar } from "./components/topbar/TopBar";
import { useInvestigation } from "./hooks/useInvestigation";
import { useModelSettings } from "./hooks/useModelSettings";
import { useResizablePanels } from "./hooks/useResizablePanels";
import type { PhotoProximityRelation } from "./types/geoint";

type CropQueueState =
  | { kind: "primary_stack"; files: File[]; defaultProximity: PhotoProximityRelation }
  | { kind: "extra_photo"; files: File[]; proximity: PhotoProximityRelation }
  | { kind: "recrop_primary"; files: File[] };

export function App() {
  const {
    models,
    providers,
    backendOnline,
    refreshingOpenRouter,
    config,
    updateConfig,
    toOverridePayload,
    refreshOpenRouterCatalog,
  } = useModelSettings();
  const {
    state,
    pendingFile,
    specificSearchMode,
    setSpecificSearchMode,
    predefinedArea,
    setPredefinedArea,
    stageFilesForCycle1,
    addAdditionalPhoto,
    setAdditionalPhotoProximity,
    deleteAdditionalPhoto,
    launchCycle1,
    runNextCycle,
    stepBackCycle,
    retryCycle,
    dismissWorkflowError,
    mergeReverseSamples,
    setReverseSampleDecision,
    lockFinalResult,
    cancel,
    selectedClueId,
    setSelectedClueId,
    selectedCandidateId,
    setSelectedCandidateId,
  } = useInvestigation();
  const { leftWidth, rightWidth, startResizeLeft, startResizeRight } = useResizablePanels();

  // Right panel is hidden by default for a clean tactical interface
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [agentGraphOpen, setAgentGraphOpen] = useState(false);
  const [cropQueue, setCropQueue] = useState<CropQueueState | null>(null);
  const [googleLensTarget, setGoogleLensTarget] = useState<{
    imageUrl: string;
    filename: string | null;
    isPrimary: boolean;
  } | null>(null);
  const originalPrimaryFileRef = useRef<File | null>(null);
  const lastPrimaryProximityRef = useRef<PhotoProximityRelation>("exact_spot");

  const handleRequestUploadFiles = (files: File[], defaultProximity: PhotoProximityRelation) => {
    if (files.length === 0) return;
    originalPrimaryFileRef.current = files[0];
    lastPrimaryProximityRef.current = defaultProximity;
    setCropQueue({ kind: "primary_stack", files, defaultProximity });
  };

  const handleRequestAddExtra = (file: File, proximity: PhotoProximityRelation) => {
    setCropQueue((prev) =>
      prev && prev.kind === "extra_photo"
        ? { ...prev, files: [...prev.files, file] }
        : { kind: "extra_photo", files: [file], proximity }
    );
  };

  const handleRequestRecropPrimary = () => {
    const src = originalPrimaryFileRef.current ?? pendingFile;
    if (!src) return;
    setCropQueue({ kind: "recrop_primary", files: [src] });
  };

  const handleCropComplete = (croppedFiles: File[]) => {
    const active = cropQueue;
    setCropQueue(null);
    if (!active || croppedFiles.length === 0) return;

    if (active.kind === "primary_stack") {
      stageFilesForCycle1(croppedFiles, active.defaultProximity);
    } else if (active.kind === "extra_photo") {
      for (const f of croppedFiles) {
        void addAdditionalPhoto(f, active.proximity);
      }
    } else if (active.kind === "recrop_primary") {
      stageFilesForCycle1([croppedFiles[0]], lastPrimaryProximityRef.current);
    }
  };

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-black text-zinc-100">
      <TopBar
        models={models}
        providers={providers}
        backendOnline={backendOnline}
        refreshingOpenRouter={refreshingOpenRouter}
        config={config}
        runtimeActiveModel={state.activeModel}
        status={state.status}
        investigationId={state.investigationId}
        drawerOpen={drawerOpen}
        onToggleDrawer={() => setDrawerOpen((o) => !o)}
        onOpenAgentGraph={() => setAgentGraphOpen(true)}
        onUpdateConfig={updateConfig}
        onRefreshOpenRouter={() => void refreshOpenRouterCatalog()}
        onCancel={() => void cancel()}
      />

      <main className="relative flex flex-1 min-h-0 w-full overflow-hidden">
        <div style={{ width: leftWidth }} className="h-full shrink-0">
          <DossierPanel
            imageUrl={state.imageUrl}
            filename={state.filename}
            additionalPhotos={state.additionalPhotos}
            status={state.status}
            exif={state.exif}
            clues={state.clues}
            causalScene={state.causalScene}
            neuralGeoClusters={state.neuralGeoClusters}
            convergenceSummary={state.convergenceSummary}
            selectedClueId={selectedClueId}
            onSelectClue={setSelectedClueId}
            onUploadFiles={handleRequestUploadFiles}
            onAddAdditionalPhoto={handleRequestAddExtra}
            onUpdateAdditionalPhotoProximity={(id, p) => void setAdditionalPhotoProximity(id, p)}
            onRemoveAdditionalPhoto={(id) => void deleteAdditionalPhoto(id)}
            onRecropPrimary={
              state.imageUrl && state.status === "idle" ? handleRequestRecropPrimary : undefined
            }
            onOpenGoogleLens={(target) => setGoogleLensTarget(target)}
          />
        </div>

        <div
          role="separator"
          aria-orientation="vertical"
          onMouseDown={startResizeLeft}
          className="w-1 shrink-0 cursor-col-resize bg-transparent hover:bg-white/25 transition-colors"
        />

        <TacticalGlobeMap
          hasPendingFile={pendingFile !== null}
          filename={state.filename}
          photoCount={state.imageUrl ? 1 + state.additionalPhotos.length : 0}
          specificSearchMode={specificSearchMode}
          predefinedArea={predefinedArea}
          status={state.status}
          isFinalLocked={state.isFinalLocked}
          excludedCount={state.excludedCount}
          activeAgent={state.activeAgent}
          activeStep={state.activeStep}
          activeModel={state.activeModel}
          currentCycle={state.currentCycle}
          timeBudgetSeconds={state.timeBudgetSeconds}
          startedAtMs={state.startedAtMs}
          errorMessage={state.errorMessage}
          zoneHistory={state.zoneHistory}
          intersectionOverlay={state.intersectionOverlay}
          candidates={state.candidates}
          verifications={state.verifications}
          adversarialAudits={state.adversarialAudits}
          causalScene={state.causalScene}
          neuralGeoClusters={state.neuralGeoClusters}
          reverseSamples={state.reverseSamples}
          verdict={state.verdict}
          selectedCandidateId={selectedCandidateId}
          defaultThinking={config.thinking_level}
          defaultTimeBudget={config.time_budget_seconds}
          baseOverride={toOverridePayload()}
          onToggleSpecificSearchMode={setSpecificSearchMode}
          onSelectPredefinedArea={setPredefinedArea}
          onSelectCandidate={setSelectedCandidateId}
          onDecideReverseSample={(id, dec) => void setReverseSampleDecision(id, dec)}
          onStartCycle1={(ov) => void launchCycle1(ov)}
          onRunNextCycle={(payload) => void runNextCycle(payload)}
          onStepBackCycle={() => void stepBackCycle()}
          onRetryCycle={(ov) => void retryCycle(ov)}
          onDismissError={dismissWorkflowError}
          onLockFinal={(candId) => void lockFinalResult(candId)}
          onCancel={() => void cancel()}
          onOpenGoogleLens={
            state.imageUrl
              ? () =>
                  setGoogleLensTarget({
                    imageUrl: state.imageUrl!,
                    filename: state.filename,
                    isPrimary: true,
                  })
              : undefined
          }
        />

        {drawerOpen && (
          <>
            <div
              role="separator"
              aria-orientation="vertical"
              onMouseDown={startResizeRight}
              className="w-1 shrink-0 cursor-col-resize bg-transparent hover:bg-white/25 transition-colors"
            />
            <div style={{ width: rightWidth }} className="h-full shrink-0">
              <FeedAndComparePanel
                status={state.status}
                currentCycle={state.currentCycle}
                events={state.feedEvents}
                targetImageUrl={state.imageUrl}
                zoneHistory={state.zoneHistory}
                candidates={state.candidates}
                verifications={state.verifications}
                adversarialAudits={state.adversarialAudits}
                causalScene={state.causalScene}
                neuralGeoClusters={state.neuralGeoClusters}
                reverseSamples={state.reverseSamples}
                verdict={state.verdict}
                selectedClueId={selectedClueId}
                selectedCandidateId={selectedCandidateId}
                onSelectClue={setSelectedClueId}
                onSelectCandidate={setSelectedCandidateId}
                onDecideReverseSample={(id, dec) => void setReverseSampleDecision(id, dec)}
              />
            </div>
          </>
        )}
      </main>

      <AgentGraphModal
        open={agentGraphOpen}
        onClose={() => setAgentGraphOpen(false)}
        investigation={state}
        configuredModel={config.reasoning_model}
      />

      {cropQueue && (
        <PhotoCropModal
          files={cropQueue.files}
          title={
            cropQueue.kind === "extra_photo"
              ? "Crop Additional Photo"
              : cropQueue.kind === "recrop_primary"
                ? "Adjust Scan Area"
                : "Select Scan Area"
          }
          onComplete={handleCropComplete}
          onCancel={() => setCropQueue(null)}
        />
      )}

      <GoogleLensModal
        open={googleLensTarget !== null}
        imageUrl={googleLensTarget?.imageUrl ?? null}
        imageFile={googleLensTarget?.isPrimary && !state.investigationId ? pendingFile : null}
        filename={googleLensTarget?.filename ?? state.filename}
        investigationId={googleLensTarget?.isPrimary ? state.investigationId : null}
        sessionSamples={state.reverseSamples}
        serpapiApiKey={config.serpapi_api_key}
        googleVisionApiKey={config.google_vision_api_key}
        onSaveSerpapiKey={(key) => updateConfig({ serpapi_api_key: key })}
        onSamplesReceived={(samples) => mergeReverseSamples(samples)}
        onDecideReverseSample={(id, dec) => void setReverseSampleDecision(id, dec)}
        onClose={() => setGoogleLensTarget(null)}
      />
    </div>
  );
}
