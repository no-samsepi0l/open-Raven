import { Cpu, Network, X } from "lucide-react";
import { useState } from "react";
import type { ActiveInvestigation } from "../../hooks/useInvestigation";

interface AgentGraphModalProps {
  open: boolean;
  onClose: () => void;
  investigation: ActiveInvestigation;
  configuredModel: string;
}

interface GraphNodeDef {
  id: string;
  title: string;
  subtitle: string;
  kind: "source" | "agent" | "tool";
  x: number;
  y: number;
  role: string;
  methods: string[];
}

const GRAPH_NODES: GraphNodeDef[] = [
  {
    id: "InputImage",
    title: "Image & EXIF",
    subtitle: "Normalized Input",
    kind: "source",
    x: 90,
    y: 230,
    role: "Extracts EXIF/GPS/XMP metadata from the raw file, applies exif_transpose(), and produces the full-resolution UI image + 2048px working copy.",
    methods: ["Raw ExifRead", "PIL.ImageOps.exif_transpose", "Normalized [0, 1000] scale"],
  },
  {
    id: "ForensicExtractorAgent",
    title: "Forensic Extractor",
    subtitle: "Agent 1 · Vision & HD OCR",
    kind: "agent",
    x: 295,
    y: 230,
    role: "Inspects the image using the GEOINT Playbook, extracts 8 to 16 micro-clues (lighting, vegetation, soil, utility poles, bollards, architecture), and maps the geographic footprint of each element.",
    methods: [
      "Per-element Multi-Zone Intersection (GeoSpy-style)",
      "Regional playbook (flora, soil, poles, bollards)",
      "Multi-Crop HD OCR Zoom + Road Azimuth",
    ],
  },
  {
    id: "GeoHypothesizerAgent",
    title: "Geo Hypothesizer",
    subtitle: "Agent 2 · Convergence & >=95%",
    kind: "agent",
    x: 545,
    y: 230,
    role: "Targets the mathematical intersection where all element zones converge, filters reverse image matches below 95%, and pinpoints the exact village or street.",
    methods: [
      "Weighted spatial convergence + Anti-urban bias",
      "Strict reverse image search (>= 95% threshold)",
      "OSM village topology & Exclusion memory",
    ],
  },
  {
    id: "ToolOSINT",
    title: "Reverse >=95% & Web",
    subtitle: "Images · DDGS · Wikidata",
    kind: "tool",
    x: 545,
    y: 75,
    role: "Runs reverse image search (rejecting any lookalike < 95%), DuckDuckGo, Wikipedia, and the Wikidata SPARQL geospatial graph.",
    methods: [
      "Strict >= 95% reverse visual audit",
      "DuckDuckGo Search (ddgs) & Images",
      "Wikidata SPARQL wikibase:around",
    ],
  },
  {
    id: "ToolOSM",
    title: "OSM Geometry & 3D DEM",
    subtitle: "Vectors · DEM Horizon · Sun",
    kind: "tool",
    x: 545,
    y: 385,
    role: "Mathematically aligns road azimuth and curvature against OSM polylines, triangulates 3D ridgelines on Terrarium DEM tiles, and verifies solar azimuth.",
    methods: [
      "OSM vector matcher (Azimuth + Curve + Junction)",
      "3D horizon triangulation (AWS Terrarium DEM)",
      "Bellingcat OSM Proximity & Village Topology",
    ],
  },
  {
    id: "StreetImageryVerifierAgent",
    title: "Street & Aerial Verifier",
    subtitle: "Agent 3 · Ground & Orthophoto",
    kind: "agent",
    x: 790,
    y: 230,
    role: "Verifies multi-angle facades (±85°) on Panoramax/KartaView/Mapillary and, when street coverage is absent, stitches a centered HD satellite orthophoto verified by Gemini.",
    methods: [
      "Panoramax STAC + KartaView + Mapillary + Wikimedia",
      "Aerial Verification via Esri Orthophoto Zoom 18/19",
      "±85° lateral slicing of 360° panoramas",
      "6-view contact-sheet triage in 1 call",
    ],
  },
  {
    id: "OrchestratorAgent",
    title: "Orchestrator",
    subtitle: "Agent 4 · Arbitration & Cycles",
    kind: "agent",
    x: 1010,
    y: 230,
    role: "Drives the state machine, manages per-cycle time budgets, rotates automatically across Gemini API keys while preserving context, and locks the final verdict.",
    methods: [
      "Multi-Key API Pool + Full context handoff",
      "Interactive cycle-by-cycle control",
      "Street View / OSM links & Export generation",
    ],
  },
];

const GRAPH_EDGES: Array<{ from: string; to: string }> = [
  { from: "InputImage", to: "ForensicExtractorAgent" },
  { from: "ForensicExtractorAgent", to: "GeoHypothesizerAgent" },
  { from: "ToolOSINT", to: "GeoHypothesizerAgent" },
  { from: "ToolOSM", to: "GeoHypothesizerAgent" },
  { from: "GeoHypothesizerAgent", to: "StreetImageryVerifierAgent" },
  { from: "StreetImageryVerifierAgent", to: "OrchestratorAgent" },
];

export function AgentGraphModal({
  open,
  onClose,
  investigation,
  configuredModel,
}: AgentGraphModalProps) {
  const [selectedNodeId, setSelectedNodeId] = useState<string>("GeoHypothesizerAgent");

  if (!open) return null;

  const selectedNode = GRAPH_NODES.find((n) => n.id === selectedNodeId) ?? GRAPH_NODES[2];
  const nodeById = new Map(GRAPH_NODES.map((n) => [n.id, n]));

  const getNodeStatus = (id: string): "active" | "done" | "idle" => {
    if (investigation.status === "running") {
      if (investigation.activeAgent === id) return "active";
      if (id === "ToolOSINT" && investigation.activeAgent === "GeoHypothesizerAgent" && investigation.webSearches.length > 0) {
        return "active";
      }
      if (id === "ToolOSM" && investigation.activeAgent === "GeoHypothesizerAgent" && investigation.overpassQueries.length > 0) {
        return "active";
      }
    }
    if (id === "InputImage" && investigation.imageUrl) return "done";
    if (id === "ForensicExtractorAgent" && investigation.clues.length > 0) return "done";
    if (id === "ToolOSINT" && investigation.webSearches.length > 0) return "done";
    if (id === "ToolOSM" && investigation.overpassQueries.length > 0) return "done";
    if (id === "GeoHypothesizerAgent" && investigation.candidates.length > 0) return "done";
    if (id === "StreetImageryVerifierAgent" && investigation.verifications.length > 0) return "done";
    if (id === "OrchestratorAgent" && investigation.verdict) return "done";
    return "idle";
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-6 backdrop-blur-xl">
      <div className="flex h-[600px] max-h-[90vh] w-[1180px] max-w-full flex-col rounded-2xl ocean-glass overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-white/10 px-5 py-3.5">
          <div className="flex items-center gap-2.5">
            <Network className="h-4 w-4 text-zinc-200" />
            <div>
              <h2 className="text-xs font-semibold uppercase tracking-[0.18em] text-zinc-100">
                Architecture &amp; Live Agent Graph
              </h2>
              <p className="text-[11px] text-zinc-400">
                Click an agent or module to inspect its role, OSINT methods, and real-time metrics
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-zinc-400 hover:bg-white/10 hover:text-white cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Body: Interactive SVG graph + Detail panel */}
        <div className="flex flex-1 min-h-0 flex-col lg:flex-row">
          <div className="relative flex-1 min-h-0 bg-black/40 p-4 flex items-center justify-center overflow-auto">
            <svg viewBox="0 0 1120 460" className="w-full h-full max-h-[480px] select-none">
              {/* Curved connections */}
              {GRAPH_EDGES.map((edge) => {
                const a = nodeById.get(edge.from)!;
                const b = nodeById.get(edge.to)!;
                const isLive =
                  investigation.status === "running" &&
                  (investigation.activeAgent === edge.to || investigation.activeAgent === edge.from);
                const midX = (a.x + b.x) / 2;
                const d = `M ${a.x} ${a.y} C ${midX} ${a.y}, ${midX} ${b.y}, ${b.x} ${b.y}`;
                return (
                  <g key={`${edge.from}-${edge.to}`}>
                    <path d={d} fill="none" stroke="rgba(255,255,255,0.12)" strokeWidth={1.8} />
                    {isLive && (
                      <path
                        d={d}
                        fill="none"
                        stroke="#ffffff"
                        strokeWidth={2.2}
                        className="ocean-flow-line"
                      />
                    )}
                  </g>
                );
              })}

              {/* Nodes */}
              {GRAPH_NODES.map((node) => {
                const st = getNodeStatus(node.id);
                const isSel = node.id === selectedNode.id;
                const w = node.kind === "agent" ? 186 : 164;
                const h = 68;
                const x0 = node.x - w / 2;
                const y0 = node.y - h / 2;

                const stroke =
                  st === "active"
                    ? "rgba(255,255,255,0.9)"
                    : isSel
                      ? "rgba(255,255,255,0.55)"
                      : st === "done"
                        ? "rgba(255,255,255,0.28)"
                        : "rgba(255,255,255,0.12)";

                const fill =
                  st === "active"
                    ? "rgba(38, 40, 48, 0.95)"
                    : isSel
                      ? "rgba(24, 25, 31, 0.92)"
                      : "rgba(11, 12, 16, 0.9)";

                return (
                  <g
                    key={node.id}
                    onClick={() => setSelectedNodeId(node.id)}
                    className="cursor-pointer"
                  >
                    <rect
                      x={x0}
                      y={y0}
                      width={w}
                      height={h}
                      rx={14}
                      fill={fill}
                      stroke={stroke}
                      strokeWidth={isSel || st === "active" ? 2 : 1.2}
                    />
                    <circle
                      cx={x0 + 18}
                      cy={y0 + 24}
                      r={4}
                      fill={
                        st === "active"
                          ? "#ffffff"
                          : st === "done"
                            ? "#10b981"
                            : "#52525b"
                      }
                    />
                    <text
                      x={x0 + 30}
                      y={y0 + 28}
                      fill="#f4f4f5"
                      fontSize="12"
                      fontWeight="600"
                      fontFamily="Inter, sans-serif"
                    >
                      {node.title}
                    </text>
                    <text
                      x={x0 + 18}
                      y={y0 + 48}
                      fill="#a1a1aa"
                      fontSize="10"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {node.subtitle}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          {/* Selected node detail panel */}
          <div className="w-full lg:w-[340px] shrink-0 border-t lg:border-t-0 lg:border-l border-white/10 p-5 space-y-4 overflow-y-auto">
            <div>
              <div className="font-mono text-[10px] uppercase tracking-widest text-zinc-400">
                {selectedNode.subtitle}
              </div>
              <h3 className="mt-0.5 text-base font-semibold text-white">{selectedNode.title}</h3>
            </div>

            <p className="text-xs text-zinc-300 leading-relaxed">{selectedNode.role}</p>

            <div>
              <div className="mb-2 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                Active Methods &amp; Algorithms
              </div>
              <ul className="space-y-1.5 text-xs text-zinc-200">
                {selectedNode.methods.map((m, i) => (
                  <li
                    key={i}
                    className="rounded-lg border border-white/8 bg-white/[0.03] px-2.5 py-1.5 text-[11px]"
                  >
                    {m}
                  </li>
                ))}
              </ul>
            </div>

            <div className="border-t border-white/10 pt-3 space-y-1.5 font-mono text-[11px] text-zinc-400">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5">
                  <Cpu className="h-3.5 w-3.5 text-zinc-300" /> Model
                </span>
                <span className="text-zinc-200 truncate max-w-[180px]">
                  {investigation.activeModel || configuredModel}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Clues detected</span>
                <span className="text-zinc-200">{investigation.clues.length}</span>
              </div>
              <div className="flex items-center justify-between">
                <span>OSINT / SPARQL searches</span>
                <span className="text-zinc-200">{investigation.webSearches.length}</span>
              </div>
              <div className="flex items-center justify-between">
                <span>OSM intersections</span>
                <span className="text-zinc-200">{investigation.overpassQueries.length}</span>
              </div>
              <div className="flex items-center justify-between">
                <span>Verified candidates</span>
                <span className="text-zinc-200">{investigation.verifications.length}</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
