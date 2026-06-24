import { useState, useEffect, useMemo } from "react";
import { useParams, Link } from "react-router";
import { 
  ArrowLeft, 
  Play, 
  Pause, 
  SkipBack, 
  SkipForward,
  Download
} from "lucide-react";
import { Button } from "./ui/button";
import { Slider } from "./ui/slider";
import { Switch } from "./ui/switch";
import { Label } from "./ui/label";
import { DevelopmentTimeline } from "./DevelopmentTimeline";
import { FrameAnalytics } from "./FrameAnalytics";
import { ModelOutputPanel } from "./ModelOutputPanel";
import { useEmbryos } from "../context/EmbryoContext";
import { Embryo, StageTransition, CANONICAL_STAGES } from "../types";

export function EmbryoDetailView() {
  const { embryoId } = useParams<{ embryoId: string }>();
  const { getEmbryoById } = useEmbryos();
  const contextEmbryo = getEmbryoById(embryoId!);
  
  const [embryo, setEmbryo] = useState<Embryo | null>(contextEmbryo ?? null);
  const [currentFrameIndex, setCurrentFrameIndex] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState(10);
  const [showStageOverlay, setShowStageOverlay] = useState(true);
  const [showConfidence, setShowConfidence] = useState(true);
  const [currentPlane, setCurrentPlane] = useState('F0');

  // Sync state when context embryo updates (with tDiscard migration shim)
  useEffect(() => {
    if (contextEmbryo) {
      // Shim: replace legacy 'transition' label with 'tDiscard' everywhere
      const shimmed: Embryo = {
        ...contextEmbryo,
        frames: contextEmbryo.frames.map(f => ({
          ...f,
          predictedStage: f.predictedStage === ('transition' as any) ? 'tDiscard' : f.predictedStage,
          timeHours: f.timeHours > 0 ? f.timeHours : f.index * 0.25, // fallback if CSV missing
        })),
        stageTransitions: contextEmbryo.stageTransitions.map(t => ({
          ...t,
          stage: t.stage === ('transition' as any) ? 'tDiscard' : t.stage,
        })),
      };
      setEmbryo(shimmed);
    }
  }, [contextEmbryo]);

  useEffect(() => {
    if (!isPlaying || !embryo) return;

    const interval = setInterval(() => {
      setCurrentFrameIndex(prev => {
        if (prev >= embryo.frames.length - 1) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 1000 / playbackSpeed);

    return () => clearInterval(interval);
  }, [isPlaying, playbackSpeed, embryo]);

  // ── Full 17-Stage Kinetics Watcher ─────────────────────────────
  // Scans the ENTIRE frame history to find the first appearance of every stage.
  const kineticTimestamps = useMemo(() => {
    if (!embryo) return {};
    const first: Record<string, number> = {};
    // Walk ALL frames chronologically
    for (const frame of [...embryo.frames].sort((a, b) => a.timeHours - b.timeHours)) {
      if (!(frame.predictedStage in first)) {
        first[frame.predictedStage] = frame.timeHours;
      }
    }
    return first;
  }, [embryo]);

  if (!embryo) {
    return (
      <div className="container mx-auto px-6 py-12 text-center">
        <h1 className="text-2xl font-semibold text-slate-900 mb-4">Embryo Not Found</h1>
        <Link to="/" className="text-blue-600 hover:underline">Return to Dashboard</Link>
      </div>
    );
  }

  const currentFrame = embryo.frames[currentFrameIndex] || embryo.frames[0];

  // Legacy helpers for backward compat with existing layout
  const getStampedTime = (stage: string) => {
    const t = kineticTimestamps[stage];
    if (t !== undefined && t <= (embryo?.frames[currentFrameIndex]?.timeHours ?? Infinity)) return t;
    return null;
  };
  const dynamicT2 = getStampedTime('t2');
  const dynamicT3 = getStampedTime('t3');
  const dynamicT5 = getStampedTime('t5');
  const dynamicBlast = embryo?.stageTransitions.some((t: StageTransition) =>
    (t.stage === 'tB' || t.stage === 'tEB') && t.timeHours <= (embryo.frames[currentFrameIndex]?.timeHours ?? Infinity)
  ) ?? false;


  return (
    <div className="container mx-auto px-6 py-6">
      <div className="flex items-center justify-between mb-6">
        <div className="flex items-center gap-4">
          <Link to="/">
            <Button variant="outline" size="sm">
              <ArrowLeft className="w-4 h-4 mr-2" /> Cohort View
            </Button>
          </Link>
          <div>
            <h1 className="text-2xl font-semibold text-slate-900">Embryo {embryo.id}</h1>
            <p className="text-sm text-slate-600">
              {embryo.totalFrames} frames • {embryo.observationDurationHours.toFixed(1)}h observation • 
              Viability: {embryo.modelOutput.viabilityScore.toFixed(3)}
            </p>
          </div>
        </div>
        <Button onClick={() => alert('PDF export available in production.')} variant="outline">
          <Download className="w-4 h-4 mr-2" /> Export Report
        </Button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 space-y-4">
          <div className="bg-white border rounded-lg overflow-hidden">
            <div className="aspect-video bg-slate-900 relative flex items-center justify-center overflow-hidden">
              <div className="absolute inset-0 bg-gradient-radial from-slate-700 to-slate-900 z-0"></div>
              
              {/* Virtual File System Image Render */}
              {currentFrame.planePaths && currentFrame.planePaths[currentPlane] ? (
                <img 
                  src={currentFrame.planePaths[currentPlane]} 
                  alt={`Frame ${currentFrame.index} Plane ${currentPlane}`}
                  className="relative z-10 w-full h-full object-contain"
                />
              ) : (
                <div className="relative z-10 text-center">
                  <div className="w-32 h-32 mx-auto mb-4 rounded-full bg-slate-600/30 border-2 border-slate-500/50 flex items-center justify-center">
                    <div className="text-slate-400 text-xs text-center px-2">
                      Frame {currentFrame.index}<br/>{currentPlane} Missing
                    </div>
                  </div>
                  <div className="text-slate-500 text-sm italic">Simulated 4D Imaging Source</div>
                </div>
              )}

              {showStageOverlay && (
                <div className="absolute top-4 left-4 bg-slate-900/80 text-white px-3 py-1.5 rounded text-sm font-mono z-20 shadow-lg border border-slate-700/50 backdrop-blur-sm">
                  Stage: <span className="text-emerald-400 font-bold">{currentFrame.predictedStage}</span>
                </div>
              )}
              {showConfidence && (
                <div className="absolute top-4 right-4 bg-slate-900/80 px-3 py-1.5 rounded text-sm font-mono text-emerald-400 z-20 shadow-lg border border-slate-700/50 backdrop-blur-sm">
                  Confidence: <span className="font-bold">{(currentFrame.confidence * 100).toFixed(1)}%</span>
                </div>
              )}
              
              <div className="absolute bottom-4 right-4 bg-slate-900/80 text-white px-3 py-1.5 rounded text-sm font-mono z-20 shadow-lg border border-slate-700/50 backdrop-blur-sm">
                {currentFrame.timeHours.toFixed(2)}h
              </div>
            </div>

            <div className="p-4 space-y-4 bg-slate-50">
              <div className="flex flex-col gap-2 relative">
                <div className="flex items-center justify-between text-[10px] font-bold uppercase text-slate-500 mb-1">
                  <span>Focal Plane</span>
                  <span>{currentPlane}</span>
                </div>
                {/* Plane Switcher */}
                <div className="flex gap-1 justify-between w-full">
                  {['F-45', 'F-30', 'F-15', 'F0', 'F15', 'F30', 'F45'].map(p => (
                    <Button 
                      key={p} 
                      size="sm" 
                      variant={currentPlane === p ? 'default' : 'outline'}
                      onClick={() => setCurrentPlane(p)}
                      className={`flex-1 text-[10px] h-7 px-1 rounded transition-colors ${
                        currentPlane === p 
                          ? 'bg-blue-600 hover:bg-blue-500 text-white border-blue-600' 
                          : 'bg-white text-slate-600 hover:bg-slate-100'
                      }`}
                    >
                      {p}
                    </Button>
                  ))}
                </div>
              </div>

              <div className="flex items-center gap-4 mt-2">
                <Button size="sm" variant="outline" onClick={() => setCurrentFrameIndex(Math.max(0, currentFrameIndex - 1))} disabled={currentFrameIndex === 0}>
                  <SkipBack className="w-4 h-4" />
                </Button>
                <Button size="sm" variant="outline" onClick={() => setIsPlaying(!isPlaying)} className={isPlaying ? "bg-emerald-50 text-emerald-600 border-emerald-200" : ""}>
                  {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
                </Button>
                <Button size="sm" variant="outline" onClick={() => setCurrentFrameIndex(Math.min(embryo.frames.length - 1, currentFrameIndex + 1))} disabled={currentFrameIndex === embryo.frames.length - 1}>
                  <SkipForward className="w-4 h-4" />
                </Button>
                <Slider value={[currentFrameIndex]} onValueChange={([val]) => setCurrentFrameIndex(val)} max={embryo.frames.length - 1} step={1} className="flex-1" />
                <div className="text-sm font-mono text-slate-500 min-w-16 text-right">
                  {currentFrame.index} / {embryo.frames[embryo.frames.length-1].index}
                </div>
              </div>

              <div className="flex items-center gap-6 border-t pt-4">
                <div className="flex items-center gap-2">
                  <Label className="text-xs font-bold uppercase text-slate-400">FPS:</Label>
                  <select value={playbackSpeed} onChange={(e) => setPlaybackSpeed(Number(e.target.value))} className="text-xs border rounded p-1 bg-white">
                    <option value={5}>0.5x</option><option value={10}>1x</option><option value={20}>2x</option>
                  </select>
                </div>
                <div className="flex items-center gap-4 ml-auto">
                  <div className="flex items-center gap-2">
                    <Switch id="stage-ov" checked={showStageOverlay} onCheckedChange={setShowStageOverlay} />
                    <Label htmlFor="stage-ov" className="text-xs cursor-pointer">Semantic Tags</Label>
                  </div>
                  <div className="flex items-center gap-2">
                    <Switch id="conf-ov" checked={showConfidence} onCheckedChange={setShowConfidence} />
                    <Label htmlFor="conf-ov" className="text-xs cursor-pointer">Confidence Heatmap</Label>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <DevelopmentTimeline embryo={embryo} currentFrameIndex={currentFrameIndex} onFrameChange={setCurrentFrameIndex} />
          
          <FrameAnalytics 
            embryo={embryo} 
            currentFrameIndex={currentFrameIndex} 
            /* Extracted properties are mapped inside FrameAnalytics */
          />
        </div>

        <div className="space-y-4">
          <ModelOutputPanel embryo={embryo} />
          <div className="bg-gradient-to-br from-white to-slate-50 border border-slate-200 rounded-xl p-5 shadow-sm">
            <h3 className="text-xs font-extrabold uppercase tracking-wider text-slate-400 mb-4 flex items-center justify-between">
              Live Morphokinetics
              <span className="relative flex h-2 w-2">
                {isPlaying && <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>}
                <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
              </span>
            </h3>
            
          <div className="space-y-4">
            {/* ── Full 17-Stage Kinetics Table ──────────────────── */}
            <div className="max-h-72 overflow-y-auto pr-1 space-y-1">
              {CANONICAL_STAGES.map(stage => {
                const ts = kineticTimestamps[stage];
                const reached = ts !== undefined && ts <= (currentFrame?.timeHours ?? Infinity);
                return (
                  <div key={stage} className={`flex items-center justify-between py-1.5 border-b border-slate-100 last:border-0 transition-colors ${
                    reached ? 'opacity-100' : 'opacity-40'
                  }`}>
                    <div className="flex items-center gap-2">
                      <span className={`inline-block w-2 h-2 rounded-full ${
                        reached ? 'bg-emerald-500' : 'bg-slate-300'
                      }`} />
                      <span className="text-sm font-semibold text-slate-700 font-mono">{stage}</span>
                    </div>
                    {ts !== undefined ? (
                      <span className={`text-xs font-mono font-bold px-2 py-0.5 rounded transition-all ${
                        reached ? 'bg-blue-50 text-blue-700' : 'bg-slate-50 text-slate-400'
                      }`}>
                        {ts.toFixed(2)}h
                      </span>
                    ) : (
                      <span className="text-xs font-mono text-slate-300">— h</span>
                    )}
                  </div>
                );
              })}
            </div>

            {/* Blastocyst summary */}
            <div className="mt-3 pt-3 border-t border-slate-200">
              <div className="flex justify-between items-center text-sm">
                <span className="font-semibold text-slate-600">Blastocyst Formed</span>
                {dynamicBlast ? (
                  <span className="text-emerald-600 font-bold bg-emerald-50 px-2 py-1 rounded shadow-sm">Verified</span>
                ) : (
                  <span className="text-slate-400 bg-slate-100 px-2 py-1 rounded">Pending</span>
                )}
              </div>
            </div>
          </div>
          </div>
        </div>
      </div>
    </div>
  );
}
