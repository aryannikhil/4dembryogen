import { Embryo } from "../types";
import { useMemo } from "react";

interface DevelopmentTimelineProps {
  embryo: Embryo;
  currentFrameIndex: number;
  onFrameChange: (index: number) => void;
}

const STAGE_COLORS: Record<string, string> = {
  'tPB2': '#94a3b8',  // slate
  'tPNa': '#60a5fa',  // blue
  'tPNf': '#38bdf8',  // sky
  't2': '#22d3ee',    // cyan
  't3': '#2dd4bf',    // teal
  't4': '#34d399',    // emerald
  't5': '#4ade80',    // green
  't6': '#84cc16',    // lime-600
  't7': '#a3e635',    // lime
  't8': '#bef264',    // lime-300
  't9+': '#a855f7',    // purple
  'tM': '#facc15',     // yellow
  'tSB': '#fb923c',    // orange
  'tB': '#f97316',     // orange-600
  'tEB': '#dc2626',    // red
  'tHB': '#991b1b',    // red-900 (Hatched)
  'tDiscard': '#475569', // slate-600 (replaces 'transition')
};

export function DevelopmentTimeline({ embryo, currentFrameIndex, onFrameChange }: DevelopmentTimelineProps) {
  const currentFrame = embryo.frames[currentFrameIndex] || embryo.frames[0];
  const maxTime = embryo.observationDurationHours;

  const { aiSegments, gtSegments } = useMemo(() => {
    // Separate AI and Ground Truth transitions
    const aiTrans = embryo.stageTransitions.filter(t => !t.isGroundTruth);
    const gtTrans = embryo.stageTransitions.filter(t => t.isGroundTruth);

    const getSegments = (transitions: any[]) => {
      const segments = [];
      for (let i = 0; i < transitions.length; i++) {
        const current = transitions[i];
        const next = transitions[i + 1];
        const startTime = current.timeHours;
        const endTime = next ? next.timeHours : maxTime;
        
        segments.push({
          stage: current.stage,
          startTime,
          endTime,
          startPercent: (startTime / maxTime) * 100,
          widthPercent: Math.max(0.5, ((endTime - startTime) / maxTime) * 100),
        });
      }
      return segments;
    };

    return {
      aiSegments: getSegments(aiTrans),
      gtSegments: getSegments(gtTrans)
    };
  }, [embryo, maxTime]);

  const currentPercent = (currentFrame.timeHours / maxTime) * 100;

  const timeMarkers = useMemo(() => {
    const markers = [];
    const step = maxTime > 120 ? 24 : 12; // Dynamic markers based on duration
    for (let t = 0; t <= maxTime; t += step) {
      markers.push({ time: t, percent: (t / maxTime) * 100 });
    }
    return markers;
  }, [maxTime]);

  const handleTimelineClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const percent = ((e.clientX - rect.left) / rect.width) * 100;
    const targetTime = (percent / 100) * maxTime;
    
    let closestIndex = 0;
    let minDiff = Infinity;
    embryo.frames.forEach((f, i) => {
      const diff = Math.abs(f.timeHours - targetTime);
      if (diff < minDiff) {
        minDiff = diff;
        closestIndex = i;
      }
    });
    onFrameChange(closestIndex);
  };

  const currentGtStage = gtSegments.find(s => currentFrame.timeHours >= s.startTime && currentFrame.timeHours < s.endTime)?.stage;
  const isSync = currentFrame.predictedStage === currentGtStage;

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm overflow-hidden">
      <div className="flex items-center justify-between mb-5">
        <div className="space-y-1">
          <h3 className="text-xs font-black text-slate-900 uppercase tracking-widest flex items-center gap-2">
            Chronological Sequence
            {gtSegments.length > 0 && (
              <span className={`text-[10px] px-2 py-0.5 rounded-full ${isSync ? 'bg-emerald-100 text-emerald-700' : 'bg-amber-100 text-amber-700'}`}>
                {isSync ? 'SYNC VALIDATED' : 'PHASE DRIFT'}
              </span>
            )}
          </h3>
          <p className="text-[10px] text-slate-400 font-medium">Comparison of Clinical Annotations vs Vision Mamba 4D Predictions</p>
        </div>
        
        <div className="flex gap-4">
          <div className="flex items-center gap-1.5">
            <div className="w-2.5 h-2.5 rounded-sm bg-slate-100 border border-slate-200"></div>
            <span className="text-[10px] font-bold text-slate-500 uppercase tracking-tighter">Manual GT</span>
          </div>
          <div className="flex items-center gap-1.5">
            <div className="w-2.5 h-2.5 rounded-sm bg-blue-500 shadow-[0_0_8px_rgba(59,130,246,0.3)]"></div>
            <span className="text-[10px] font-bold text-slate-500 uppercase tracking-tighter">AI Prediction</span>
          </div>
        </div>
      </div>
      
      <div className="space-y-1 relative pt-2">
        {/* Time markers */}
        <div className="absolute top-0 left-0 right-0 h-full pointer-events-none">
          {timeMarkers.map((marker, idx) => (
            <div key={idx} className="absolute h-full border-l border-slate-100/50" style={{ left: `${marker.percent}%` }}>
              <span className="absolute -top-4 left-1 text-[8px] font-mono text-slate-300 -translate-x-1/2">{marker.time}h</span>
            </div>
          ))}
        </div>

        {/* Dual Track System */}
        <div className="relative cursor-pointer group select-none" onClick={handleTimelineClick}>
          
          {/* Track 1: Ground Truth (If present) */}
          {gtSegments.length > 0 && (
            <div className="relative h-6 mb-1 bg-slate-50/50 rounded-t-md border-x border-t border-slate-100 overflow-hidden">
              {gtSegments.map((seg, idx) => (
                <div
                  key={idx}
                  className="absolute top-0 h-full border-r border-white/30 transition-all"
                  style={{
                    left: `${seg.startPercent}%`,
                    width: `${seg.widthPercent}%`,
                    backgroundColor: STAGE_COLORS[seg.stage] || '#64748b',
                    opacity: 0.4
                  }}
                />
              ))}
              <div className="absolute inset-0 flex items-center px-2 pointer-events-none">
                <span className="text-[7px] font-black text-slate-400 uppercase tracking-widest opacity-60">Manual Reference Layer</span>
              </div>
            </div>
          )}

          {/* Track 2: AI Predictions */}
          <div className={`relative h-10 ${gtSegments.length > 0 ? 'rounded-b-md' : 'rounded-md'} bg-slate-900 border border-slate-800 shadow-inner overflow-hidden`}>
            {aiSegments.map((seg, idx) => (
              <div
                key={idx}
                className="absolute top-0 h-full border-r border-slate-900/40 hover:brightness-125 transition-all group/seg"
                style={{
                  left: `${seg.startPercent}%`,
                  width: `${seg.widthPercent}%`,
                  backgroundColor: STAGE_COLORS[seg.stage] || '#64748b',
                  boxShadow: currentFrame.predictedStage === seg.stage && currentPercent >= seg.startPercent && currentPercent < (seg.startPercent + seg.widthPercent) 
                    ? 'inset 0 0 15px rgba(255,255,255,0.3)' 
                    : 'none'
                }}
              >
                {seg.widthPercent > 3 && (
                  <span className="absolute inset-0 flex items-center justify-center text-[9px] font-black text-white/90 drop-shadow-md uppercase tracking-tighter overflow-hidden whitespace-nowrap px-1">
                    {seg.stage}
                  </span>
                )}
                {/* Hover indicator */}
                <div className="absolute inset-0 bg-white/0 group-hover/seg:bg-white/10 transition-colors" />
              </div>
            ))}
          </div>

          {/* Current Position Scrubbing Line */}
          <div className="absolute top-[-8px] bottom-0 w-0.5 bg-blue-500 z-30 pointer-events-none shadow-[0_0_12px_rgba(59,130,246,0.8)]" style={{ left: `${currentPercent}%` }}>
            <div className="absolute -top-1 left-1/2 -translate-x-1/2 w-3 h-3 bg-blue-500 rounded-full border-2 border-white shadow-md"></div>
            <div className="absolute top-2 left-2 bg-blue-600 text-white text-[9px] font-black font-mono px-1.5 py-0.5 rounded-sm shadow-xl border border-blue-400/50 backdrop-blur-md">
              {currentFrame.timeHours.toFixed(2)}h
            </div>
          </div>
        </div>

        {/* Legend / Metrics */}
        <div className="flex items-center justify-between mt-6 px-1">
          <div className="flex gap-6">
            <div className="space-y-0.5">
              <span className="block text-[8px] text-slate-400 font-black uppercase tracking-widest">Active Phase</span>
              <span className="text-xs font-black text-slate-800 uppercase italic underline decoration-blue-400 decoration-2 underline-offset-4">
                {currentFrame.predictedStage}
              </span>
            </div>
            {gtSegments.length > 0 && (
              <div className="space-y-0.5">
                <span className="block text-[8px] text-slate-400 font-black uppercase tracking-widest">GT Baseline</span>
                <span className="text-xs font-bold text-slate-500 uppercase">{currentGtStage || '--'}</span>
              </div>
            )}
          </div>
          
          <div className="flex gap-2">
            <div className="bg-slate-50 px-3 py-1.5 rounded-lg border border-slate-100 text-center min-w-20">
              <span className="block text-[8px] text-slate-400 font-black uppercase tracking-widest mb-0.5">Frame</span>
              <span className="text-xs font-mono font-black text-slate-700">{currentFrame.index}</span>
            </div>
            <div className="bg-slate-50 px-3 py-1.5 rounded-lg border border-slate-100 text-center min-w-20">
              <span className="block text-[8px] text-slate-400 font-black uppercase tracking-widest mb-0.5">Velocity</span>
              <span className="text-xs font-mono font-black text-slate-700">{embryo.developmentSpeed}</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

