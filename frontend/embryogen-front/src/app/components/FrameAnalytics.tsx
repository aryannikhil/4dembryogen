import { useMemo } from "react";
import { Embryo } from "../types";
import { CANONICAL_STAGES } from "../types";
import {
  ComposedChart,
  Area,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
  Legend
} from "recharts";

interface FrameAnalyticsProps {
  embryo: Embryo;
  currentFrameIndex: number;
}

// Canonical stage color palette (matches DevelopmentTimeline)
const STAGE_COLORS: Record<string, string> = {
  'tPB2': '#94a3b8', 'tPNa': '#60a5fa', 'tPNf': '#38bdf8',
  't2': '#22d3ee', 't3': '#2dd4bf', 't4': '#34d399',
  't5': '#4ade80', 't6': '#84cc16', 't7': '#a3e635',
  't8': '#bef264', 't9+': '#a855f7', 'tM': '#facc15',
  'tSB': '#fb923c', 'tB': '#f97316', 'tEB': '#dc2626',
  'tHB': '#991b1b', 'tDiscard': '#475569',
};

export function FrameAnalytics({
  embryo,
  currentFrameIndex
}: FrameAnalyticsProps) {
  const currentFrame = embryo.frames[currentFrameIndex] || embryo.frames[0];

  // Prepare unified chart data — fallback timeHours if CSV missing
  const chartData = useMemo(() =>
    embryo.frames.map(frame => ({
      time: frame.timeHours > 0 ? frame.timeHours : frame.index * 0.25,
      confidence: frame.confidence * 100,
      motion: frame.morphologicalChange,
      stage: frame.predictedStage,
      frameIndex: frame.index,
      allProbs: frame.allProbabilities,
    })),
    [embryo]
  );

  // ── Probability Heatmap Data ─────────────────────────────────────────
  // For each frame, find which of the 17 stages has the highest probability.
  // We render this as a thin colored strip indexed by frame position.
  const heatmapRows = useMemo(() => {
    return CANONICAL_STAGES.map(stage => ({
      stage,
      color: STAGE_COLORS[stage] ?? '#94a3b8',
      // Probability at each frame (0–1)
      values: chartData.map(d => ({
        time: d.time,
        prob: d.allProbs?.[stage] ?? 0,
      })),
    }));
  }, [chartData]);

  // Peak stage index per frame (highest prob across all 17 stages)
  const peakStagePerFrame = useMemo<string[]>(() =>
    chartData.map(d => {
      if (!d.allProbs) return d.stage as string;
      let bestStage: string = d.stage;
      let bestProb = 0;
      for (const [s, p] of Object.entries(d.allProbs)) {
        if (p > bestProb) { bestProb = p; bestStage = s; }
      }
      return bestStage;
    }),
    [chartData]
  );

  return (
    <div className="bg-white border rounded-lg p-5 space-y-6 shadow-sm">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-extrabold text-slate-900 uppercase tracking-widest">Multi-Channel Analytics Stream</h3>
        <span className="text-[10px] font-mono text-slate-400 bg-slate-50 border px-2 py-0.5 rounded">
          {embryo.frames.length} frames
        </span>
      </div>

      {/* ── Unified Multi-Channel Chart ───────────────────────────────── */}
      <div>
        <p className="text-[11px] text-slate-500 mb-4 max-w-2xl leading-relaxed">
          Dual-channel metrics from the Vision Mamba 4D engine. Filled area = AI prediction
          confidence. Line = optical flow magnitude. X-axis is aligned to time_elapsed.csv hours
          (fallback: frameIndex × 0.25h).
        </p>
        <div className="h-64 w-full bg-slate-50 rounded-lg p-2 border border-slate-100">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={chartData} margin={{ top: 10, right: 10, bottom: 20, left: 0 }}>
              <defs>
                <linearGradient id="colorConfidence" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#10b981" stopOpacity={0.3}/>
                  <stop offset="95%" stopColor="#10b981" stopOpacity={0}/>
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" vertical={false} />
              <XAxis
                dataKey="time"
                tick={{ fontSize: 10, fill: '#94a3b8' }}
                stroke="#cbd5e1"
                tickFormatter={(val) => `${parseFloat(val).toFixed(1)}h`}
                dy={10}
              />
              <YAxis
                yAxisId="left"
                tick={{ fontSize: 10, fill: '#94a3b8' }}
                stroke="#cbd5e1"
                domain={[0, 100]}
                dx={-10}
              />
              <YAxis
                yAxisId="right"
                orientation="right"
                tick={{ fontSize: 10, fill: '#94a3b8' }}
                stroke="#cbd5e1"
                domain={[0, 'dataMax + 0.2']}
                dx={10}
              />
              <Tooltip
                contentStyle={{
                  fontSize: 12,
                  backgroundColor: 'white',
                  border: '1px solid #e2e8f0',
                  borderRadius: '8px',
                  boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)'
                }}
                labelFormatter={(value) => `${parseFloat(value).toFixed(2)}h Post-Insem`}
                formatter={(value: any, name: string) => {
                  if (name === "confidence") return [`${Number(value).toFixed(1)}%`, 'Confidence'];
                  if (name === "motion") return [Number(value).toFixed(3), 'Optical Flow'];
                  return [value, name];
                }}
              />
              <Legend wrapperStyle={{ fontSize: 11, paddingTop: 10 }} />
              <ReferenceLine
                x={currentFrame.timeHours > 0 ? currentFrame.timeHours : currentFrame.index * 0.25}
                stroke="#3b82f6"
                strokeWidth={2}
                yAxisId="left"
                label={{
                  value: 'Live',
                  position: 'insideTopLeft',
                  style: { fontSize: 10, fill: '#3b82f6', fontWeight: 'bold' }
                }}
              />
              <Area
                yAxisId="left"
                type="monotone"
                dataKey="confidence"
                stroke="#10b981"
                strokeWidth={2}
                fillOpacity={1}
                fill="url(#colorConfidence)"
                activeDot={{ r: 4, fill: '#10b981' }}
                name="confidence"
              />
              <Line
                yAxisId="right"
                type="monotone"
                dataKey="motion"
                stroke="#6366f1"
                strokeWidth={2}
                dot={false}
                activeDot={{ r: 4, fill: '#6366f1' }}
                name="motion"
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>

        <div className="grid grid-cols-2 gap-4 mt-4">
          <div className="bg-emerald-50 rounded-lg p-3 border border-emerald-100 flex justify-between items-center">
            <span className="text-[10px] uppercase font-bold text-emerald-600">Current Confidence</span>
            <span className="font-mono text-emerald-700 font-bold">{(currentFrame.confidence * 100).toFixed(1)}%</span>
          </div>
          <div className="bg-indigo-50 rounded-lg p-3 border border-indigo-100 flex justify-between items-center">
            <span className="text-[10px] uppercase font-bold text-indigo-600">Motion Kinetics</span>
            <span className="font-mono text-indigo-700 font-bold">{currentFrame.morphologicalChange.toFixed(3)}</span>
          </div>
        </div>
      </div>

      {/* ── 17-Stage Probability Heatmap ─────────────────────────────── */}
      <div>
        <h4 className="text-xs font-extrabold text-slate-700 uppercase tracking-wider mb-3 flex items-center gap-2">
          Stage Probability Heatmap
          <span className="text-[9px] font-normal text-slate-400 normal-case tracking-normal">
            ({CANONICAL_STAGES.length} stages × {chartData.length} frames)
          </span>
        </h4>
        <p className="text-[11px] text-slate-400 mb-3">
          Each row = one of the 17 developmental stages. Color intensity = model probability for that frame.
          Brighter = higher probability of that stage occurring.
        </p>

        <div className="overflow-x-auto rounded-lg border border-slate-100 bg-slate-50">
          <div className="min-w-full" style={{ minWidth: `${Math.max(chartData.length * 2, 400)}px` }}>
            {/* Stage labels + heatmap rows */}
            {CANONICAL_STAGES.map((stage, stageIdx) => {
              const row = heatmapRows[stageIdx];
              return (
                <div key={stage} className="flex items-center" style={{ height: '18px' }}>
                  {/* Stage label */}
                  <div
                    className="flex-shrink-0 text-[8px] font-mono font-bold text-slate-500 text-right pr-2 select-none"
                    style={{ width: '36px' }}
                  >
                    {stage}
                  </div>
                  {/* Heatmap cells */}
                  <div className="flex flex-1 h-full">
                    {row.values.map((cell, i) => {
                      const isPeak = peakStagePerFrame[i] === stage;
                      const opacity = Math.max(0.05, Math.min(1, cell.prob * 4));
                      const isCurrentFrame = i === currentFrameIndex;
                      return (
                        <div
                          key={i}
                          className={`flex-1 h-full transition-opacity ${isCurrentFrame ? 'ring-1 ring-blue-400 ring-inset z-10 relative' : ''}`}
                          style={{
                            backgroundColor: row.color,
                            opacity,
                            outline: isPeak ? `1px solid ${row.color}` : 'none',
                          }}
                          title={`${stage} @ ${cell.time.toFixed(1)}h: ${(cell.prob * 100).toFixed(1)}%`}
                        />
                      );
                    })}
                  </div>
                </div>
              );
            })}

            {/* Time axis ticks at the bottom */}
            <div className="flex items-center" style={{ height: '16px' }}>
              <div style={{ width: '36px' }} />
              <div className="flex flex-1 relative">
                {chartData
                  .filter((_, i) => i % Math.max(1, Math.floor(chartData.length / 10)) === 0)
                  .map((d, i) => (
                    <div
                      key={i}
                      className="absolute text-[7px] font-mono text-slate-400"
                      style={{ left: `${(i / 10) * 100}%`, transform: 'translateX(-50%)' }}
                    >
                      {d.time.toFixed(0)}h
                    </div>
                  ))
                }
              </div>
            </div>
          </div>
        </div>

        {/* Color Legend */}
        <div className="flex flex-wrap gap-x-3 gap-y-1 mt-3">
          {CANONICAL_STAGES.map(stage => (
            <div key={stage} className="flex items-center gap-1">
              <div
                className="w-2.5 h-2.5 rounded-sm flex-shrink-0"
                style={{ backgroundColor: STAGE_COLORS[stage] ?? '#94a3b8' }}
              />
              <span className="text-[9px] font-mono text-slate-500">{stage}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
