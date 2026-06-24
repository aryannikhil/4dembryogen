// Core data entities for embryo analysis

// ── 17-Stage Canonical Mapping ─────────────────────────────────────────────
// Source of truth: must match backend inference.py self.stages exactly.
export const CANONICAL_STAGES = [
  'tPB2', 'tPNa', 'tPNf', 't2', 't3', 't4', 't5', 't6', 't7', 't8',
  't9+', 'tM', 'tSB', 'tB', 'tEB', 'tHB', 'tDiscard'
] as const;

export type DevelopmentStage =
  | 'tPB2'     // Second polar body extrusion
  | 'tPNa'     // Pronuclei appearance
  | 'tPNf'     // Pronuclei fading
  | 't2'       // 2-cell stage
  | 't3'       // 3-cell stage
  | 't4'       // 4-cell stage
  | 't5'       // 5-cell stage
  | 't6'       // 6-cell stage
  | 't7'       // 7-cell stage
  | 't8'       // 8-cell stage
  | 't9+'      // 9+ cell stage
  | 'tM'       // Morula
  | 'tSB'      // Start blastulation
  | 'tB'       // Blastocyst
  | 'tEB'      // Expanded blastocyst
  | 'tHB'      // Hatched blastocyst
  | 'tDiscard' // Discarded / inter-stage (replaces 'transition');

export type DevelopmentSpeed = 'Slow' | 'Normal' | 'Fast';

export interface Frame {
  index: number;
  timeHours: number;
  imagePath: string;
  planePaths?: Record<string, string>; // Maps plane name (e.g. 'F0') to object URL
  predictedStage: DevelopmentStage;
  confidence: number;
  morphologicalChange: number; // Optical flow magnitude from backend
  allProbabilities?: Record<string, number>; // Full 17-stage distribution
  anomalyFlag?: string; // 'INCOMPLETE_PROBS' | 'SPATIALLY_INCOMPLETE' | undefined
}

export interface StageTransition {
  stage: DevelopmentStage;
  timeHours: number;
  isGroundTruth: boolean; // true = manual annotation, false = model prediction
}

export interface RiskFactor {
  name: string;
  impact: number; // -1 to 1, negative = reduces viability
  importance: number; // 0 to 1
}

export interface ModelOutput {
  viabilityScore: number; // 0-1
  confidence: number; // 0-100%
  riskFactors: RiskFactor[];
  sensitivityInsights: string[];
}

export interface Embryo {
  id: string;
  totalFrames: number;
  observationDurationHours: number;
  lastObservedStage: DevelopmentStage;
  timeToT2?: number;
  timeToT4?: number;
  timeToT6?: number;
  blastocystFormation: boolean;
  developmentSpeed: DevelopmentSpeed;
  modelOutput: ModelOutput;
  frames: Frame[];
  stageTransitions: StageTransition[];
}

export interface CohortData {
  cycleId: string;
  embryos: Embryo[];
}
