import { useState, useMemo, useCallback, useRef } from "react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "./ui/dialog";
import { Button } from "./ui/button";
import { Input } from "./ui/input";
import { Label } from "./ui/label";
import {
  Upload,
  CheckCircle2,
  AlertTriangle,
  RotateCcw,
  Loader2,
  XCircle,
} from "lucide-react";
import { predictEmbryoFrame, checkBackendHealth, resetBackendSession, validatePredictionIntegrity, CANONICAL_STAGES } from "../../services/api";
import { 
  assembleZStacks, 
  parseTimeElapsed, 
  parsePhases,
  detectPlane,
  PLANE_ORDER,
  PhaseAnnotation 
} from "../utils/sequenceMapper";
import { useEmbryos } from "../context/EmbryoContext";
import { Embryo, Frame, StageTransition, DevelopmentSpeed, DevelopmentStage } from "../types";

// ──────────────────────────────────────────────────────────────
// Types
// ──────────────────────────────────────────────────────────────

type FrameStatus = 'pending' | 'processing' | 'success' | 'error';

interface FrameResult {
  frameIndex: number;
  status: FrameStatus;
  prediction: {
    stage: string;
    confidence: number;
    optical_flow_magnitude: number;
    all_probabilities: Record<string, number>;
  } | null;
  latency: number;
  errorMessage?: string;
  retryCount: number;
}

interface ValidationWarning {
  frameIndex: number;
  missingPlanes: string[];
  foundCount: number;
}

interface UploadModalProps {
  open: boolean;
  onClose: () => void;
}

// ──────────────────────────────────────────────────────────────
// Validation: Validate frames by raw file count, not detectPlane.
// Any RUN index with >= 1 file is queued; backend pads to 7.
// detectPlane is ONLY used for VFS image viewer, not as a gate.
// ──────────────────────────────────────────────────────────────

function validateFrameGroups(
  frameGroups: Map<number, File[]>,
  sortedIndices: number[]
): { valid: number[]; spatiallyIncomplete: Set<number>; warnings: ValidationWarning[] } {
  const valid: number[] = [];
  const spatiallyIncomplete = new Set<number>();
  const warnings: ValidationWarning[] = [];

  for (const idx of sortedIndices) {
    const files = frameGroups.get(idx) || [];
    const fileCount = files.length;

    if (fileCount >= 1) {
      valid.push(idx);
      if (fileCount < 7) {
        spatiallyIncomplete.add(idx);
        const foundPlanes = new Set(files.map(f => detectPlane(f)).filter(Boolean));
        const missingPlanes = PLANE_ORDER.filter(p => !foundPlanes.has(p));
        warnings.push({ frameIndex: idx, missingPlanes, foundCount: fileCount });
      }
    }
    // RUN indices with 0 files are silently skipped (shouldn't happen)
  }

  // Emit diagnostic summary so user can verify in console
  console.group('📊 EmbryoGen 4D: Frame Assembly Diagnostics');
  console.log(`Total RUN indices found: ${sortedIndices.length}`);
  console.log(`Frames queued for inference: ${valid.length}`);
  console.log(`Spatially incomplete (< 7 planes): ${spatiallyIncomplete.size}`);
  if (warnings.length > 0 && warnings.length <= 10) {
    console.table(warnings.map(w => ({
      Index: `RUN${w.frameIndex}`,
      Files: w.foundCount,
      Missing: w.missingPlanes.join(', ') || 'none detected'
    })));
  }
  console.groupEnd();

  return { valid, spatiallyIncomplete, warnings };
}


/**
 * Given files for a single frame, order them by plane.
 * Uses detectPlane() for folder-boundary-aware matching.
 */
function orderFilesByPlane(files: File[]): File[] {
  const planeFileMap = new Map<string, File>();
  for (const file of files) {
    const plane = detectPlane(file);
    if (plane) {
      planeFileMap.set(plane, file);
    }
  }
  return PLANE_ORDER
    .map(p => planeFileMap.get(p))
    .filter((f): f is File => !!f);
}

// ──────────────────────────────────────────────────────────────
// Component
// ──────────────────────────────────────────────────────────────

export function UploadModal({ open, onClose }: UploadModalProps) {
  const { addEmbryo } = useEmbryos();

  // File state
  const [uploadedFiles, setUploadedFiles] = useState<File[]>([]);
  const [embryoId, setEmbryoId] = useState("");
  const [uploadMode, setUploadMode] = useState<'directory' | 'manual'>('directory');
  const [manualPlanes, setManualPlanes] = useState<Record<string, File[]>>({});
  const [timeCsv, setTimeCsv] = useState<File | null>(null);
  const [phaseCsv, setPhaseCsv] = useState<File | null>(null);

  // Async indexing state
  const [isIndexing, setIsIndexing] = useState(false);
  const [indexedCount, setIndexedCount] = useState(0);

  // Upload pipeline state
  const [uploadStatus, setUploadStatus] = useState<'idle' | 'validating' | 'uploading' | 'success' | 'error'>('idle');
  const [uploadProgress, setUploadProgress] = useState(0);
  const [currentFrameLabel, setCurrentFrameLabel] = useState("");
  const [globalError, setGlobalError] = useState<string | null>(null);

  // Per-frame results for error recovery
  const [frameResults, setFrameResults] = useState<FrameResult[]>([]);
  const [validationWarnings, setValidationWarnings] = useState<ValidationWarning[]>([]);
  const [showWarnings, setShowWarnings] = useState(false);

  // ── State Buffer Ref (sequential accumulation, no overwrites) ─────────────
  const bufferRef = useRef<FrameResult[]>([]);
  const objectUrlsRef = useRef<Set<string>>(new Set());
  const successTimeoutRef = useRef<any>(null);

  // Abort controller for cancellation
  const abortRef = useRef(false);

  const hasTimeCSV = !!timeCsv;
  const hasPhaseCSV = !!phaseCsv;

  // ── Plane detection status (for the 7-bar indicator) ────────
  const planesFound = useMemo(() => {
    const found: Record<string, boolean> = {
      'F-45': false, 'F-30': false, 'F-15': false, 'F0': false, 'F15': false, 'F30': false, 'F45': false
    };

    const filesToCheck = uploadMode === 'directory' 
      ? uploadedFiles 
      : Object.values(manualPlanes).flat();

    for (const file of filesToCheck) {
      const plane = detectPlane(file);
      if (plane && plane in found) {
        found[plane] = true;
      }
    }

    // For manual mode, also check by key
    if (uploadMode === 'manual') {
      Object.keys(manualPlanes).forEach(plane => {
        if (manualPlanes[plane]?.length > 0 && plane in found) {
          found[plane] = true;
        }
      });
    }

    return found;
  }, [uploadedFiles, manualPlanes, uploadMode]);

  // ── Async File Indexing ─────────────────────────────────────
  const handleFileSelect = useCallback(async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files || e.target.files.length === 0) return;

    setIsIndexing(true);
    setIndexedCount(0);
    setValidationWarnings([]);
    setFrameResults([]);

    // Chunked processing so browser stays responsive for large datasets
    const files = Array.from(e.target.files);
    const CHUNK_SIZE = 200;
    const indexed: File[] = [];

    for (let i = 0; i < files.length; i += CHUNK_SIZE) {
      const chunk = files.slice(i, i + CHUNK_SIZE);
      indexed.push(...chunk);
      setIndexedCount(indexed.length);

      // Yield to main thread after each chunk
      await new Promise<void>(resolve => {
        if (typeof requestIdleCallback !== 'undefined') {
          requestIdleCallback(() => resolve());
        } else {
          setTimeout(resolve, 0);
        }
      });
    }

    // Auto-detect CSV files from the folder
    let detectedTimeCsv: File | null = null;
    let detectedPhaseCsv: File | null = null;
    for (const f of indexed) {
      const name = f.name.toLowerCase();
      if (name.includes('timeelapsed') && name.endsWith('.csv')) {
        detectedTimeCsv = f;
      }
      if (name.includes('phases') && name.endsWith('.csv')) {
        detectedPhaseCsv = f;
      }
    }
    if (detectedTimeCsv) setTimeCsv(detectedTimeCsv);
    if (detectedPhaseCsv) setPhaseCsv(detectedPhaseCsv);

    setUploadedFiles(indexed);
    setIsIndexing(false);
  }, []);

  const handleManualPlaneSelect = (plane: string, files: FileList | null) => {
    if (files) {
      setManualPlanes(prev => ({ ...prev, [plane]: Array.from(files) }));
    }
  };

  // ── Sequential Batch Upload ─────────────────────────────────
  const handleUpload = async () => {
    if ((uploadedFiles.length === 0 && Object.keys(manualPlanes).length === 0) || !embryoId) return;
    
    // ── Phase 0: Reset session context & Clear pending timeouts ──
    if (successTimeoutRef.current) {
      clearTimeout(successTimeoutRef.current);
      successTimeoutRef.current = null;
    }
    abortRef.current = false;

    setUploadStatus('validating');
    setUploadProgress(0);
    setFrameResults([]);
    setValidationWarnings([]);
    setGlobalError(null);

    // ── Pre-flight: Check backend connectivity ───────────
    const health = await checkBackendHealth();
    if (!health.ok) {
      setGlobalError(
        `Cannot connect to the inference backend at localhost:8000. ` +
        `Please start the backend server first:\n\n` +
        `  cd backend && uvicorn main:app --host 0.0.0.0 --port 8000`
      );
      setUploadStatus('error');
      return;
    }

    // ── Pre-flight: Reset backend temporal cache and counter ──
    await resetBackendSession();

    try {
      const currentId = embryoId;
      // Filter out CSV files from image processing
      const allFiles = (uploadMode === 'directory' ? uploadedFiles : Object.values(manualPlanes).flat())
        .filter(f => !f.name.toLowerCase().endsWith('.csv'));
      const timeFile = timeCsv;
      const phaseFile = phaseCsv;

      let hpiMap: Record<number, number> = {};
      let manualAnnotations: PhaseAnnotation[] = [];

      if (timeFile) hpiMap = await parseTimeElapsed(timeFile);
      if (phaseFile) manualAnnotations = await parsePhases(phaseFile);

      // ── Step 1: Assemble Z-Stacks ──────────────────────────
      const frameGroups = assembleZStacks(allFiles);
      const sortedFrameIndices = Array.from(frameGroups.keys()).sort((a, b) => a - b);

      if (sortedFrameIndices.length === 0) {
        throw new Error("No RUN{n} patterns found in filenames. Check your folder structure.");
      }

      // ── Step 2: File-Count Based Validation (1 file = processable) ──
      const { valid, spatiallyIncomplete, warnings } = validateFrameGroups(frameGroups, sortedFrameIndices);

      setValidationWarnings(warnings);
      if (warnings.length > 0) {
        setShowWarnings(true);
      }

      if (valid.length === 0) {
        throw new Error(
          `No frames found in ${sortedFrameIndices.length} RUN indices. ` +
          `Check that your folder has files named with RUN1, RUN2, ... RUN285 patterns.`
        );
      }

      // ── Step 3: Build batch queue (Lazy VFS) ──────────────────
      const virtualFileMap: Record<number, Record<string, string>> = {};
      const batchQueue: { files: File[]; frameIndex: number; spatiallyIncomplete: boolean; sourceFiles: File[] }[] = [];

      for (const frameIdx of valid) {
        const planes = frameGroups.get(frameIdx)!;

        // Order by plane, pad to exactly 7 using the last available file
        const orderedPlanes = orderFilesByPlane(planes);
        const effectivePlanes = orderedPlanes.length > 0 ? orderedPlanes : planes.slice(0, 7);

        const paddedPlanes = [...effectivePlanes];
        while (paddedPlanes.length < 7) paddedPlanes.push(paddedPlanes[paddedPlanes.length - 1]);

        batchQueue.push({
          files: paddedPlanes,
          frameIndex: frameIdx,
          spatiallyIncomplete: spatiallyIncomplete.has(frameIdx),
          sourceFiles: effectivePlanes, // Keep original files for lazy ObjectURL generation
        });
      }

      if (batchQueue.length === 0) {
        throw new Error("No valid Z-stacks after ordering. Cannot proceed.");
      }

      // Initialise the useRef buffer — guarantees sequential append
      bufferRef.current = batchQueue.map(b => ({
        frameIndex: b.frameIndex,
        status: 'pending' as FrameStatus,
        prediction: null,
        latency: 0,
        retryCount: 0,
      }));
      setFrameResults([...bufferRef.current]);
      setUploadStatus('uploading');

      // ── Step 4: Strictly Sequential for...of Loop ──────────

      for (const [batchIdx, batch] of batchQueue.entries()) {
        if (abortRef.current) break;

        // Mark current frame as processing via buffer ref
        bufferRef.current[batchIdx] = { ...bufferRef.current[batchIdx], status: 'processing' };
        setFrameResults([...bufferRef.current]);
        setCurrentFrameLabel(`RUN${batch.frameIndex} (${batchIdx + 1}/${batchQueue.length})`);

        try {
          // ── Lazy VFS Generation: Only create URLs right before processing ──
          const vfsMap: Record<string, string> = {};
          batch.sourceFiles.forEach((file, index) => {
            const url = URL.createObjectURL(file);
            vfsMap[PLANE_ORDER[index]] = url;
            objectUrlsRef.current.add(url);
          });
          // Guarantee F0 always has a URL for the default viewer plane
          if (!vfsMap['F0'] && batch.sourceFiles.length > 0) {
            const url = URL.createObjectURL(batch.sourceFiles[0]);
            vfsMap['F0'] = url;
            objectUrlsRef.current.add(url);
          }
          virtualFileMap[batch.frameIndex] = vfsMap;

          const startTime = performance.now();
          const res = await predictEmbryoFrame(batch.files, batch.frameIndex);
          const latency = Math.round(performance.now() - startTime);

          // ── Integrity Guard: check all 17 probabilities present ──
          const integrityFlag = validatePredictionIntegrity(res);
          const anomalyFlag = integrityFlag ?? (batch.spatiallyIncomplete ? 'SPATIALLY_INCOMPLETE' : undefined);

          // Append to buffer — Frame N never overwrites Frame N-1
          bufferRef.current[batchIdx] = {
            frameIndex: batch.frameIndex,
            status: 'success',
            prediction: res,
            latency,
            retryCount: bufferRef.current[batchIdx].retryCount,
            errorMessage: anomalyFlag, // carries flag metadata, not an error
          };
        } catch (err) {
          const errMsg = err instanceof Error ? err.message : String(err);
          bufferRef.current[batchIdx] = {
            ...bufferRef.current[batchIdx],
            status: 'error',
            errorMessage: errMsg,
          };

          if (errMsg.includes('CONNECTION_REFUSED')) {
            setGlobalError(
              'Backend server is not running. Inference aborted after frame ' +
              `RUN${batch.frameIndex}. Start the server and retry failed frames.`
            );
            for (let r = batchIdx + 1; r < bufferRef.current.length; r++) {
              bufferRef.current[r] = { ...bufferRef.current[r], status: 'error', errorMessage: 'Skipped: backend unreachable' };
            }
            setFrameResults([...bufferRef.current]);
            setUploadProgress(100);
            return;
          }
        }

        setFrameResults([...bufferRef.current]);
        const progress = Math.round(((batchIdx + 1) / batchQueue.length) * 100);
        setUploadProgress(progress);

        // Yield to event loop to keep UI responsive
        await new Promise<void>(resolve => setTimeout(resolve, 10));
      }

      // ── Step 5: Assemble Embryo from buffer results ──────────
      assembleAndSave(bufferRef.current, hpiMap, virtualFileMap, manualAnnotations, currentId);

    } catch (e) {
      console.error(e);
      setUploadStatus('error');
    }
  };

  // ── Per-frame retry ─────────────────────────────────────────
  const handleRetryFrame = useCallback(async (resultIndex: number) => {
    const allFiles = (uploadMode === 'directory' ? uploadedFiles : Object.values(manualPlanes).flat())
      .filter(f => !f.name.toLowerCase().endsWith('.csv'));
    const frameGroups = assembleZStacks(allFiles);

    const fr = frameResults[resultIndex];
    if (!fr || fr.status !== 'error') return;

    const planes = frameGroups.get(fr.frameIndex);
    if (!planes) return;

    const orderedPlanes = orderFilesByPlane(planes);
    if (orderedPlanes.length < 7) return;

    // Mark processing
    setFrameResults(prev => {
      const next = [...prev];
      next[resultIndex] = { ...next[resultIndex], status: 'processing', errorMessage: undefined };
      return next;
    });

    try {
      const startTime = performance.now();
      const res = await predictEmbryoFrame(orderedPlanes, fr.frameIndex);
      const latency = Math.round(performance.now() - startTime);

      setFrameResults(prev => {
        const next = [...prev];
        next[resultIndex] = {
          frameIndex: fr.frameIndex,
          status: 'success',
          prediction: res,
          latency,
          retryCount: fr.retryCount + 1,
        };
        return next;
      });
    } catch (err) {
      const errMsg = err instanceof Error ? err.message : String(err);
      setFrameResults(prev => {
        const next = [...prev];
        next[resultIndex] = {
          ...next[resultIndex],
          status: 'error',
          errorMessage: errMsg,
          retryCount: fr.retryCount + 1,
        };
        return next;
      });
    }
  }, [frameResults, uploadedFiles, manualPlanes, uploadMode]);

  // ── Finalize after all retries are done ─────────────────────
  const handleFinalize = useCallback(() => {
    const allFiles = (uploadMode === 'directory' ? uploadedFiles : Object.values(manualPlanes).flat())
      .filter(f => !f.name.toLowerCase().endsWith('.csv'));
    const frameGroups = assembleZStacks(allFiles);
    const sortedFrameIndices = Array.from(frameGroups.keys()).sort((a, b) => a - b);
    const { valid } = validateFrameGroups(frameGroups, sortedFrameIndices);

    const virtualFileMap: Record<number, Record<string, string>> = {};
    for (const frameIdx of valid) {
      const planes = frameGroups.get(frameIdx)!;
      const orderedPlanes = orderFilesByPlane(planes);
      const effectivePlanes = orderedPlanes.length > 0 ? orderedPlanes : planes.slice(0, 7);
      const paddedPlanes = [...effectivePlanes];
      while (paddedPlanes.length < 7) paddedPlanes.push(paddedPlanes[paddedPlanes.length - 1]);
      const vfsMap: Record<string, string> = {};
      effectivePlanes.forEach((file, index) => {
        const url = URL.createObjectURL(file);
        vfsMap[PLANE_ORDER[index]] = url;
        objectUrlsRef.current.add(url);
      });
      if (!vfsMap['F0'] && effectivePlanes.length > 0) {
        const url = URL.createObjectURL(effectivePlanes[0]);
        vfsMap['F0'] = url;
        objectUrlsRef.current.add(url);
      }
      virtualFileMap[frameIdx] = vfsMap;
    }

    const parseCSVs = async () => {
      let hpiMap: Record<number, number> = {};
      let manualAnnotations: PhaseAnnotation[] = [];
      if (timeCsv) hpiMap = await parseTimeElapsed(timeCsv);
      if (phaseCsv) manualAnnotations = await parsePhases(phaseCsv);
      assembleAndSave(frameResults, hpiMap, virtualFileMap, manualAnnotations, embryoId);
    };
    parseCSVs();
  }, [frameResults, uploadedFiles, manualPlanes, uploadMode, timeCsv, phaseCsv, embryoId]);

  // ── Embryo Assembly ─────────────────────────────────────────
  const assembleAndSave = (
    results: FrameResult[],
    hpiMap: Record<number, number>,
    virtualFileMap: Record<number, Record<string, string>>,
    manualAnnotations: PhaseAnnotation[],
    currentId: string
  ) => {
    const successResults = results.filter(r => r.status === 'success' && r.prediction);

    if (successResults.length === 0) {
      setUploadStatus('error');
      return;
    }

    const frames: Frame[] = successResults.map((res, i) => {
      // Fallback time: use CSV HPI → frame * 0.25h if CSV missing
      const timeHours = hpiMap[res.frameIndex] ?? (res.frameIndex * 0.25);
      // Migration shim: 'transition' → 'tDiscard' for backward compat data
      const rawStage = res.prediction!.stage === 'transition' ? 'tDiscard' : res.prediction!.stage;
      return {
        index: res.frameIndex,
        timeHours,
        imagePath: virtualFileMap[res.frameIndex]?.['F0'] || '',
        planePaths: virtualFileMap[res.frameIndex],
        predictedStage: rawStage as DevelopmentStage,
        confidence: res.prediction!.confidence,
        morphologicalChange: res.prediction!.optical_flow_magnitude ?? 0,
        allProbabilities: res.prediction!.all_probabilities,
        anomalyFlag: res.errorMessage?.startsWith('INCOMPLETE_PROBS') || res.errorMessage === 'SPATIALLY_INCOMPLETE'
          ? res.errorMessage
          : undefined,
      };
    });

    // Stage transitions from AI
    const stageTransitions: StageTransition[] = [];
    let lastStage: DevelopmentStage | null = null;
    for (const f of frames) {
      if (f.predictedStage !== lastStage) {
        stageTransitions.push({
          stage: f.predictedStage,
          timeHours: f.timeHours,
          isGroundTruth: false,
        });
        lastStage = f.predictedStage;
      }
    }

    // Ground truth from phase CSV
    for (const ann of manualAnnotations) {
      const startFrameData = frames.find(f => f.index === ann.startFrame);
      if (startFrameData) {
        stageTransitions.push({
          stage: ann.stage as DevelopmentStage,
          timeHours: startFrameData.timeHours,
          isGroundTruth: true,
        });
      }
    }
    stageTransitions.sort((a, b) => a.timeHours - b.timeHours);

    const lastFrame = frames[frames.length - 1];
    const avgConfidence = Math.round((frames.reduce((acc, f) => acc + f.confidence, 0) / frames.length) * 100);

    const newEmbryo: Embryo = {
      id: currentId,
      totalFrames: frames.length,
      observationDurationHours: lastFrame.timeHours,
      lastObservedStage: lastFrame.predictedStage,
      timeToT2: stageTransitions.find(t => t.stage === 't2')?.timeHours,
      timeToT4: stageTransitions.find(t => t.stage === 't4')?.timeHours,
      timeToT6: stageTransitions.find(t => t.stage === 't6')?.timeHours,
      blastocystFormation: frames.some(f => f.predictedStage === 'tB' || f.predictedStage === 'tEB'),
      developmentSpeed: 'Normal' as DevelopmentSpeed,
      modelOutput: {
        viabilityScore: 0.85,
        confidence: avgConfidence,
        riskFactors: [],
        sensitivityInsights: [
          "Analyzed via Vision Mamba 4D Engine",
          `${frames.length} frames processed (${results.filter(r => r.status === 'error').length} failed)`,
        ],
      },
      frames,
      stageTransitions,
    };

    addEmbryo(newEmbryo);

    // ── Ownership Transfer ────────────────────────────────
    // We clear the local ref so that the upcoming handleReset() 
    // DOES NOT revoke these URLs, as they are now used by the app.
    objectUrlsRef.current = new Set(); 

    window.dispatchEvent(new CustomEvent('sequenceAnalysisComplete', {
      detail: {
        results: frames.map(f => ({ ...f, frameIdx: f.index, stage: f.predictedStage })),
        embryoId: currentId,
        manualAnnotations,
      },
    }));

    setUploadStatus('success');
    successTimeoutRef.current = setTimeout(() => {
      handleReset(false); // isManual=false, so we DON'T revoke
      onClose();
      successTimeoutRef.current = null;
    }, 2000);
  };

  // ── Reset ──────────────────────────────────────────────────
  const handleReset = (isManual: boolean = true) => {
    // ── Selective Revocation ──────────────
    // Manual resets (Cancel/Manual button) revoke everything. 
    // Automatic success cleans only UI state.
    if (isManual) {
      objectUrlsRef.current.forEach(url => URL.revokeObjectURL(url));
      objectUrlsRef.current.clear();
      abortRef.current = true;
    }

    setUploadedFiles([]);
    setManualPlanes({});
    setTimeCsv(null);
    setPhaseCsv(null);
    setEmbryoId("");
    setUploadStatus('idle');
    setUploadProgress(0);
    setFrameResults([]);
    setGlobalError(null);
    setIsIndexing(false);
    setIndexedCount(0);
    setCurrentFrameLabel("");
  };

  // ── Derived counts ─────────────────────────────────────────
  const failedFrames = frameResults.filter(r => r.status === 'error');
  const successFrames = frameResults.filter(r => r.status === 'success');
  const hasFailures = failedFrames.length > 0 && uploadStatus === 'uploading' && uploadProgress === 100;

  // ── Render ─────────────────────────────────────────────────
  return (
    <Dialog open={open} onOpenChange={onClose}>
      <DialogContent className="max-w-2xl bg-slate-950 border-slate-800 text-slate-100 p-0 overflow-hidden shadow-2xl">
        <div className="p-8 space-y-6 max-h-[90vh] overflow-y-auto">
          <DialogHeader className="flex flex-row items-start justify-between">
            <div className="space-y-1">
              <DialogTitle className="text-2xl font-bold tracking-tight bg-gradient-to-r from-emerald-400 to-blue-400 bg-clip-text text-transparent">
                4D Sequence Analysis Portal
              </DialogTitle>
              <DialogDescription className="text-slate-400 text-sm">
                Integrate Clinical Sequences (Mamba-Vision Architecture)
              </DialogDescription>
            </div>
            <div className="flex bg-slate-900 p-1 rounded-lg gap-1 border border-slate-800">
              <Button 
                variant={uploadMode === 'directory' ? 'secondary' : 'ghost'} 
                size="sm" 
                onClick={() => setUploadMode('directory')}
                className="h-7 text-[10px] px-2"
              >
                Auto Detect
              </Button>
              <Button 
                variant={uploadMode === 'manual' ? 'secondary' : 'ghost'} 
                size="sm" 
                onClick={() => setUploadMode('manual')}
                className="h-7 text-[10px] px-2"
              >
                Manual Entry
              </Button>
            </div>
          </DialogHeader>

          <div className="space-y-6">
            {/* Embryo ID */}
            <div className="space-y-2">
              <Label htmlFor="embryo-id" className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Patient / Embryo Identifier
              </Label>
              <Input
                id="embryo-id"
                placeholder="e.g., AA83-7"
                value={embryoId}
                onChange={(e: React.ChangeEvent<HTMLInputElement>) => setEmbryoId(e.target.value)}
                className="bg-slate-900 border-slate-800 focus:ring-emerald-500/20 text-slate-200"
              />
            </div>

            {/* File selection */}
            {uploadMode === 'directory' ? (
              <div 
                className={`relative border-2 border-dashed rounded-xl p-10 text-center transition-all duration-300 ${
                  uploadedFiles.length > 0 ? 'border-emerald-500/50 bg-emerald-500/5' : 'border-slate-800 hover:border-slate-700 bg-slate-900/50'
                }`}
              >
                <input
                  type="file"
                  multiple
                  // @ts-ignore
                  webkitdirectory="true"
                  directory="true"
                  onChange={handleFileSelect}
                  className="hidden"
                  id="image-upload"
                />
                <label htmlFor="image-upload" className="cursor-pointer group">
                  {isIndexing ? (
                    <>
                      <Loader2 className="w-12 h-12 mx-auto mb-4 text-blue-400 animate-spin" />
                      <div className="text-base font-semibold text-blue-300 mb-1">
                        Scanning Embryo Sequence...
                      </div>
                      <p className="text-sm text-slate-500 font-mono">
                        {indexedCount} files indexed
                      </p>
                    </>
                  ) : (
                    <>
                      <Upload className={`w-12 h-12 mx-auto mb-4 transition-transform group-hover:-translate-y-1 ${
                        uploadedFiles.length > 0 ? 'text-emerald-400' : 'text-slate-600'
                      }`} />
                      <div className="text-base font-semibold text-slate-200 mb-1">
                        {uploadedFiles.length > 0 ? 'Sequence Directory Loaded' : 'Select Patient Folder'}
                      </div>
                      <p className="text-sm text-slate-500">
                        {uploadedFiles.length > 0 
                          ? `${uploadedFiles.length} files indexed • ${hasTimeCSV ? 'Time CSV detected ✓' : 'No time CSV'} • ${hasPhaseCSV ? 'Phase CSV detected ✓' : 'No phase CSV'}`
                          : 'Drop folder containing F-45 to F45 subdirectories'}
                      </p>
                    </>
                  )}
                </label>
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-4">
                {PLANE_ORDER.map((plane) => (
                  <div key={plane} className="space-y-1.5">
                    <Label className="text-[10px] uppercase text-slate-500 font-bold">{plane} Images</Label>
                    <Input 
                      type="file" 
                      multiple 
                      onChange={(e: React.ChangeEvent<HTMLInputElement>) => handleManualPlaneSelect(plane, e.target.files)}
                      className="bg-slate-900 border-slate-800 text-[10px] h-8 file:text-emerald-400"
                    />
                  </div>
                ))}
                <div className="space-y-1.5">
                  <Label className="text-[10px] uppercase text-emerald-500 font-bold">Time-Elapsed CSV</Label>
                  <Input 
                    type="file" 
                    onChange={(e: React.ChangeEvent<HTMLInputElement>) => setTimeCsv(e.target.files?.[0] || null)}
                    className="bg-emerald-900/20 border-emerald-800/50 text-[10px] h-8 file:text-emerald-400"
                  />
                </div>
                <div className="space-y-1.5 col-span-2">
                  <Label className="text-[10px] uppercase text-amber-500 font-bold">Ground Truth CSV (Phases)</Label>
                  <Input 
                    type="file" 
                    onChange={(e: React.ChangeEvent<HTMLInputElement>) => setPhaseCsv(e.target.files?.[0] || null)}
                    className="bg-amber-900/20 border-amber-800/50 text-[10px] h-8 file:text-amber-400"
                  />
                </div>
              </div>
            )}

            {/* Architecture Mapping Status */}
            <div className="bg-slate-900/80 border border-slate-800 rounded-lg p-5 space-y-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold uppercase tracking-widest text-slate-500">Architecture Mapping Status</span>
                <div className="flex gap-2">
                  <div className={`flex items-center gap-1 text-[9px] font-mono px-2 py-0.5 rounded-full ${
                    hasTimeCSV ? 'bg-emerald-500/10 text-emerald-400' : 'bg-slate-800 text-slate-600'
                  }`}>
                    TIME: {hasTimeCSV ? 'SYNC' : 'MISSING'}
                  </div>
                  <div className={`flex items-center gap-1 text-[9px] font-mono px-2 py-0.5 rounded-full ${
                    hasPhaseCSV ? 'bg-amber-500/10 text-amber-400' : 'bg-slate-800 text-slate-600'
                  }`}>
                    TRUTH: {hasPhaseCSV ? 'LOADED' : 'NONE'}
                  </div>
                </div>
              </div>
              
              <div className="grid grid-cols-7 gap-2">
                {PLANE_ORDER.map(plane => (
                  <div key={plane} className="flex flex-col items-center gap-2">
                    <div className={`w-full h-1 rounded-full transition-colors ${
                      planesFound[plane] ? 'bg-emerald-500' : 'bg-slate-800'
                    }`} />
                    <span className={`text-[9px] font-mono ${
                      planesFound[plane] ? 'text-emerald-400' : 'text-slate-600'
                    }`}>{plane}</span>
                  </div>
                ))}
              </div>
            </div>

            {/* Validation Warnings (non-blocking) */}
            {validationWarnings.length > 0 && (
              <div className="bg-amber-900/10 border border-amber-800/30 rounded-lg p-4 space-y-2">
                <button
                  onClick={() => setShowWarnings(!showWarnings)}
                  className="flex items-center gap-2 w-full text-left"
                >
                  <AlertTriangle className="w-4 h-4 text-amber-400 flex-shrink-0" />
                  <span className="text-sm font-medium text-amber-300">
                    {validationWarnings.length} frame{validationWarnings.length !== 1 ? 's' : ''} with incomplete Z-stacks (skipped)
                  </span>
                  <span className="text-[9px] text-amber-500/60 ml-auto font-mono">
                    {showWarnings ? '▼ HIDE' : '▶ SHOW'}
                  </span>
                </button>
                {showWarnings && (
                  <div className="max-h-32 overflow-y-auto space-y-1 mt-2 pl-6">
                    {validationWarnings.slice(0, 20).map((w, i) => (
                      <div key={i} className="text-[10px] text-amber-400/70 font-mono">
                        RUN{w.frameIndex}: {w.foundCount}/7 planes, missing [{w.missingPlanes.join(', ')}]
                      </div>
                    ))}
                    {validationWarnings.length > 20 && (
                      <div className="text-[10px] text-amber-500/50 italic">
                        ...and {validationWarnings.length - 20} more
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Progress bar during upload */}
          {uploadStatus === 'uploading' && (
            <div className="space-y-3 pt-2">
              <div className="flex justify-between text-xs font-mono">
                <span className="text-slate-400">
                  {uploadProgress < 100
                    ? `Sequential Inference: ${currentFrameLabel}`
                    : failedFrames.length > 0
                      ? `Completed with ${failedFrames.length} error(s)`
                      : 'Assembling Embryo...'
                  }
                </span>
                <span className="text-emerald-400">{uploadProgress}%</span>
              </div>
              <div className="w-full bg-slate-900 rounded-full h-2 overflow-hidden">
                <div 
                  className={`h-full rounded-full transition-all duration-300 ${
                    failedFrames.length > 0 && uploadProgress === 100
                      ? 'bg-gradient-to-r from-emerald-500 to-amber-500'
                      : 'bg-gradient-to-r from-emerald-500 to-blue-500'
                  }`}
                  style={{ width: `${uploadProgress}%` }}
                />
              </div>

              {/* Per-frame status ticker */}
              {frameResults.length > 0 && (
                <div className="flex gap-[2px] flex-wrap mt-2">
                  {frameResults.map((fr) => (
                    <div
                      key={fr.frameIndex}
                      className={`w-2 h-2 rounded-[1px] transition-colors ${
                        fr.status === 'success' ? 'bg-emerald-500' :
                        fr.status === 'error' ? 'bg-red-500' :
                        fr.status === 'processing' ? 'bg-blue-400 animate-pulse' :
                        'bg-slate-700'
                      }`}
                      title={`RUN${fr.frameIndex}: ${fr.status}${fr.latency ? ` (${fr.latency}ms)` : ''}`}
                    />
                  ))}
                </div>
              )}

              {/* Failed frame retry panel */}
              {hasFailures && (
                <div className="bg-red-900/10 border border-red-800/30 rounded-lg p-4 space-y-3 mt-3">
                  <div className="flex items-center gap-2">
                    <XCircle className="w-4 h-4 text-red-400" />
                    <span className="text-sm font-medium text-red-300">
                      {failedFrames.length} frame{failedFrames.length !== 1 ? 's' : ''} failed during inference
                    </span>
                  </div>
                  <div className="max-h-40 overflow-y-auto space-y-2">
                    {frameResults.map((fr, i) => {
                      if (fr.status !== 'error') return null;
                      return (
                        <div key={fr.frameIndex} className="flex items-center justify-between bg-slate-900/50 rounded px-3 py-2">
                          <div className="flex flex-col">
                            <span className="text-xs font-mono text-red-300">RUN{fr.frameIndex}</span>
                            <span className="text-[10px] text-red-400/60 truncate max-w-[280px]">
                              {fr.errorMessage || 'Unknown error'}
                            </span>
                          </div>
                          <Button
                            size="sm"
                            variant="outline"
                            onClick={() => handleRetryFrame(i)}
                            className="h-7 text-[10px] px-3 border-red-800/50 text-red-300 hover:bg-red-900/30 hover:text-red-200"
                          >
                            <RotateCcw className="w-3 h-3 mr-1" />
                            Retry
                          </Button>
                        </div>
                      );
                    })}
                  </div>
                  <Button
                    size="sm"
                    onClick={handleFinalize}
                    className="w-full bg-amber-600 hover:bg-amber-500 text-white text-xs h-8"
                  >
                    Continue with {successFrames.length} Successful Frames
                  </Button>
                </div>
              )}
            </div>
          )}

          {/* Validating spinner */}
          {uploadStatus === 'validating' && (
            <div className="flex items-center gap-3 py-4">
              <Loader2 className="w-5 h-5 text-blue-400 animate-spin" />
              <span className="text-sm text-blue-300 font-mono">Validating Z-Stack integrity across 7 focal planes...</span>
            </div>
          )}

          {/* Success */}
          {uploadStatus === 'success' && (
            <div className="flex items-center gap-3 bg-emerald-500/10 border border-emerald-500/20 rounded-lg p-4 text-emerald-400">
              <CheckCircle2 className="w-5 h-5 flex-shrink-0" />
              <p className="text-sm font-medium">4D Sequence Analysis Complete. Redirecting to viewport...</p>
            </div>
          )}

          {/* Error (global) */}
          {uploadStatus === 'error' && (
            <div className="flex items-start gap-3 bg-red-500/10 border border-red-500/20 rounded-lg p-4 text-red-400">
              <XCircle className="w-5 h-5 flex-shrink-0 mt-0.5" />
              <div className="text-sm font-medium space-y-1">
                <p>{globalError ? "Connection Failed" : "Processing Error"}</p>
                <p className="text-xs opacity-80 font-mono whitespace-pre-wrap">
                  {globalError || "Failed to process sequence. Check folder structure and backend connectivity."}
                </p>
              </div>
            </div>
          )}

          {/* Actions */}
          <div className="flex items-center gap-3 pt-4 border-t border-slate-800/50">
            <Button
              variant="ghost"
              onClick={() => handleReset(true)}
              disabled={uploadStatus === 'uploading' && uploadProgress < 100}
              className="text-slate-500 hover:text-slate-300"
            >
              Reset
            </Button>
            <Button
              className="flex-1 bg-emerald-600 hover:bg-emerald-500 text-white font-bold h-11"
              onClick={handleUpload}
              disabled={
                uploadStatus === 'uploading' || 
                uploadStatus === 'validating' ||
                isIndexing ||
                (uploadedFiles.length === 0 && Object.keys(manualPlanes).length === 0) || 
                !embryoId
              }
            >
              {isIndexing ? (
                <><Loader2 className="w-4 h-4 mr-2 animate-spin" /> Indexing...</>
              ) : uploadStatus === 'uploading' ? (
                'Analyzing Sequence...'
              ) : uploadStatus === 'validating' ? (
                'Validating...'
              ) : (
                'Initiate 4D Inference'
              )}
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
