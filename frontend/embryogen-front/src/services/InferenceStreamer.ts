import { predictEmbryoFrame, MambaPredictionResponse } from './api';

export type StreamingProgressCallback = (
  progress: number, 
  currentFrameIdx: number, 
  latencyMs?: number
) => void;

export type StreamingCompleteCallback = (results: any[]) => void;

export class InferenceStreamer {
  private queue: { files: File[], frameIndex: number }[] = [];
  private isProcessing: boolean = false;
  private results: any[] = [];
  private totalFrames: number = 0;
  private onProgress?: StreamingProgressCallback;
  private onComplete?: StreamingCompleteCallback;
  private onError?: (err: Error) => void;
  // State for latency-aware throttling
  private latencyHistory: number[] = [];

  constructor(
    frames: { files: File[], frameIndex: number }[],
    onProgress?: StreamingProgressCallback,
    onComplete?: StreamingCompleteCallback,
    onError?: (err: Error) => void
  ) {
    // Ensure strict sequential ordering
    this.queue = [...frames].sort((a, b) => a.frameIndex - b.frameIndex);
    this.totalFrames = this.queue.length;
    this.onProgress = onProgress;
    this.onComplete = onComplete;
    this.onError = onError;
  }

  public async start() {
    if (this.isProcessing || this.queue.length === 0) return;
    this.isProcessing = true;
    this.processNext();
  }

  private async processNext() {
    if (this.queue.length === 0) {
      this.isProcessing = false;
      if (this.onComplete) this.onComplete(this.results);
      return;
    }

    const nextBatch = this.queue.shift();
    if (!nextBatch) return;

    try {
      const startTime = performance.now();
      
      const res = await predictEmbryoFrame(nextBatch.files, nextBatch.frameIndex);
      
      const endTime = performance.now();
      const latency = Math.round(endTime - startTime);
      
      this.latencyHistory.push(latency);
      if (this.latencyHistory.length > 5) this.latencyHistory.shift();

      this.results.push({
        frameIndex: nextBatch.frameIndex,
        prediction: res,
        latency
      });

      const progress = Math.round((this.results.length / this.totalFrames) * 100);
      if (this.onProgress) {
        this.onProgress(progress, nextBatch.frameIndex, latency);
      }

      // Latency-Aware Throttling Logic
      // If average latency over last 5 frames > 1500ms, throttle frontend feed to prevent browser memory spike
      const avgLatency = this.latencyHistory.reduce((a, b) => a + b, 0) / this.latencyHistory.length;
      if (avgLatency > 1500 && this.queue.length > 0) {
        console.warn(`[Streamer] High backend latency (${Math.round(avgLatency)}ms detected). Delaying next batch by 500ms.`);
        await new Promise(resolve => setTimeout(resolve, 500));
      } else {
        // Yield thread slightly so UI remains responsive while preparing FormData
        await new Promise(resolve => setTimeout(resolve, 10));
      }

      this.processNext();
    } catch (err) {
      this.isProcessing = false;
      if (this.onError) this.onError(err instanceof Error ? err : new Error(String(err)));
    }
  }

  public stop() {
    this.queue = [];
    this.isProcessing = false;
  }
}
