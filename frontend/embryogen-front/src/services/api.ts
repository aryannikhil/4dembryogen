export const API_BASE_URL = 'http://localhost:8000';
export const RESET_API_URL = `${API_BASE_URL}/api/v1/reset`;
export const PREDICT_API_URL = `${API_BASE_URL}/api/v1/predict`;

// ── 17-Stage Canonical Mapping ─────────────────────────────────────────────
// Must stay in sync with backend inference.py self.stages
export const CANONICAL_STAGES = [
  'tPB2', 'tPNa', 'tPNf', 't2', 't3', 't4', 't5', 't6', 't7', 't8',
  't9+', 'tM', 'tSB', 'tB', 'tEB', 'tHB', 'tDiscard'
] as const;

export interface MambaPredictionResponse {
  stage: string;
  confidence: number;
  all_probabilities: Record<string, number>;
  optical_flow_magnitude: number; // L2 norm of motion map; always present
  latency_ms?: number;
  // Quantum abnormality prediction (present only when quantum models are trained)
  quantum_abnormality?: {
    prediction: 'normal' | 'abnormal';
    confidence: number;
    model: string;
    n_qubits: number;
  };
}

/**
 * Validates a prediction response has all 17 stages in all_probabilities.
 * Returns an anomaly flag string if incomplete, otherwise undefined.
 */
export function validatePredictionIntegrity(
  res: MambaPredictionResponse
): string | undefined {
  const missing = CANONICAL_STAGES.filter(s => !(s in res.all_probabilities));
  if (missing.length > 0) return `INCOMPLETE_PROBS:${missing.join(',')}`;
  if (res.optical_flow_magnitude === undefined || res.optical_flow_magnitude === null) {
    return 'MISSING_FLOW';
  }
  return undefined;
}

/**
 * Checks if the backend server is reachable.
 */
export const checkBackendHealth = async (): Promise<{ ok: boolean; error?: string }> => {
  try {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 3000);
    const response = await fetch(`${API_BASE_URL}/docs`, {
      method: 'HEAD',
      signal: controller.signal,
    });
    clearTimeout(timeoutId);
    return { ok: response.ok || response.status === 405 };
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      return { ok: false, error: 'Backend server timed out (not responding)' };
    }
    return { ok: false, error: 'Backend server is not running at localhost:8000' };
  }
};

/**
 * Resets the backend temporal cache and frame counter.
 */
export const resetBackendSession = async (): Promise<boolean> => {
  try {
    const response = await fetch(RESET_API_URL, { method: 'POST' });
    return response.ok;
  } catch (err) {
    console.error('Failed to reset backend session:', err);
    return false;
  }
};

export const predictEmbryoFrame = async (
  files: File[],
  frameIndex: number
): Promise<MambaPredictionResponse> => {
  const formData = new FormData();
  files.forEach(file => formData.append('files', file));
  formData.append('frame_index', frameIndex.toString());

  let response: Response;
  try {
    response = await fetch(PREDICT_API_URL, { method: 'POST', body: formData });
  } catch (err) {
    throw new Error('CONNECTION_REFUSED: Backend server is not running at localhost:8000');
  }

  if (!response.ok) {
    const detail = await response.text().catch(() => response.statusText);
    throw new Error(`API error ${response.status}: ${detail}`);
  }

  const data: MambaPredictionResponse = await response.json();

  // Strict check: validate prediction integrity and reject invalid/incomplete data in production
  const anomaly = validatePredictionIntegrity(data);
  if (anomaly) {
    throw new Error(`INTEGRITY_VIOLATION: Backend response failed integrity check with code: ${anomaly}`);
  }
  return data;
};
