/**
 * Natural Sort for RUN1, RUN2, RUN10 filenames
 */
export const naturalSort = (filenames: string[]): string[] => {
  const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });
  return [...filenames].sort(collator.compare);
};

export interface ZStackFrame {
  frameIdx: number;
  files: File[];
  hpi?: number;
  groundTruth?: string;
}

// ── 17-Stage Canonical Mapping ─────────────────────────────────────────────
export const CANONICAL_STAGES = [
  'tPB2', 'tPNa', 'tPNf', 't2', 't3', 't4', 't5', 't6', 't7', 't8',
  't9+', 'tM', 'tSB', 'tB', 'tEB', 'tHB', 'tDiscard'
] as const;

/**
 * All 7 focal plane folder names — in order from most-negative to most-positive focus.
 */
export const PLANE_ORDER = ['F-45', 'F-30', 'F-15', 'F0', 'F15', 'F30', 'F45'] as const;

// Sorted longest-first so 'F-45' is checked before 'F45', preventing false matches
const PLANES_BY_LENGTH = [...PLANE_ORDER].sort((a, b) => b.length - a.length);

/**
 * Extracts the parent folder name from a file's relative path.
 * e.g. "AA83-7/F0/img.jpg" → "F0"
 * e.g. "F-45/img.jpg"      → "F-45"
 * e.g. "img.jpg"           → null (no parent folder)
 */
function getParentFolder(file: File): string | null {
  const path = file.webkitRelativePath || '';
  if (!path) return null;
  // Normalise to forward slashes (browsers should already do this, but belt-and-suspenders)
  const parts = path.replace(/\\/g, '/').split('/');
  // parts = ["AA83-7", "F0", "img.jpg"] → parent folder is parts[parts.length - 2]
  if (parts.length >= 2) return parts[parts.length - 2];
  return null;
}

/**
 * Detects which focal plane a file belongs to.
 * Strategy 1: Check the parent folder name directly (most reliable on all OSes)
 * Strategy 2: Regex boundary match in the full path (fallback)
 */
export function detectPlane(file: File): string | null {
  // Fast path: direct parent folder comparison (case-insensitive)
  const parent = getParentFolder(file);
  if (parent) {
    const upperParent = parent.toUpperCase();
    for (const plane of PLANES_BY_LENGTH) {
      if (upperParent === plane.toUpperCase()) return plane;
    }
  }

  // Fallback: scan the full path with a regex boundary check
  const path = file.webkitRelativePath || file.name;
  for (const plane of PLANES_BY_LENGTH) {
    const escaped = plane.replace(/[-]/g, '\\-');
    // Match plane name as a folder segment: preceded and followed by / \ or string boundary
    const regex = new RegExp(`(^|[/\\\\])${escaped}([/\\\\]|$)`, 'i');
    if (regex.test(path)) return plane;
  }

  return null;
}

/**
 * ROBUST FRAME ASSEMBLER
 *
 * Groups files into Z-stacks by RUN index.
 * Works in two modes:
 *   1. Path-aware: uses webkitRelativePath to group files from different plane folders
 *   2. Name-only: falls back to just the RUN number in file.name
 *
 * Returns Map<runIndex, File[]> where each array contains 1–7 files.
 */
export const assembleZStacks = (allFiles: File[]): Map<number, File[]> => {
  const frameGroups = new Map<number, File[]>();

  allFiles.forEach(file => {
    // Primary: match RUN{n} in the filename (most reliable source of frame index)
    let match = file.name.match(/RUN(\d+)/i);

    // Secondary: check the relative path if filename alone has no match
    if (!match && file.webkitRelativePath) {
      match = file.webkitRelativePath.match(/RUN(\d+)/i);
    }

    if (match) {
      const runIndex = parseInt(match[1], 10);
      if (!frameGroups.has(runIndex)) frameGroups.set(runIndex, []);
      frameGroups.get(runIndex)!.push(file);
    }
  });

  return frameGroups;
};

// ── Time / Phase CSV Parsers ───────────────────────────────────────────────

export interface ParseTimeResult {
  hpiMap: Record<number, number>;
}

/**
 * Parses timeElapsed.csv → { frameIndex: hoursPostInsemination }
 * Handles headers, messy CSV lines, and whitespace.
 */
export const parseTimeElapsed = async (file: File): Promise<Record<number, number>> => {
  try {
    const text = await file.text();
    const rows = text.split(/\r?\n/).filter(line => line.trim() !== '');
    const hpiMap: Record<number, number> = {};
    const startIdx = isNaN(parseInt(rows[0].split(',')[0])) ? 1 : 0;
    for (let i = startIdx; i < rows.length; i++) {
      const parts = rows[i].split(',').map(s => s.trim());
      if (parts.length >= 2) {
        const frameIdx = parseInt(parts[0], 10);
        const hpi = parseFloat(parts[1]);
        if (!isNaN(frameIdx) && !isNaN(hpi)) hpiMap[frameIdx] = hpi;
      }
    }
    return hpiMap;
  } catch (err) {
    console.error('Error parsing timeElapsed.csv:', err);
    return {};
  }
};

export interface PhaseAnnotation {
  stage: string;
  startFrame: number;
  endFrame: number;
}

/**
 * Parses phases.csv → array of stage annotations
 */
export const parsePhases = async (file: File): Promise<PhaseAnnotation[]> => {
  try {
    const text = await file.text();
    const rows = text.split(/\r?\n/).filter(line => line.trim() !== '');
    const annotations: PhaseAnnotation[] = [];
    const startIdx = (rows[0].toLowerCase().includes('stage') || rows[0].toLowerCase().includes('start')) ? 1 : 0;
    for (let i = startIdx; i < rows.length; i++) {
      const parts = rows[i].split(',').map(s => s.trim());
      if (parts.length >= 3) {
        annotations.push({
          stage: parts[0],
          startFrame: parseInt(parts[1], 10),
          endFrame: parseInt(parts[2], 10),
        });
      }
    }
    return annotations;
  } catch (err) {
    console.error('Error parsing phases.csv:', err);
    return [];
  }
};
