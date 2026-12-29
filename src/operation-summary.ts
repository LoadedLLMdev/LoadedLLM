import { bytes, throughput, type OperationSummary } from './types';

export interface QuantSummaryData {
  title: string;
  sourcePrecision?: string | null;
  recipeName: string;
  sourceBytes: number;
  outputBytes: number;
  elapsedSecs: number;
  outputPath?: string | null;
}

export interface DownloadSummaryData {
  title: string;
  downloadedBytes: number;
  elapsedSecs?: number | null;
  avgSpeedBps?: number | null;
  verified: boolean;
  fileCount: number;
  destination?: string | null;
}

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '—';
  if (seconds < 1 && seconds > 0) return '<1s';
  const s = Math.round(seconds);
  if (s < 60) return `${s}s`;
  if (s < 3600) {
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return rem > 0 ? `${m}m ${rem}s` : `${m}m`;
  }
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return m > 0 ? `${h}h ${m}m` : `${h}h`;
}

export function formatDurationMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '<1s';
  return formatDuration(ms / 1000);
}

/**
 * Format an operation summary into clean, readable plain text for clipboard sharing.
 * NEVER includes filesystem paths, drive letters, usernames, credentials, or device identifiers.
 */
export function formatArchiveSummaryForCopy(
  summary: OperationSummary,
  options: { includeModelName?: boolean } = {},
): string {
  const includeModelName = options.includeModelName ?? true;
  const lines: string[] = [];

  if (summary.kind === 'archive') {
    lines.push('LoadedLLM — Archive Results');
    if (includeModelName) lines.push(`Model: ${summary.title}`);
    const pct = summary.originalBytes > 0
      ? ((summary.savedBytes / summary.originalBytes) * 100).toFixed(1)
      : '0.0';
    lines.push(`Original: ${bytes(summary.originalBytes)}`);
    lines.push(`Archived: ${bytes(summary.storedBytes)}`);
    lines.push(`Saved: ${bytes(summary.savedBytes)} (${pct}%)`);
    if (summary.dedupedBytes > 0) lines.push(`Deduplicated: ${bytes(summary.dedupedBytes)}`);
    if (summary.avgSpeedBps > 0) lines.push(`Average compression speed: ${throughput(summary.avgSpeedBps)}`);
    if (summary.compressMs > 0) lines.push(`Compression time: ${formatDurationMs(summary.compressMs)}`);
    if (summary.verifyMs > 0) lines.push(`Verification time: ${formatDurationMs(summary.verifyMs)}`);
    lines.push(`Total time: ${formatDurationMs(summary.totalMs)}`);
    lines.push(`Integrity: ${summary.verifiedSha256 ? 'SHA-256 verified' : 'Not verified'}`);
    return lines.join('\n');
  }

  if (summary.kind === 'restore') {
    lines.push('LoadedLLM — Restore Results');
    if (includeModelName) lines.push(`Model: ${summary.title}`);
    lines.push(`Restored: ${bytes(summary.originalBytes)} (${summary.fileCount} ${summary.fileCount === 1 ? 'file' : 'files'})`);
    if (summary.avgSpeedBps > 0) lines.push(`Average reconstruction speed: ${throughput(summary.avgSpeedBps)}`);
    lines.push(`Total time: ${formatDurationMs(summary.totalMs)}`);
    lines.push(`Integrity: ${summary.verifiedSha256 ? 'SHA-256 verified' : 'Not verified'}`);
    return lines.join('\n');
  }

  if (summary.kind === 'verify') {
    lines.push('LoadedLLM — Verification Results');
    if (includeModelName) lines.push(`Model: ${summary.title}`);
    lines.push(`Verified size: ${bytes(summary.originalBytes)} (${summary.fileCount} ${summary.fileCount === 1 ? 'file' : 'files'})`);
    if (summary.avgSpeedBps > 0) lines.push(`Average verification speed: ${throughput(summary.avgSpeedBps)}`);
    lines.push(`Total time: ${formatDurationMs(summary.totalMs)}`);
    lines.push(`Integrity: ${summary.verifiedSha256 ? 'SHA-256 verified' : 'Not verified'}`);
    return lines.join('\n');
  }

  if (summary.kind === 'export' || summary.kind === 'import') {
    lines.push(`LoadedLLM — ${summary.kind === 'export' ? 'Export' : 'Import'} Results`);
    if (includeModelName) lines.push(`Model: ${summary.title}`);
    lines.push(`Archive size: ${bytes(summary.storedBytes)}`);
    lines.push(`Original size: ${bytes(summary.originalBytes)}`);
    if (summary.avgSpeedBps > 0) lines.push(`Average speed: ${throughput(summary.avgSpeedBps)}`);
    lines.push(`Total time: ${formatDurationMs(summary.totalMs)}`);
    lines.push(`Integrity: ${summary.verifiedSha256 ? 'SHA-256 verified' : 'Not verified'}`);
    return lines.join('\n');
  }

  lines.push('LoadedLLM — Reclaimed Space');
  if (includeModelName) lines.push(`Model: ${summary.title}`);
  lines.push(`Reclaimed: ${bytes(summary.savedBytes)} (${summary.fileCount} ${summary.fileCount === 1 ? 'file' : 'files'})`);
  lines.push(`Total time: ${formatDurationMs(summary.totalMs)}`);
  lines.push(`Integrity: ${summary.verifiedSha256 ? 'SHA-256 verified before deletion' : 'Not verified'}`);
  return lines.join('\n');
}

export function formatQuantSummaryForCopy(
  summary: QuantSummaryData,
  options: { includeModelName?: boolean } = {},
): string {
  const includeModelName = options.includeModelName ?? true;
  const lines = ['LoadedLLM — Quantization Results'];
  if (includeModelName) lines.push(`Model: ${summary.title}`);
  if (summary.sourcePrecision) lines.push(`Source precision: ${summary.sourcePrecision}`);
  lines.push(`Output quantization: ${summary.recipeName}`);
  if (summary.sourceBytes > 0) lines.push(`Original size: ${bytes(summary.sourceBytes)}`);
  if (summary.outputBytes > 0) lines.push(`Output size: ${bytes(summary.outputBytes)}`);
  if (summary.sourceBytes > 0 && summary.outputBytes > 0) {
    const diff = summary.sourceBytes - summary.outputBytes;
    const pct = ((Math.abs(diff) / summary.sourceBytes) * 100).toFixed(1);
    lines.push(`Storage difference: ${diff >= 0 ? '-' : '+'}${bytes(Math.abs(diff))} (${pct}% ${diff >= 0 ? 'smaller' : 'larger'})`);
  }
  if (summary.elapsedSecs > 0) lines.push(`Processing time: ${formatDuration(summary.elapsedSecs)}`);
  return lines.join('\n');
}

export function formatDownloadSummaryForCopy(
  summary: DownloadSummaryData,
  options: { includeModelName?: boolean } = {},
): string {
  const includeModelName = options.includeModelName ?? true;
  const lines = ['LoadedLLM — Download Results'];
  if (includeModelName) lines.push(`Model: ${summary.title}`);
  lines.push(`Downloaded: ${bytes(summary.downloadedBytes)} (${summary.fileCount} ${summary.fileCount === 1 ? 'file' : 'files'})`);
  if (summary.avgSpeedBps && summary.avgSpeedBps > 0) lines.push(`Average speed: ${throughput(summary.avgSpeedBps)}`);
  if (summary.elapsedSecs && summary.elapsedSecs > 0) lines.push(`Elapsed time: ${formatDuration(summary.elapsedSecs)}`);
  lines.push(`Verification: ${summary.verified ? 'Integrity verified' : 'Completed'}`);
  return lines.join('\n');
}

/**
 * Translate raw backend/OS error strings into concise, actionable messages while keeping
 * the original diagnostic detail available on demand.
 */
export function humanizeError(raw: string): { summary: string; detail?: string } {
  const msg = raw.trim();
  if (!msg) return { summary: 'An unexpected error occurred.' };
  const low = msg.toLowerCase();
  if (low.includes('not enough free space') || low.includes('disk full') || low.includes('no space left')) {
    return { summary: msg };
  }
  if (low.includes('already contains') || low.includes('already exists')) {
    return {
      summary: 'Destination already contains existing files. Choose a different folder so nothing is overwritten.',
      detail: msg,
    };
  }
  if (low.includes('already running')) {
    return { summary: msg };
  }
  if (low.includes('access is denied') || low.includes('permission denied') || low.includes('os error 5')) {
    return {
      summary: 'Permission denied while accessing a file or folder. Check folder permissions or close other apps using this model.',
      detail: msg,
    };
  }
  if (low.includes('cannot find the path') || low.includes('no such file') || low.includes('os error 2') || low.includes('os error 3')) {
    return {
      summary: 'A required file or drive is no longer available. Check that external drives are connected and rescan your library.',
      detail: msg,
    };
  }
  if (low.includes('sha-256') || low.includes('blake3') || low.includes('mismatch') || low.includes('corrupt')) {
    return {
      summary: 'Integrity verification failed — data did not match its expected checksum. No original files were removed.',
      detail: msg,
    };
  }
  if (low.includes('timed out') || low.includes('timeout') || low.includes('dns') || low.includes('connection')) {
    return {
      summary: 'Network connection interrupted. Check your internet connection and retry — completed progress is preserved.',
      detail: msg,
    };
  }
  return { summary: msg };
}
