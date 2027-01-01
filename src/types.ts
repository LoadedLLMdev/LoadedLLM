export interface Facts {
  name?: string | null;
  organization?: string | null;
  family?: string | null;
  architecture?: string | null;
  quantization?: string | null;
  parameters?: number | null;
  parameterNote?: string | null;
  elements?: number | null;
  context?: number | null;
  license?: string | null;
  description?: string | null;
  uses?: string | null;
  strengths?: string | null;
  limitations?: string | null;
  inputs?: string | null;
  outputs?: string | null;
  kind?: string | null;
  capabilities?: string[];
}

export interface LocalFile {
  path: string;
  root: string;
  filename: string;
  format: string;
  size: number;
  added: number;
  modified: number;
  group: string;
  title: string;
  variant: string;
  shard?: [number, number] | null;
  facts: Facts;
  hash?: string | null;
  issue?: string | null;
  metadata?: Record<string, unknown>;
}

export interface Profile {
  favorite: boolean;
  notes: string;
  tags: string[];
  collections: string[];
  repo?: string | null;
  facts: Facts;
}

export interface RemoteFile {
  name: string;
  size?: number | null;
  hash?: string | null;
}

export interface Repo {
  id: string;
  revision?: string;
  facts: Facts;
  readme?: string;
  related?: RemoteFile[];
}

export interface Root { path: string; skipped?: number; issue?: string | null }

export interface Catalog {
  revision: number;
  roots: Root[];
  files: LocalFile[];
  profiles: Record<string, Profile>;
  remote: Record<string, Repo>;
  collections: string[];
  offline: boolean;
  autoLookup: boolean;
  scanning: boolean;
  drives?: Record<string, { free: number; total: number }>;
  archiveStore?: string;
  hfTokenConfigured?: boolean;
  hfTokenIssue?: string | null;
}

export interface ArchiveProgress {
  stage: string;
  modelTitle: string;
  currentFile: string;
  bytesDone: number;
  bytesTotal: number;
  compressedSoFar: number;
  dedupedSoFar: number;
  deltaChunksSoFar: number;
  speedBps: number;
}

export interface ArchiveStats {
  modelId: string;
  title: string;
  originalBytes: number;
  newPhysicalBytes: number;
  referencedPhysicalBytes: number;
  dedupedBytes: number;
  deltaChunks: number;
  totalChunks: number;
  compressMs: number;
  verifyMs: number;
  verifiedSha256: boolean;
  baseModels: string[];
  originalPaths: string[];
}

export interface OperationSummary {
  kind: 'archive' | 'restore' | 'verify' | 'export' | 'import' | 'delete_originals';
  title: string;
  originalBytes: number;
  storedBytes: number;
  savedBytes: number;
  dedupedBytes: number;
  deltaChunks: number;
  fileCount: number;
  compressMs: number;
  verifyMs: number;
  totalMs: number;
  avgSpeedBps: number;
  verifiedSha256: boolean;
  destination?: string | null;
  destinationInLibrary: boolean;
}

export interface RestorePlan {
  modelId: string;
  title: string;
  fileCount: number;
  requiredBytes: number;
  requiredWithReserve: number;
  originalDir: string;
  originalInLibrary: boolean;
  originalConflicts: string[];
  effectiveDir: string;
  destConflicts: string[];
  destInLibrary: boolean;
  availableBytes?: number | null;
  drive: string;
  enoughSpace: boolean;
  shortfallBytes: number;
}

export interface ArchiveJobStatus {
  kind: 'archive' | 'restore' | 'verify' | 'export' | 'import' | 'delete_originals';
  state: 'running' | 'done' | 'failed' | 'cancelled';
  modelIndex: number;
  modelCount: number;
  progress?: ArchiveProgress | null;
  results: ArchiveStats[];
  message?: string | null;
  error?: string | null;
  elapsedSecs?: number;
  stageEtaSecs?: number | null;
  smoothedSpeedBps?: number;
  stalled?: boolean;
  cancellable?: boolean;
  summary?: OperationSummary | null;
}

export interface ArchivedFileInfo {
  relPath: string;
  originalPath: string;
  format: string;
  byteLen: number;
  sha256: string;
}

export interface ArchivedModelInfo {
  modelId: string;
  title: string;
  createdUtc: number;
  sourceRoot: string;
  sourceRepo?: string | null;
  mode: string;
  originalBytes: number;
  referencedPhysicalBytes: number;
  exclusivePhysicalBytes: number;
  dedupedBytes: number;
  deltaChunks: number;
  totalChunks: number;
  baseModels: string[];
  sharedWithModels: string[];
  verifiedSha256: boolean;
  fileCount: number;
  files: ArchivedFileInfo[];
}

export interface StoreSummary {
  storePath: string;
  modelCount: number;
  totalLogicalBytes: number;
  totalPhysicalBytes: number;
  totalSavedBytes: number;
  savingsPct: number;
  liveBlobCount: number;
  models: ArchivedModelInfo[];
  indexUsagePct?: number;
  indexWarning?: string | null;
}

export interface ArchiveOverview {
  revision?: number;
  storePath: string;
  summary: StoreSummary;
  job?: ArchiveJobStatus | null;
}

export interface EstimateModelResult {
  modelId: string;
  title: string;
  originalBytes: number;
  estimatedStoredBytes: number;
  estimatedSavedBytes: number;
  estimatedSavingsPct: number;
  primaryDtype: string;
  detectedBase?: string | null;
  lowSavingsWarning: boolean;
}

export interface EstimateSummary {
  models: EstimateModelResult[];
  totalOriginalBytes: number;
  totalEstimatedStoredBytes: number;
  totalEstimatedSavedBytes: number;
  totalSavingsPct: number;
  warning?: string | null;
}

export interface Transfer {
  id: string;
  repo: string;
  file: RemoteFile;
  root: string;
  state: 'queued' | 'running' | 'paused' | 'failed' | 'complete';
  received: number;
  total?: number | null;
  speed: number;
  error?: string | null;
}

export const transferGroupKey = (job: Transfer) => JSON.stringify([job.repo.toLowerCase(), isLinuxPlatform() ? job.root : job.root.toLowerCase()]);
export const isActiveTransfer = (job: Transfer) => job.state === 'running' || job.state === 'queued';

export interface Variant {
  id: string;
  files: LocalFile[];
  quantization?: string | null;
  format: string;
  size: number;
  missing: number;
}

export interface Model {
  id: string;
  title: string;
  creator?: string;
  files: LocalFile[];
  companions: LocalFile[];
  storageFiles: LocalFile[];
  variants: Variant[];
  facts: Facts;
  profile: Profile;
  repo?: Repo;
  size: number;
  added: number;
}

export const emptyProfile: Profile = { favorite: false, notes: '', tags: [], collections: [], facts: {} };
export const emptyCatalog: Catalog = { revision: 0, roots: [], files: [], profiles: {}, remote: {}, collections: [], offline: false, autoLookup: false, scanning: false };

export const unknown = 'Unknown';
export const text = (value?: string | null) => value || unknown;

export function isMacPlatform(): boolean {
  return typeof navigator !== 'undefined' && /Macintosh|Mac OS X/i.test(navigator.userAgent || '');
}

export function isLinuxPlatform(): boolean {
  return typeof navigator !== 'undefined' && /Linux/i.test(navigator.platform || navigator.userAgent || '');
}

export function revealLabel(): string {
  if (isLinuxPlatform()) return 'Show in file manager';
  return isMacPlatform() ? 'Reveal in Finder' : 'Show in Explorer';
}

export function formatVolumeLabel(volume: string): string {
  if (!volume) return 'Storage';
  // Only append "Drive" for Windows drive letters like "C:" or "D:".
  return /^[A-Za-z]:$/.test(volume.trim()) ? `${volume.trim()} Drive` : volume;
}

export function bytes(size: number) {
  const units = ['B', 'KB', 'MB', 'GB', 'TB', 'PB'];
  const power = size > 0 ? Math.min(Math.floor(Math.log(size) / Math.log(1024)), units.length - 1) : 0;
  const value = size / 1024 ** power;
  return `${value.toLocaleString(undefined, { maximumFractionDigits: power && value < 10 ? 2 : power ? 1 : 0 })} ${units[power]}`;
}

export function throughput(bps: number) {
  if (bps >= 100 * 1024 * 1024) {
    const gb = bps / 1024 ** 3;
    return `${gb.toLocaleString(undefined, { minimumFractionDigits: gb < 10 ? 2 : 1, maximumFractionDigits: gb < 10 ? 2 : 1 })} GB/s`;
  }
  return `${bytes(bps)}/s`;
}

export function count(value?: number | null) {
  if (value == null) return unknown;
  return Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 }).format(value);
}

export function localPath(path: string) {
  const prefix = '\\\\?\\';
  if (path.startsWith(prefix + 'UNC\\')) return '\\\\' + path.slice(8);
  return path.startsWith(prefix) ? path.slice(4) : path;
}

export function drive(path: string, drives?: Catalog['drives']) {
  const local = localPath(path);
  const win = local.match(/^[a-z]:/i)?.[0].toUpperCase() || local.match(/^\\\\[^\\]+\\[^\\]+/)?.[0];
  if (win) return win;
  if (local.startsWith('/') && (isLinuxPlatform() || (drives && Object.keys(drives).some(key => key.startsWith('/'))))) {
    // Match whole path components, starting with the most specific mount.
    let parent = local;
    while (parent) {
      if (drives && Object.hasOwn(drives, parent)) return parent;
      parent = parent.slice(0, parent.lastIndexOf('/'));
    }
    return '/';
  }
  const macVol = local.match(/^\/Volumes\/([^/]+)/)?.[1];
  if (macVol) return macVol;
  if (local.startsWith('/')) return 'Macintosh HD';
  return 'Other';
}

export function basename(path: string) { return localPath(path).split(/[\\/]/).filter(Boolean).at(-1) || path; }

function mergeFacts(...sources: (Facts | undefined)[]) {
  const facts: Facts = {};
  for (const source of sources) {
    if (!source) continue;
    for (const [key, value] of Object.entries(source)) {
      if (value != null && value !== '') Object.assign(facts, { [key]: value });
    }
  }
  facts.capabilities = [...new Set(sources.flatMap(source => source?.capabilities || []))];
  return facts;
}

const parentFolder = (path: string) => path.replace(/[\\/][^\\/]+$/, '');
const componentFolders = new Map([
  ['audio-tokenizer', 'Audio tokenizer'], ['audio-encoder', 'Audio encoder'],
  ['vision-tower', 'Vision encoder'], ['vision-encoder', 'Vision encoder'], ['projector', 'Vision projector'],
  ['dspark', 'Speculative drafter'], ['dflash', 'Speculative drafter'], ['mtp', 'Speculative drafter']
]);

function folderRole(folder: string) {
  return componentFolders.get(basename(folder).toLowerCase().replace(/_/g, '-'));
}

export function companionRole(file: LocalFile) {
  if (/^mmproj[-_.]/i.test(file.filename)) return 'Vision projector';
  if (/^(?:dspark|dflash|mtp)[-_.]/i.test(file.filename) || file.facts.architecture?.toLowerCase() === 'dflash') return 'Speculative drafter';
  if (/^imatrix(?:[-_.].*)?$/i.test(file.filename) || /[-_.]imatrix\.gguf$/i.test(file.filename)) return 'Importance matrix';
  return folderRole(parentFolder(file.path));
}

export function archivedMaster(files: ArchivedFileInfo[]) {
  const choices = files.filter(f => f.format === 'GGUF' &&
    !/(?:^|[\\/])(?:mmproj|imatrix|dspark|dflash|mtp|projector|vision-tower|vision-encoder|audio-tokenizer|audio-encoder)[-_.\\/]/i.test(f.relPath) &&
    !/mmproj|imatrix|dspark|dflash/i.test(basename(f.relPath)));
  function precision(file: ArchivedFileInfo) {
    const name = basename(file.relPath);
    return filenameQuant(name) || name.match(/BF16|FP?16|FP?32/i)?.[0].toUpperCase() || null;
  }
  const rank = (f: ArchivedFileInfo) => (/^(BF16|FP?16|FP?32)$/.test(precision(f) || '') ? 2 : 0)
    + Number(basename(f.relPath).includes('00001-of-'));
  const first = choices.sort((a,b) => rank(b) - rank(a) || b.byteLen - a.byteLen ||
    (a.relPath < b.relPath ? -1 : a.relPath > b.relPath ? 1 : 0))[0];
  return first && {file: first, precision: precision(first)};
}

function filenameQuant(filename: string) {
  const stem = filename.replace(/\.[^.]+$/, '').replace(/[-_.]\d{1,5}-of-\d{1,5}$/i, '');
  const match = stem.match(/[-_.]((?:UD-)?(?:IQ[1-8][A-Z0-9_]*|Q[1-8][A-Z0-9_]*(?:-XL)?)|TQ[12]_[01]|MXFP4(?:_MOE)?|NVFP4|INT[48]|AWQ|GPTQ)$/i);
  return match ? match[1].toUpperCase() : null;
}

function componentParent(file: LocalFile) {
  const folder = parentFolder(file.path);
  if (folderRole(folder)) return parentFolder(folder);
  if (companionRole(file)) return folder;
}

function hfPackage(file: LocalFile) {
  const normalize = (path: string) => localPath(path).replace(/\//g, '\\').replace(/\\+$/, '').toLowerCase();
  const root = normalize(file.root);
  const path = normalize(file.path);
  const prefix = `${root}\\hugging face\\`;
  if (!path.startsWith(prefix)) return;
  const [owner, repository, entry] = path.slice(prefix.length).split('\\');
  if (owner && repository && entry) return `${prefix}${owner}\\${repository}`;
}

export function group(files: LocalFile[], profiles: Catalog['profiles'], remotes: Catalog['remote']): Model[] {
  const groups = groupFiles(files, file => file.group);
  const weights = files.filter(file => !componentParent(file));
  const owners = groupFiles(weights, file => parentFolder(file.path));
  const packages = groupFiles(weights.filter(file => hfPackage(file)), file => hfPackage(file)!);
  const companions = new Map<string, LocalFile[]>();
  const countedBy = new Map<string, string>();
  for (const [id, items] of groups) {
    const parent = componentParent(items[0]);
    if (!parent || !items.every(file => componentParent(file) === parent)) continue;
    const repo = remotes[id]?.id.toLowerCase();
    const compatible = (file: LocalFile) => {
      const ownerRepo = remotes[file.group]?.id.toLowerCase();
      return file.root === items[0].root && (!repo || !ownerRepo || repo === ownerRepo);
    };
    const direct = [...new Set((owners.get(parent) || []).filter(compatible).map(file => file.group))];
    const packageId = hfPackage(items[0]);
    const available = packageId ? (packages.get(packageId) || []).filter(compatible) : [];
    const byGroup = groupFiles(available, file => file.group);
    const names = [...byGroup.values()].map(parts => parts.find(file => file.facts.name)?.facts.name?.trim().toLowerCase());
    const sameModel = names.length > 1 && names[0] && names.every(name => name === names[0]);
    const candidates = direct.length === 1 ? direct : byGroup.size === 1 || sameModel ? [...byGroup.keys()].sort() : [];
    if (!candidates.length) {
      if (items.every(file => companionRole(file) === 'Importance matrix')) groups.delete(id);
      continue;
    }
    for (const owner of candidates) companions.set(owner, [...(companions.get(owner) || []), ...items]);
    // Shared files are visible from each download, but their disk usage is counted once.
    for (const file of items) countedBy.set(file.path, candidates[0]);
    groups.delete(id);
  }
  return [...groups].map(([id, items]) => {
    const variants: Variant[] = [...groupFiles(items, file => file.variant)].map(([variantId, parts]) => {
      const ordered = parts.slice().sort((a, b) => (a.shard?.[0] || 0) - (b.shard?.[0] || 0));
      const total = Math.max(...ordered.map(file => file.shard?.[1] || 1));
      const rawQuant = ordered.find(file => file.facts.quantization)?.facts.quantization;
      const fileQuant = ordered.map(file => filenameQuant(file.filename)).find(Boolean) || null;
      const quantization = fileQuant && (!rawQuant || /^(?:BF16|F16|F32|FP16|FP32)$/i.test(rawQuant) || fileQuant.startsWith('UD-'))
        ? fileQuant : rawQuant;
      return {
        id: variantId, files: ordered, format: ordered[0].format,
        quantization,
        size: ordered.reduce((sum, file) => sum + file.size, 0),
        missing: Math.max(0, total - new Set(ordered.map(file => file.shard?.[0] || 1)).size)
      };
    });
    variants.sort((a, b) => a.missing - b.missing || b.size - a.size);
    const primary = variants[0];
    const profile = profiles[id] || emptyProfile;
    const repo = remotes[id];
    const fileFacts = primary.files.find(file => !file.issue)?.facts || primary.files[0].facts;
    const elements = primary.missing || primary.files.some(file => !file.facts.elements)
      ? null : primary.files.reduce((sum, file) => sum + (file.facts.elements || 0), 0);
    const siblingFacts = mergeFacts(...items.map(file => {
      const { elements: _elements, parameters: _parameters, quantization: _quantization, ...descriptive } = file.facts;
      return descriptive;
    }));
    const facts = mergeFacts(repo?.facts, siblingFacts, { ...fileFacts, elements, quantization: primary.quantization });
    const companion = primary.files.every(file => componentParent(file) || /(?:^|[-_.])(?:lora|adapter)(?:[-_.]|$)/i.test(file.filename));
    if (companion) {
      facts.parameters = fileFacts.parameters;
      facts.parameterNote = null;
      facts.elements = null;
      facts.inputs = fileFacts.inputs;
      facts.outputs = fileFacts.outputs;
      facts.capabilities = fileFacts.capabilities || [];
    } else if (repo?.facts.parameterNote) {
      facts.parameters = repo.facts.parameters;
    } else if (!fileFacts.parameters && elements && facts.parameters && facts.parameters * 8 < elements) {
      facts.parameters = null;
    }
    if (!companion && primary.format === 'GGUF' && repo?.id.toLowerCase() === 'atomicchat/qwen4-35b-a3b-uncensored-gguf') {
      facts.inputs = 'Text, images with a vision projector';
    }
    Object.assign(facts, mergeFacts(facts, profile.facts));
    if (!facts.organization && repo) facts.organization = repo.id.split('/')[0];
    const associated = companions.get(id) || [];
    // Shared companions belong to one model for both library and per-drive totals.
    const storageFiles = associated.length ? [...items, ...associated.filter(file => countedBy.get(file.path) === id)] : items;
    const repoId = repo?.id.toLowerCase();
    const inkling = !companion && (fileFacts.architecture === 'inkling2_loop'
      || repoId === 'thinkingmachines/inkling-2-mini'
      || repoId === 'unsloth/inkling-2-mini-gguf');
    return {
      id, title: facts.name || items[0].title, creator: inkling ? 'Thinking Machines Lab' : undefined,
      files: [...items, ...associated], companions: associated, variants, facts, profile, repo,
      storageFiles, size: storageFiles
        .reduce((sum, file) => sum + file.size, 0),
      added: Math.min(...items.map(file => file.added))
    };
  });
}

export function groupFiles<T>(items: T[], get: (item: T) => string) {
  const result = new Map<string, T[]>();
  for (const item of items) {
    const key = get(item);
    if (!result.has(key)) result.set(key, []);
    result.get(key)!.push(item);
  }
  return result;
}

export function parameterLabel(facts: Facts) {
  return facts.parameters ? count(facts.parameters) : facts.elements ? '~' + count(facts.elements) : unknown;
}

export function term(value: string) {
  if (value === 'image-text-to-text') return 'Vision';
  return value.replace(/[-_]/g, ' ').replace(/\b\w/, first => first.toUpperCase());
}

