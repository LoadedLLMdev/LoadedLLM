import type { RemoteFile } from './types';

export interface DownloadOption {
  id: string;
  label: string;
  subtitle: string;
  badge?: string;
  tier: 'recommended' | 'master' | 'high' | 'small' | 'other';
  quant: string;
  files: RemoteFile[];
  totalBytes: number;
}

export interface CompanionOption {
  id: 'mmproj' | 'mtp';
  label: string;
  description: string;
  defaultChecked: boolean;
  file: RemoteFile;
}

export interface ClassifiedRepo {
  kind: 'gguf' | 'safetensors' | 'other';
  options: DownloadOption[];
  companions: CompanionOption[];
  autoMetadata: RemoteFile[];
  defaultOptionId?: string;
}

const SHARD_RE = /[-_.](\d{1,5})-of-(\d{1,5})(?=\.[^.]+$)/i;
const QUANT_RE = /(?:^|[-_./\\])((?:UD-)?(?:IQ[1-4]_[A-Z]+|Q[2-8]_K(?:_[A-Z]+)?|Q[458]_[01]|TQ[12]_0|NVFP4|MXFP4(?:_MOE)?|BF16|FP?16|FP?32))(?=$|[-_./\\])/i;

function basename(name: string) {
  return name.split(/[\\/]/).at(-1) || name;
}

const MAX_AUTO_METADATA_JSON_BYTES = 64 * 1024 * 1024;
const MAX_AUTO_METADATA_FILES = 16;
const MAX_AUTO_METADATA_TOTAL_BYTES = 384 * 1024 * 1024;

function isMetadataFile(file: RemoteFile) {
  const name = file.name;
  const low = basename(name).toLowerCase();
  const isRoot = !name.includes('/') && !name.includes('\\');
  const isSmallJson = file.size != null && file.size <= MAX_AUTO_METADATA_JSON_BYTES;
  // Do NOT auto-download imatrix.gguf into model folders (quantize.rs caches imatrix separately on demand).
  return isRoot && isSmallJson && (
    low === 'config.json'
    || low === 'generation_config.json'
    || low === 'tokenizer.json'
    || low === 'tokenizer_config.json'
    || low === 'special_tokens_map.json'
    || low.endsWith('.index.json')
  );
}

function isImatrixFile(name: string) {
  const low = basename(name).toLowerCase();
  return low === 'imatrix.gguf'
    || low === 'imatrix_unsloth.gguf'
    || (low.includes('imatrix') && (low.endsWith('.gguf') || low.endsWith('.dat')));
}

function isReadme(name: string) {
  return basename(name).toLowerCase().endsWith('.md');
}

function isMmproj(name: string) {
  return /(?:^|[\\/])mmproj[-_.]/i.test(name);
}

function isMtpOrDrafter(name: string) {
  const low = name.toLowerCase();
  return /(?:^|[\\/])(?:mtp|dflash|dspark)[\\/]/i.test(low)
    || /(?:^|[\\/])(?:mtp|dflash|dspark)[-_.]/i.test(low);
}

function quantTierAndLabel(quant: string): {
  tier: DownloadOption['tier'];
  label: string;
  subtitle: string;
  badge?: string;
  rank: number;
} {
  const q = quant.toUpperCase();
  if (q === 'UD-Q4_K_XL') return { tier: 'recommended', label: `Balanced (${q})`, subtitle: 'Unsloth Dynamic 4-bit — best size vs. quality', badge: 'Recommended', rank: 1 };
  if (q === 'UD-Q4_K_M') return { tier: 'recommended', label: `Balanced (${q})`, subtitle: 'Unsloth Dynamic 4-bit — great everyday quality', badge: 'Recommended', rank: 2 };
  if (q === 'Q4_K_M') return { tier: 'recommended', label: `Balanced (${q})`, subtitle: 'Standard 4-bit — good size vs. quality', badge: 'Recommended', rank: 3 };
  if (q === 'BF16') return { tier: 'master', label: `Full quality master (${q})`, subtitle: 'Full precision · Archive or quantize offline', badge: 'Master', rank: 4 };
  if (q === 'F16' || q === 'FP16') return { tier: 'master', label: `Full quality master (${q})`, subtitle: 'Full 16-bit precision', badge: 'Master', rank: 5 };
  if (q === 'UD-Q6_K_XL' || q === 'Q6_K') return { tier: 'high', label: `High quality (${q})`, subtitle: 'Near-lossless 6-bit', rank: 10 };
  if (q === 'UD-Q8_K_XL' || q === 'Q8_0') return { tier: 'high', label: `Very high quality (${q})`, subtitle: '8-bit — virtually indistinguishable from full precision', rank: 11 };
  if (q === 'UD-Q5_K_XL' || q === 'Q5_K_M') return { tier: 'high', label: `Higher quality (${q})`, subtitle: '5-bit — sharper than Q4, smaller than Q6', rank: 12 };
  if (q === 'UD-Q3_K_XL' || q === 'Q3_K_M') return { tier: 'small', label: `Compact (${q})`, subtitle: '3-bit — fits in less VRAM/RAM', rank: 20 };
  if (q === 'UD-IQ4_XS' || q === 'IQ4_XS' || q === 'IQ4_NL') return { tier: 'small', label: `Compact 4-bit (${q})`, subtitle: 'Lighter 4-bit quantization', rank: 21 };
  if (q === 'NVFP4' || q === 'MXFP4' || q === 'MXFP4_MOE') return { tier: 'small', label: `Compact 4-bit (${q})`, subtitle: '4-bit microscaling quantization', rank: 22 };
  if (q === 'UD-Q2_K_XL' || q === 'UD-IQ2_M' || q === 'UD-IQ3_XXS' || q.startsWith('IQ2') || q.startsWith('IQ1') || q.startsWith('Q2_')) {
    return { tier: 'small', label: `Ultra-compact (${q})`, subtitle: 'Smallest footprint (noticeable quality tradeoff)', rank: 30 };
  }
  if (q === 'F32' || q === 'FP32') return { tier: 'other', label: `Full 32-bit (${q})`, subtitle: 'Uncompressed 32-bit weights', rank: 50 };
  return { tier: 'other', label: q, subtitle: 'Quantized GGUF variant', rank: 40 };
}

function pickBestMmproj(files: RemoteFile[]): RemoteFile | undefined {
  const score = (f: RemoteFile) => {
    const low = f.name.toLowerCase();
    if (low.includes('bf16')) return 0;
    if (low.includes('f16')) return 1;
    if (low.includes('q8_0')) return 2;
    if (low.includes('f32')) return 3;
    return 4;
  };
  return [...files].sort((a, b) => score(a) - score(b))[0];
}

function pickBestMtp(files: RemoteFile[]): RemoteFile | undefined {
  const score = (f: RemoteFile) => {
    const low = f.name.toLowerCase();
    if (!low.includes('/')) return 0; // root default mtp-*.gguf
    if (low.includes('q8_0')) return 1;
    if (low.includes('bf16')) return 2;
    if (low.includes('f16')) return 3;
    return 4;
  };
  return [...files].sort((a, b) => score(a) - score(b))[0];
}

export function isQ4(quant: string) {
  return /^(?:UD-)?Q4_(?:K(?:_[A-Z]+)?|[01])$/.test(quant);
}

export function quickVersions(options: DownloadOption[], selected: string) {
  const full = options.find(o => o.quant === 'BF16');
  const q4 = options.find(o => isQ4(o.quant));
  const compact = options.find(o => o.tier === 'small');
  const high = options.find(o => o.tier === 'high');
  const active = options.find(o => o.id === selected);
  const picks = [compact, full, q4];
  for (const candidate of [high, ...options]) {
    if (!candidate || picks.includes(candidate)) continue;
    const slot = picks.indexOf(undefined);
    if (slot === -1) break;
    picks[slot] = candidate;
  }
  if (active && !picks.includes(active)) {
    picks[isQ4(active.quant) ? 2 : active.quant === 'BF16' ? 1 : 0] = active;
  }
  return picks.filter((o): o is DownloadOption => !!o);
}

export function classifyRepoFiles(files: RemoteFile[]): ClassifiedRepo {
  const autoMetadata: RemoteFile[] = [];
  let autoBytes = 0;
  let hasImatrix = false;
  for (const f of files) {
    if (!isMetadataFile(f) || isReadme(f.name)) continue;
    const isIm = basename(f.name).toLowerCase().includes('imatrix');
    if (isIm && hasImatrix) continue;
    const sz = f.size || 0;
    if (autoMetadata.length >= MAX_AUTO_METADATA_FILES || autoBytes + sz > MAX_AUTO_METADATA_TOTAL_BYTES) continue;
    autoMetadata.push(f);
    autoBytes += sz;
    if (isIm) hasImatrix = true;
  }
  const ggufs = files.filter(f => f.name.toLowerCase().endsWith('.gguf') && !isMetadataFile(f) && !isImatrixFile(f.name));
  const safetensors = files.filter(f => f.name.toLowerCase().endsWith('.safetensors'));

  // 1. GGUF Repository (Unsloth, bartowski, llama.cpp, etc.)
  if (ggufs.length > 0) {
    const mmprojs = ggufs.filter(f => isMmproj(f.name));
    const mtps = ggufs.filter(f => !isMmproj(f.name) && isMtpOrDrafter(f.name));
    const mainGgufs = ggufs.filter(f => !isMmproj(f.name) && !isMtpOrDrafter(f.name));

    // Group shards of each variant into a single DownloadOption
    const grouped = new Map<string, { quant: string; files: RemoteFile[] }>();
    for (const file of mainGgufs) {
      const stripped = file.name.replace(SHARD_RE, '');
      const match = QUANT_RE.exec(stripped);
      const quant = match ? match[1].toUpperCase() : basename(stripped).replace(/\.gguf$/i, '');
      const key = stripped.toLowerCase();
      const entry = grouped.get(key) || { quant, files: [] };
      entry.files.push(file);
      grouped.set(key, entry);
    }

    let recommendedAssigned = false;
    const rawOptions: (DownloadOption & { rank: number })[] = [];
    for (const [key, { quant, files: groupFiles }] of grouped) {
      const info = quantTierAndLabel(quant);
      const totalBytes = groupFiles.reduce((sum, f) => sum + (f.size || 0), 0);
      rawOptions.push({
        id: key,
        label: info.label,
        subtitle: groupFiles.length > 1 ? `${info.subtitle} · ${groupFiles.length} shards` : info.subtitle,
        badge: info.badge,
        tier: info.tier,
        quant,
        files: groupFiles.sort((a, b) => a.name.localeCompare(b.name)),
        totalBytes,
        rank: info.rank,
      });
    }

    rawOptions.sort((a, b) => a.rank - b.rank || a.totalBytes - b.totalBytes || a.quant.localeCompare(b.quant));

    // Keep only ONE "Recommended" badge (the highest-ranked recommended quant, e.g. UD-Q4_K_XL over Q4_K_M)
    const options: DownloadOption[] = rawOptions.map(({ rank: _rank, ...opt }) => {
      if (opt.badge === 'Recommended') {
        if (recommendedAssigned) {
          return { ...opt, badge: undefined, tier: 'other' };
        }
        recommendedAssigned = true;
      }
      return opt;
    });

    const companions: CompanionOption[] = [];
    const bestMmproj = pickBestMmproj(mmprojs);
    if (bestMmproj) {
      companions.push({
        id: 'mmproj',
        label: 'Vision / Audio support',
        description: `Needed for image or audio inputs (${basename(bestMmproj.name)})`,
        defaultChecked: true,
        file: bestMmproj,
      });
    }
    const bestMtp = pickBestMtp(mtps);
    if (bestMtp) {
      companions.push({
        id: 'mtp',
        label: 'Fast drafting (MTP / speculative)',
        description: `Optional speed boost for supported runtimes (${basename(bestMtp.name)})`,
        defaultChecked: false,
        file: bestMtp,
      });
    }

    // Default to Recommended Q4 (best everyday size/quality) rather than 3x-larger BF16 master.
    const defaultOpt = options.find(o => o.badge === 'Recommended') ?? options.find(o => isQ4(o.quant)) ?? options[0];
    return {
      kind: 'gguf',
      options,
      companions,
      autoMetadata,
      defaultOptionId: defaultOpt?.id,
    };
  }

  // 2. SafeTensors Repository (e.g. full BF16 Hugging Face checkpoint)
  if (safetensors.length > 0) {
    const totalBytes = safetensors.reduce((sum, f) => sum + (f.size || 0), 0);
    const opt: DownloadOption = {
      id: 'safetensors-all',
      label: 'Full model (SafeTensors)',
      subtitle: `${safetensors.length} weight ${safetensors.length === 1 ? 'file' : 'shards'} — lossless master, ideal for archiving`,
      badge: 'Full model',
      tier: 'master',
      quant: 'SafeTensors',
      files: safetensors.sort((a, b) => a.name.localeCompare(b.name)),
      totalBytes,
    };
    return {
      kind: 'safetensors',
      options: [opt],
      companions: [],
      autoMetadata,
      defaultOptionId: opt.id,
    };
  }

  // 3. Other / unknown repo layout
  return {
    kind: 'other',
    options: [],
    companions: [],
    autoMetadata: [],
  };
}
