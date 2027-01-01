import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { registerHooks } from 'node:module';
import test from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith('.') && !/\.\w+$/.test(specifier) && context.parentURL) {
      const candidate = new URL(`${specifier}.ts`, context.parentURL);
      if (existsSync(fileURLToPath(candidate))) {
        return { url: pathToFileURL(fileURLToPath(candidate)).href, shortCircuit: true };
      }
    }
    return nextResolve(specifier, context);
  },
});

const { classifyRepoFiles } = await import('../src/download-classifier.ts');
const {
  formatArchiveSummaryForCopy,
  formatDownloadSummaryForCopy,
  formatDuration,
  formatQuantSummaryForCopy,
  humanizeError,
} = await import('../src/operation-summary.ts');
const { archivedMaster, drive, formatVolumeLabel } = await import('../src/types.ts');

test('Archived quantization selects a complete master before quants and skips projectors', () => {
  const weight = (relPath, byteLen) => ({format:'GGUF', relPath, byteLen});
  const files = [weight('mmproj-F16.gguf', 100),weight('x-Q4_K_M.gguf', 9)];
  assert.equal(archivedMaster(files)?.precision, 'Q4_K_M');
  files.push(weight('x-BF16-00002-of-00002.gguf', 12), weight('x-BF16-00001-of-00002.gguf', 10));
  assert.equal(archivedMaster(files)?.file, files[3]);
  assert.equal(archivedMaster(files)?.precision, 'BF16');
  assert.equal(archivedMaster(files.slice(0,1)), undefined);
});

test('Download classifier defaults to Recommended Q4 over BF16 and excludes imatrix from autoMetadata', () => {
  const files = [
    { name: 'Model-BF16.gguf', size: 60_000_000_000 },
    { name: 'Model-UD-Q4_K_XL.gguf', size: 18_000_000_000 },
    { name: 'Model-Q3_K_M.gguf', size: 13_000_000_000 },
    { name: 'imatrix.gguf', size: 220_000_000 },
    { name: 'mmproj-BF16.gguf', size: 900_000_000 },
    { name: 'config.json', size: 2048 },
    { name: 'README.md', size: 4096 },
  ];
  const res = classifyRepoFiles(files);
  assert.equal(res.kind, 'gguf');
  const def = res.options.find(o => o.id === res.defaultOptionId);
  assert.ok(def, 'default option should exist');
  assert.equal(def.quant, 'UD-Q4_K_XL', 'should default to Recommended Q4, not 3x-larger BF16');
  assert.equal(
    res.autoMetadata.some(f => f.name.toLowerCase().includes('imatrix')),
    false,
    'imatrix.gguf must not be auto-downloaded into model folders',
  );
  assert.equal(
    res.options.some(o => o.files.some(f => f.name === 'imatrix.gguf')),
    false,
    'imatrix.gguf must not appear as a model weight option',
  );
  assert.equal(res.companions.length, 1);
  assert.equal(res.companions[0].id, 'mmproj');
});

test('Copy Results formats accurate archive/restore/quant/download summaries with zero private paths', () => {
  const archiveSummary = {
    kind: 'archive',
    title: 'Muse Glimmer 1.5 30B BF16',
    originalBytes: 61_418_032_333,
    storedBytes: 40_909_563_494,
    savedBytes: 20_508_468_839,
    dedupedBytes: 52_224,
    deltaChunks: 12,
    fileCount: 2,
    compressMs: 92_000,
    verifyMs: 31_000,
    totalMs: 123_000,
    avgSpeedBps: 667_587_308,
    verifiedSha256: true,
    destination: 'D:\\PrivateUser\\Models\\Secret',
    destinationInLibrary: true,
  };
  const withName = formatArchiveSummaryForCopy(archiveSummary, { includeModelName: true });
  assert.match(withName, /LoadedLLM — Archive Results/);
  assert.match(withName, /Model: Muse Glimmer 1\.5 30B BF16/);
  assert.match(withName, /Integrity: SHA-256 verified/);
  assert.match(withName, /Compression time: 1m 32s/);
  assert.match(withName, /Verification time: 31s/);
  assert.match(withName, /Total time: 2m 3s/);
  assert.doesNotMatch(withName, /PrivateUser|D:\\/i, 'must never leak filesystem paths');

  const withoutName = formatArchiveSummaryForCopy(archiveSummary, { includeModelName: false });
  assert.doesNotMatch(withoutName, /Model:/);
  assert.doesNotMatch(withoutName, /Muse Glimmer/);

  const restoreText = formatArchiveSummaryForCopy({
    ...archiveSummary,
    kind: 'restore',
    storedBytes: archiveSummary.originalBytes,
    savedBytes: 0,
    totalMs: 55_000,
    avgSpeedBps: 1_116_691_497,
  }, { includeModelName: true });
  assert.match(restoreText, /LoadedLLM — Restore Results/);
  assert.match(restoreText, /Average reconstruction speed:/);
  assert.doesNotMatch(restoreText, /PrivateUser|D:\\/i);

  const quantText = formatQuantSummaryForCopy({
    title: 'Muse Glimmer',
    sourcePrecision: 'BF16',
    recipeName: 'UD-Q4_K_XL',
    sourceBytes: 60_000_000_000,
    outputBytes: 18_000_000_000,
    elapsedSecs: 420,
    outputPath: 'C:\\Users\\secret\\models\\out.gguf',
  }, { includeModelName: false });
  assert.doesNotMatch(quantText, /Model:|Muse Glimmer|Users|secret|C:\\/i);
  assert.match(quantText, /Source precision: BF16/);
  assert.match(quantText, /Output quantization: UD-Q4_K_XL/);

  const dlText = formatDownloadSummaryForCopy({
    title: 'Qwen3-30B',
    downloadedBytes: 18_500_000_000,
    avgSpeedBps: 125_000_000,
    elapsedSecs: 148,
    verified: true,
    fileCount: 3,
    destination: '/Users/secret/Models',
  });
  assert.doesNotMatch(dlText, /\/Users\/secret/);
  assert.match(dlText, /Verification: Integrity verified/);
});

test('Platform volume labels, duration formatting, and humanized errors', () => {
  const mounts = {'/': {}, '/mnt/ssd': {}, '/mnt/ssd/other': {}};
  assert.equal(drive('/mnt/ssd/other/model.gguf', mounts), '/mnt/ssd/other');
  assert.equal(drive('/mnt/ssd2', mounts), '/');
  assert.equal(drive('/mnt/SSD', mounts), '/');
  assert.equal(formatVolumeLabel('D:'), 'D: Drive');
  assert.equal(formatVolumeLabel('C:'), 'C: Drive');
  assert.equal(formatVolumeLabel('Macintosh HD'), 'Macintosh HD');
  assert.equal(formatVolumeLabel('ExternalSSD'), 'ExternalSSD');
  assert.equal(formatDuration(0.4), '<1s');
  assert.equal(formatDuration(45), '45s');
  assert.equal(formatDuration(125), '2m 5s');
  assert.equal(formatDuration(3720), '1h 2m');

  const perm = humanizeError('Access is denied. (os error 5)');
  assert.match(perm.summary, /Permission denied/);
  assert.ok(perm.detail);
});

test('Download classifier recognizes NVFP4, FP16, and FP32 variants', () => {
  const res = classifyRepoFiles([
    { name: 'Nemotron-Mini-4B-NVFP4.gguf', size: 2_500_000_000 },
    { name: 'Nemotron-Mini-4B-FP16.gguf', size: 8_000_000_000 },
    { name: 'Nemotron-Mini-4B-FP32.gguf', size: 16_000_000_000 },
  ]);
  const nv = res.options.find(o => o.files[0].name.includes('NVFP4'));
  const fp16 = res.options.find(o => o.files[0].name.includes('FP16'));
  const fp32 = res.options.find(o => o.files[0].name.includes('FP32'));
  assert.equal(nv?.quant, 'NVFP4');
  assert.equal(nv?.tier, 'small');
  assert.equal(fp16?.quant, 'FP16');
  assert.equal(fp16?.tier, 'master');
  assert.equal(fp32?.quant, 'FP32');
});
