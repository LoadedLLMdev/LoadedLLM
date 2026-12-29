// Automated release artifact privacy scanner (ASCII + UTF-16LE).
// Checks compiled binaries and built frontend assets for embedded developer usernames,
// home directories, local workspace paths, or PDB paths without printing personal strings.
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { homedir, userInfo } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const repoRoot = resolve(fileURLToPath(new URL('../', import.meta.url)));

function collectFiles(target) {
  const st = statSync(target);
  if (st.isFile()) return [target];
  const out = [];
  for (const entry of readdirSync(target, { withFileTypes: true })) {
    const full = join(target, entry.name);
    if (entry.isDirectory()) out.push(...collectFiles(full));
    else if (entry.isFile()) out.push(full);
  }
  return out;
}

function escapeRe(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function buildChecks() {
  const checks = [
    { name: 'windows_user_path', re: /[A-Za-z]:\\Users\\[^\\/\r\n\0"']+/gi },
    { name: 'macos_user_path', re: /\/Users\/[^/\r\n\0"']+/g },
    { name: 'linux_home_path', re: /\/home\/[^/\r\n\0"']+/g },
    { name: 'local_pdb_path', re: /[A-Za-z]:\\[^\r\n\0"']*\.pdb/gi },
  ];
  const home = homedir();
  if (home && home.length >= 4) {
    checks.push({ name: 'builder_home_dir', re: new RegExp(escapeRe(home), 'gi') });
    const homeFwd = home.replace(/\\/g, '/');
    if (homeFwd !== home) {
      checks.push({ name: 'builder_home_dir_fwd', re: new RegExp(escapeRe(homeFwd), 'gi') });
    }
  }
  checks.push({ name: 'workspace_abs_path', re: new RegExp(escapeRe(repoRoot), 'gi') });
  const rootFwd = repoRoot.replace(/\\/g, '/');
  if (rootFwd !== repoRoot) {
    checks.push({ name: 'workspace_abs_path_fwd', re: new RegExp(escapeRe(rootFwd), 'gi') });
  }
  try {
    const user = userInfo().username;
    // Match username only in path-like contexts to avoid false positives on short common words.
    if (user && user.length >= 3) {
      checks.push({
        name: 'builder_username_in_path',
        re: new RegExp(`[\\\\/]${escapeRe(user)}[\\\\/]`, 'gi'),
      });
    }
  } catch {
    // Ignore if OS userInfo is unavailable in minimal containers.
  }
  return checks;
}

function countMatches(text, re) {
  re.lastIndex = 0;
  let count = 0;
  while (re.exec(text) !== null) count += 1;
  return count;
}

function scanBuffer(buf, checks) {
  const ascii = buf.toString('latin1');
  const utf16 = buf.toString('utf16le');
  const oddUtf16 = buf.toString('utf16le', 1);
  const totals = {};
  let sum = 0;
  for (const check of checks) {
    const a = countMatches(ascii, check.re);
    const u = countMatches(utf16, check.re) + countMatches(oddUtf16, check.re);
    if (a + u > 0) {
      totals[check.name] = { ascii: a, utf16le: u, total: a + u };
      sum += a + u;
    }
  }
  return { sum, totals };
}

const args = process.argv.slice(2);
const targets = args.length ? args.map(a => resolve(a)) : [join(repoRoot, 'dist')];
const checks = buildChecks();

let grandTotal = 0;
let scannedFiles = 0;
for (const target of targets) {
  for (const file of collectFiles(target)) {
    scannedFiles += 1;
    const buf = readFileSync(file);
    const { sum, totals } = scanBuffer(buf, checks);
    if (sum > 0) {
      grandTotal += sum;
      console.log(`FAIL ${file}: ${sum} match(es) -> ${JSON.stringify(totals)}`);
    } else {
      console.log(`PASS ${file}: 0 matches`);
    }
  }
}

console.log(`Privacy scan complete: ${scannedFiles} file(s) scanned, ${grandTotal} total match(es).`);
if (grandTotal > 0) {
  process.exit(1);
}
