// Used by both the first install and the in-app source updater.
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { privacyFlags } from './privacy-flags.mjs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const cwd = fileURLToPath(new URL('../',import.meta.url));
const windows = process.platform === 'win32';
const mac = process.platform === 'darwin';
const linux = process.platform === 'linux' && process.arch === 'x64';
if (!windows && !mac && !linux) throw new Error('Requires Windows, macOS or Linux x64');
if (linux) {
  const required = ['webkit2gtk-4.1', 'gtk+-3.0', 'libsecret-1'];
  const check = spawnSync('pkg-config', ['--print-errors', '--exists', ...required], {stdio:'inherit'});
  if (check.status !== 0) throw new Error('Install pkg-config, libwebkit2gtk-4.1-dev and libsecret-1-dev. See the Ubuntu requirements in README.md.');
}
const bin = dirname(process.execPath);
const npm = [join(bin,'node_modules/npm/bin/npm-cli.js'),
  resolve(bin,'../lib/node_modules/npm/bin/npm-cli.js'),
  resolve(bin,'../libexec/lib/node_modules/npm/bin/npm-cli.js'),
  ...(linux ? [resolve(bin,'../share/nodejs/npm/bin/npm-cli.js')] : [])].find(existsSync);
if (!npm) throw new Error('Install Node.js with npm');

const cliArgs = new Set(process.argv.slice(2));
const skipNpmCi = cliArgs.has('--skip-npm-ci');
const offline = cliArgs.has('--offline');

const env = {
  ...process.env,
  CARGO_TARGET_DIR: process.env.CARGO_TARGET_DIR || join(cwd, 'src-tauri', 'target'),
};
for (const key of Object.keys(env)) {
  if (/^(LOADEDLLM_BETA_|TAURI_SIGNING_|APPLE_|TAURI_CONFIG$|CARGO_BUILD_TARGET$)/i.test(key)) delete env[key];
}
env.CARGO_ENCODED_RUSTFLAGS = privacyFlags(env);
delete env.RUSTFLAGS;
if (mac) env.APPLE_SIGNING_IDENTITY = '-';
function run(args) {
  const result = spawnSync(process.execPath,args,{cwd,env,stdio:'inherit',windowsHide:true});
  if (result.error) throw result.error;
  if (result.status !== 0) process.exit(result.status || 1);
}
if (!skipNpmCi) {
  run([npm,'ci','--ignore-scripts','--no-fund','--no-audit']);
}
const cargoExtra = ['--locked', ...(offline ? ['--offline'] : [])];
run(['node_modules/@tauri-apps/cli/tauri.js','build',
  ...(mac ? ['--bundles','app'] : ['--no-bundle']),'--ci','--',...cargoExtra]);
const release = join(env.CARGO_TARGET_DIR, 'release');
run(['scripts/verify-distribution.mjs', join(release, windows
  ? 'loadedllm.exe' : linux ? 'loadedllm' : 'bundle/macos/LoadedLLM.app/Contents/MacOS/loadedllm')]);
