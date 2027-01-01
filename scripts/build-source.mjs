// Used by both the first install and the in-app source updater.
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { privacyFlags } from './privacy-flags.mjs';
import { delimiter, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const cwd = fileURLToPath(new URL('../',import.meta.url));
const windows = process.platform === 'win32' && process.arch === 'x64';
const mac = process.platform === 'darwin' && process.arch === 'arm64';
const linux = process.platform === 'linux' && process.arch === 'x64';
if (!windows && !mac && !linux) throw new Error('Use native Node.js on Windows x64, Apple Silicon macOS or Ubuntu x64.');
const [major, minor] = process.versions.node.split('.').map(Number);
if (major < 22 || (major === 22 && minor < 13)) throw new Error('Install Node.js LTS 22.13 or newer with npm.');
const host = windows ? 'x86_64-pc-windows-msvc' : mac ? 'aarch64-apple-darwin' : 'x86_64-unknown-linux-gnu';
const rust = spawnSync('rustc', ['-vV'], {cwd, encoding:'utf8', windowsHide:true});
if (rust.status !== 0 || !rust.stdout.split(/\r?\n/).includes('host: ' + host) ||
    spawnSync('cargo', ['-V'], {cwd, windowsHide:true}).status !== 0) {
  throw new Error('Install stable Rust and Cargo for ' + host + ' using rustup, then refresh PATH.');
}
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
  CARGO_TARGET_DIR: resolve(cwd, process.env.CARGO_TARGET_DIR || 'src-tauri/target'),
};
// Tauri's frontend hook must use the same Node installation as npm ci.
const pathKey = Object.keys(env).find(key => key.toUpperCase() === 'PATH') || 'PATH';
env[pathKey] = [bin, env[pathKey]].filter(Boolean).join(delimiter);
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
  run([npm,'ci','--include=dev','--include=optional','--ignore-scripts','--no-fund','--no-audit',
    ...(offline ? ['--offline'] : [])]);
}
const cargoExtra = ['--locked', ...(offline ? ['--offline'] : [])];
run(['node_modules/@tauri-apps/cli/tauri.js','build',
  ...(mac ? ['--bundles','app'] : ['--no-bundle']),'--ci','--',...cargoExtra]);
const release = join(env.CARGO_TARGET_DIR, 'release');
const app = join(release, windows ? 'loadedllm.exe' : linux ? 'loadedllm' : 'bundle/macos/LoadedLLM.app');
const binary = mac ? join(app, 'Contents/MacOS/loadedllm') : app;
run(['scripts/verify-distribution.mjs', binary]);
if (mac && spawnSync('/usr/bin/codesign', ['--verify','--deep','--strict',app], {stdio:'inherit'}).status !== 0) {
  throw new Error('macOS application signature verification failed.');
}
console.log('Verified build output:', app);
