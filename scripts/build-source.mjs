// Used by both the first install and the in-app source updater.
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const cwd = fileURLToPath(new URL('../',import.meta.url));
const windows = process.platform === 'win32';
if (!windows && process.platform !== 'darwin') throw new Error('Requires Windows or macOS');
const bin = dirname(process.execPath);
const npm = [join(bin,'node_modules/npm/bin/npm-cli.js'),
  resolve(bin,'../lib/node_modules/npm/bin/npm-cli.js'),
  resolve(bin,'../libexec/lib/node_modules/npm/bin/npm-cli.js')].find(existsSync);
if (!npm) throw new Error('Install Node.js with npm');
const env = {...process.env, CARGO_TARGET_DIR:join(cwd,'src-tauri','target')};
for (const key of Object.keys(env)) {
  if (/^(LOADEDLLM_BETA_|TAURI_SIGNING_|APPLE_|TAURI_CONFIG$|CARGO_BUILD_TARGET$)/i.test(key)) delete env[key];
}
if (!windows) env.APPLE_SIGNING_IDENTITY = '-';
function run(args) {
  const result = spawnSync(process.execPath,args,{cwd,env,stdio:'inherit',windowsHide:true});
  if (result.error) throw result.error;
  if (result.status !== 0) process.exit(result.status || 1);
}
run([npm,'ci','--ignore-scripts','--no-fund','--no-audit']);
run(['node_modules/@tauri-apps/cli/tauri.js','build',
  ...(windows ? ['--no-bundle'] : ['--bundles','app']),'--ci','--','--locked']);
