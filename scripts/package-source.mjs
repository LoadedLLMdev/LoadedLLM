// Package committed source only. Never include the working tree, build products or CI secrets.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';

const cwd = fileURLToPath(new URL('../',import.meta.url));
const git = (...args) => execFileSync('git', args, {cwd,encoding:'utf8'});
const json = path => JSON.parse(git('show', 'HEAD:' + path));
const {version} = json('src-tauri/tauri.conf.json');
assert.match(version, /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$/);
if (process.env.GITHUB_REF_TYPE === 'tag') assert.equal(process.env.GITHUB_REF_NAME, 'v'+version);
assert.equal(json('package.json').version, version);
assert.ok(git('show','HEAD:RELEASE_NOTES.md').startsWith('# LoadedLLM '+version+'\n'));
assert.equal(json('package-lock.json').packages[''].version, version);
for (const path of ['src-tauri/Cargo.toml','src-tauri/Cargo.lock']) {
  assert.ok(git('show','HEAD:'+path).replaceAll('\r','').includes('name = "loadedllm"\nversion = "'+version+'"'));
}
assert.equal(json('package-lock.json').version, version);
for (const path of ['llma/Cargo.toml','llma/Cargo.lock','src-tauri/Cargo.lock']) {
  assert.ok(git('show','HEAD:'+path).replaceAll('\r','').includes('name = "llma"\nversion = "'+version+'"'), path);
}
const images = ['archives','compression','discover','model-library','model-details','quantization'];
const logos = ['bonsai','chatglm','claude','cohere','deepseek','flux','gemini','gemma','hunyuan',
  'kimi','liquid','meta','minimax','mistral','openai','qwen','stability','thinkingmachines','unsloth'];
const files = [...images.map(name => 'docs/images/'+name+'.png'),
  ...logos.map(name => 'src/assets/logos/'+name+'.webp'), 'src/assets/logos/google.png',
  'src/assets/logos/LOBE-LICENSE.txt', 'RELEASE_NOTES.md','LICENSE','README.md','THIRD_PARTY_LICENSES.md','scripts/test-frontend.mjs','package.json','package-lock.json','index.html',
  'tsconfig.json','vite.config.mjs','preview/build.mjs','preview/sample.js',
  'DEVELOPMENT.md',
  'llma/Cargo.lock','llma/Cargo.toml','src-tauri/Cargo.toml','src-tauri/Cargo.lock',
  'src-tauri/build.rs','src-tauri/tauri.conf.json','src-tauri/tauri.macos.conf.json',
  'scripts/build-source.mjs','scripts/privacy-flags.mjs','scripts/verify-distribution.mjs','scripts/verify-privacy.mjs'];
const dirs = ['src','src-tauri/src','llma/src','src-tauri/icons','src-tauri/capabilities'];
const entries = git('ls-tree','-r','-z','HEAD','--',...files,...dirs).split('\0').filter(Boolean);
const paths = entries.map(line => {
  const [mode,path] = line.split('\t');
  assert.match(mode,/^100(644|755) blob /);
  assert.match(path,/^[a-zA-Z0-9_.\/-]+$/);
  assert.ok(files.includes(path) || /\.(rs|tsx?|css|json|txt|ico|icns|png)$/.test(path),path);
  assert.doesNotMatch(path, /(^|\/)(AUDIT\.md|PHASE_.*_REPORT\.md|\.|target\/|node_modules\/)/i);
  assert.ok(!path.startsWith('src/assets/') || files.includes(path) || ['src/assets/app-icon.png','src/assets/prism.png'].includes(path), path);
  return path;
});
for (const path of files) assert.ok(paths.includes(path),path);
const file = 'LoadedLLM-v'+version+'-source.zip';
// Keep release bytes independent of checkout line endings and the builder's time zone.
execFileSync('git', ['-c','core.autocrlf=false','-c','core.eol=lf','archive',
  '--format=zip','--output='+resolve(file),'HEAD','--',...paths],
  {cwd, env: {...process.env, TZ: 'UTC'}});
const digest = createHash('sha256').update(readFileSync(file)).digest('hex');
writeFileSync('SHA256SUMS.txt', digest+'  '+file+'\n');
console.log(digest, file);
