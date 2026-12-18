import {execFileSync} from 'node:child_process';
import {readFileSync,writeFileSync} from 'node:fs';
import assert from 'node:assert/strict';
const {VERSION:version,SOURCE:source}=process.env;
assert.match(version,/^[0-9]+[.][0-9]+[.][0-9]+-[0-9]+$/);
assert.ok(process.env.TAURI_SIGNING_PRIVATE_KEY);
function sign(name) {
  const file='packages/'+name;
  execFileSync(process.execPath,['.github/beta/node_modules/@tauri-apps/cli/tauri.js','signer','sign','--password','','--app-version',version,file],{stdio:'ignore'});
  const signature=readFileSync(file+'.sig','utf8').trim();
  assert.ok(Buffer.from(signature,'base64').toString().includes('version:'+version));
  return {signature};
}
const platforms={
  'darwin-aarch64': sign('LoadedLLM.app.tar.gz'),
  'windows-x86_64': sign('LoadedLLM-Windows-x64-setup.exe')
};
writeFileSync('manifest.json',JSON.stringify({version,source,platforms}));
