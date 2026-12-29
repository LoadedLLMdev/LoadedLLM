// Inspect the artifact without running it. Tauri indexes assets by URL even when compressed.
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';

const root = new URL('../', import.meta.url);
const binary = readFileSync(process.argv[2]);
for (const file of ['LICENSE', 'THIRD_PARTY_LICENSES.md']) {
  const bytes = readFileSync(new URL(file, root));
  assert.ok(bytes.length && binary.includes(bytes), 'Missing or stale embedded ' + file);
}
const assets = readdirSync(new URL('dist/assets/', root));
const logos = new URL('src/assets/logos/', root);
const art = readdirSync(logos).filter(name => /\.(webp|png)$/.test(name));
assert.equal(art.length, 20);
const scripts = [];
const images = [];
for (const name of assets) {
  assert.match(name, /^[\w-]+\.(js|css|png|webp)$/);
  assert.ok(binary.includes('/assets/' + name), 'Missing embedded asset ' + name);
  const bytes = readFileSync(new URL('dist/assets/' + name, root));
  if (name.endsWith('.js')) scripts.push(bytes.toString());
  if (/\.(webp|png)$/.test(name)) images.push(bytes);
}
for (const file of art) {
  assert.doesNotMatch(file, /^(microsoft|nvidia)\.|^google\.webp$/i);
  const bytes = readFileSync(new URL(file, logos));
  assert.ok(images.some(buf => buf.equals(bytes)) || scripts.some(js => js.includes(bytes.toString('base64'))),
    'Missing or modified logo ' + file);
}
assert.doesNotMatch(binary.toString('latin1'), /\/assets\/(?:microsoft|nvidia|google)-[\w-]+\.webp\b/i);
console.log('Verified embedded licenses, ' + assets.length + ' frontend assets and ' + art.length + ' logos.');
