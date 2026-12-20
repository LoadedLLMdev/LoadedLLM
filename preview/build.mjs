import { build } from 'vite';
import { createHash } from 'node:crypto';
import { readFile, writeFile, rename, rm } from 'node:fs/promises';
import { watch } from 'node:fs';

const destination = 'LoadedLLM-Preview.html';
const sha256 = content => `'sha256-${createHash('sha256').update(content, 'utf8').digest('base64')}'`;

async function render() {
  const { output } = await build({
    logLevel: 'error',
    publicDir: false,
    build: {
      write: false, sourcemap: false,
      assetsInlineLimit: () => true,
      rolldownOptions: { output: { codeSplitting: false } }
    }
  });
  const script = output.find(item => item.type === 'chunk' && item.isEntry);
  const css = output.find(item => item.fileName.endsWith('.css'));
  if (script?.code.includes('hover-preview')) throw new Error('Unexpected hover popup in preview');
  const index = output.find(item => item.fileName === 'index.html');
  if (!script || !css || !index || output.length !== 3) {
    throw new Error('Cannot embed every asset. Keeping the previous offline preview.');
  }
  const sample = await readFile(new URL('./sample.js', import.meta.url), 'utf8');
  // HTML parsers normalize Windows line endings before checking inline CSP hashes.
  const normalize = text => text.replace(/\r\n?/g, '\n');
  const styleText = normalize(String(css.source)).replace(/<\/style/gi, '\\3c /style');
  const inlineScript = code => code
    .replace(/<!--/g, '<\\!--')
    .replace(/<script/gi, '<\\script')
    .replace(/<\/script/gi, '<\\/script');
  const sampleText = inlineScript(normalize(sample));
  const appText = inlineScript(normalize(script.code));
  const csp = [
    "default-src 'none'",
    `script-src ${sha256(sampleText)} ${sha256(appText)}`,
    `style-src ${sha256(styleText)} 'unsafe-hashes'`,
    "style-src-attr 'unsafe-inline'",
    "img-src data:",
    "font-src data:",
    "object-src 'none'",
    "frame-src 'none'",
    "base-uri 'none'",
    "form-action 'none'",
  ].join('; ');
  const html = [
    '<!doctype html><html lang="en"><head><meta charset="utf-8">',
    '<meta name="viewport" content="width=device-width,initial-scale=1">',
    `<meta http-equiv="Content-Security-Policy" content="${csp}">`,
    '<title>LoadedLLM Preview</title><style>', styleText, '</style></head>',
    '<body><div id="root"></div><script>', sampleText, '</script>',
    '<script type="module">', appText, '</script></body></html>'
  ].join('');
  const temp = destination + '.' + process.pid + '.tmp';
  try {
    await writeFile(temp, html);
    await rename(temp, destination);
    await writeFile('LoadedLLM-Welcome.html', html.replace('<html lang="en">', '<html lang="en" data-welcome>'));
    console.log('Updated', destination);
  } finally {
    await rm(temp, { force: true });
  }
}

if (process.argv.includes('--watch')) {
  let timer, running = false, pending = false;
  async function refresh() {
    if (running) { pending = true; return; }
    running = true;
    do {
      pending = false;
      try { await render(); } catch (error) { console.error(error); }
    } while (pending);
    running = false;
  }
  for (const path of ['src', 'preview', 'index.html', 'vite.config.mjs']) {
    watch(path, { recursive: path === 'src' }, () => {
      clearTimeout(timer);
      timer = setTimeout(refresh, 450);
    });
  }
  await refresh();
} else {
  await render();
}
