import { build } from 'vite';
import { readFile, writeFile, rename, rm } from 'node:fs/promises';
import { watch } from 'node:fs';

const destination = 'LoadedLLM-Preview.html';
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
  const inline = code => code.replace(/<\/script/gi, '<\\/script');
  const html = [
    '<!doctype html><html lang="en"><head><meta charset="utf-8">',
    '<meta name="viewport" content="width=device-width,initial-scale=1">',
    '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; script-src \'unsafe-inline\'; style-src \'unsafe-inline\'; img-src data:; font-src data:">',
    '<title>LoadedLLM Preview</title><style>', css.source, '</style></head>',
    '<body><div id="root"></div><script>', inline(sample), '</script>',
    '<script type="module">', inline(script.code), '</script></body></html>'
  ].join('');
  const temp = destination + '.' + process.pid + '.tmp';
  try {
    await writeFile(temp, html);
    await rename(temp, destination);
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
