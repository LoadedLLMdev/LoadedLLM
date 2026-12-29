import { homedir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const cwd = fileURLToPath(new URL('../',import.meta.url));
const windows = process.platform === 'win32';

// Build portable --remap-path-prefix flags from runtime environment so compiled release
// binaries never embed the builder's username, home directory, or local workspace path.
function buildPrivacyRustflags(baseFlags) {
  const home = homedir();
  const cargoHome = process.env.CARGO_HOME || join(home, '.cargo');
  const rustupHome = process.env.RUSTUP_HOME || join(home, '.rustup');
  const cleanCwd = resolve(cwd);
  const remaps = [
    [cargoHome, '/cargo'],
    [rustupHome, '/rustup'],
    [home, '/sys-home'],
    [cleanCwd, '/workspace'],
  ];
  const flags = [];
  if (baseFlags) flags.push(...baseFlags.split(/\s+/).filter(Boolean));
  for (const [from, to] of remaps) {
    if (!from) continue;
    const variants = new Set([from]);
    if (windows) {
      if (/^[A-Za-z]:/.test(from)) {
        variants.add(from[0].toUpperCase() + from.slice(1));
        variants.add(from[0].toLowerCase() + from.slice(1));
      }
      for (const v of [...variants]) {
        variants.add(v.replace(/\\/g, '/'));
      }
    }
    for (const v of variants) {
      flags.push(`--remap-path-prefix=${v}=${to}`);
    }
  }
  if (windows) {
    // Strip absolute local .pdb paths from PE CodeView Debug Directory.
    flags.push('-C', 'link-arg=/DEBUG:NONE');
  }
  return flags.join('\x1f');
}

export function privacyFlags(env) {
  return [env.CARGO_ENCODED_RUSTFLAGS, buildPrivacyRustflags(env.CARGO_ENCODED_RUSTFLAGS ? '' : env.RUSTFLAGS)].filter(Boolean).join('\x1f');
}
