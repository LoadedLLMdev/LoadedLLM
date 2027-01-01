<div align="center">

<img src="src-tauri/icons/icon.png" width="88" alt="">

# LoadedLLM

**Store more models. Use less storage.**

A free, open-source desktop app for lossless compression, offline quantization, downloads, and model management on Windows x64, Apple Silicon Macs and Linux x64 (Ubuntu 24.04).

[Latest release](https://github.com/LoadedLLMdev/LoadedLLM/releases/latest) · [Install with an agent](#install-with-an-agent) · [Storage results](#storage-results) · [Using LoadedLLM](#using-loadedllm) · [Privacy](#privacy) · [MIT license](LICENSE) · [Release notes](RELEASE_NOTES.md)

</div>

![Example archive view showing Inkling 2 Mini reduced from 49.3 GB to 23.3 GB](docs/images/compression.png)

## Storage results

**Lossless compression** lets you store the original weights in less space. Restore the files byte for byte whenever you need them.

| Model | Original | Archived | Space saved |
| :--- | ---: | ---: | ---: |
| Inkling 2 Mini BF16 | 49.3 GB | 23.3 GB | **52.7%** |
| Muse Glimmer 1.5 30B BF16 | 57.2 GB | 38.1 GB | **33.4%** |
| LFM3 Omni 2B BF16 | 4.48 GB | 2.88 GB | **35.6%** |

- **Deduplication** lets you keep both the original model and an abliterated version for comparison. When you archive them together, LoadedLLM stores identical chunks of their weights only once. You can restore either version independently.
- **Offline quantization** lets you create a Q4 copy today and a different quant later from the same BF16 weights, without downloading them again.
- **Model management** brings models from multiple drives into one library, where you can also find and download models from Hugging Face.

[LoadedLLM library showing local models, quantizations and file sizes](https://github.com/LoadedLLMdev/LoadedLLM/blob/604955f32f011501646597dcc3f401fd1a7c86bb/docs/images/library.png)

<a id="agent-prompt"></a>
<a id="build-from-source"></a>

## Install with an agent

Paste this into a coding agent with terminal access. You may need to approve system tool installation.

~~~text
Install LoadedLLM v1.0.0 from source and open it for me. Detect Windows x64,
Apple Silicon macOS or Ubuntu 24.04 x64. Stop on other platforms.

Download https://github.com/LoadedLLMdev/LoadedLLM/archive/babb64cef5ae2e0d83f7ec0551dea40342d0aa58.zip
Verify this SHA-256 before extracting into a fresh folder. Stop on a mismatch.
2aaff0cb622fdf8d8db811f83b2e3d68b1f4fa369d216921bf477e7b718f916e

Review the build scripts, locks and relevant app code before running them.
Assess advisories for this platform and actual usage. Report informational
or irrelevant warnings without blocking. Stop for credible risks or security
blocks. Keep all protections enabled and leave security prompts to me.

Install missing tools from official sources, asking only when necessary.
Use native Node.js LTS (22.13+), npm, stable Rust and Cargo, plus MSVC C++,
Windows SDK and WebView2 on Windows, Apple Command Line Tools on macOS,
or the Ubuntu dependencies listed in the source README. Refresh PATH.

Run node scripts/build-source.mjs as my regular user. Install permanently
without overwriting existing apps or data. Create a desktop shortcut on
Windows, use ~/Applications on Mac or add an Ubuntu app menu
entry. Launch the installed app normally without a dev server. Report its
location and let me confirm it opened.
~~~

The pinned [source revision](https://github.com/LoadedLLMdev/LoadedLLM/tree/babb64cef5ae2e0d83f7ec0551dea40342d0aa58) includes fixes made after the original v1.0.0 release. Keep the build tools installed for updates.

**Make it yours.** Ask your agent to customize the source for your workflow. We welcome [issues](https://github.com/LoadedLLMdev/LoadedLLM/issues) and [pull requests](https://github.com/LoadedLLMdev/LoadedLLM/pulls).

<details>
<summary>Build requirements and installation paths</summary>

Use native Node.js LTS with npm and stable Rust with Cargo. Run `node scripts/build-source.mjs` in the extracted project root. It uses the dependency lockfiles and embeds the interface and licenses. Copy the following output from `src-tauri/target/release/` to a writable location outside the build directory.

| Platform | Requirements | Build output → destination |
| --- | --- | --- |
| Windows x64 | MSVC Desktop development with C++, Windows SDK, WebView2 Evergreen | `loadedllm.exe` → `%LOCALAPPDATA%\Programs\LoadedLLM\LoadedLLM.exe` |
| Apple Silicon | Xcode Command Line Tools | `bundle/macos/LoadedLLM.app` → `~/Applications/LoadedLLM.app` |
| Ubuntu 24.04 x64 | Desktop session and packages below | `loadedllm` → `~/.local/bin/loadedllm` |

On Ubuntu, use the official repositories for `build-essential pkg-config libwebkit2gtk-4.1-dev libgtk-3-dev libxdo-dev libssl-dev libayatana-appindicator3-dev librsvg2-dev libsecret-1-dev xdg-utils libgomp1`. Use an unlocked Secret Service provider such as GNOME Keyring for gated models. Keep runtime libraries installed.

</details>

## Platform notes

- **Windows x64** requires WebView2. Local builds are unsigned. Keep Defender enabled and stop if a scan flags a file. Previous local builds triggered Bearfoos alerts. Independent rebuilds passed targeted scans, but the quarantined copies remain unverified.
- **Apple Silicon** builds use local ad hoc signing. The app is not notarized. Keep Gatekeeper enabled. Intel Macs are outside the tested targets.
- **Ubuntu 24.04 x64** uses GTK 3 through Tauri. Its Rust bindings depend on `glib` 0.18.5, affected by [RUSTSEC-2024-0429](https://rustsec.org/advisories/RUSTSEC-2024-0429.html). The advisory covers unsound string-array iteration in `VariantStrIter`. Review found no direct use by LoadedLLM. Exposure through dependencies has not been ruled out. The fix requires `glib` 0.20 or later and a compatible GTK dependency chain. The build also uses the [unmaintained proc-macro-error 1.0.4](https://rustsec.org/advisories/RUSTSEC-2024-0370.html). Desktop testing used Xvfb. Wayland, physical GPUs and other distributions remain unverified. Use local storage with advisory locks and atomic no-overwrite renames. The quantizer needs executable app storage without `:`, `;` or `$` in its path.

## Using LoadedLLM

| Browse archives and shared weights | Choose a quantization preset |
| :---: | :---: |
| [![Archived models and restore controls](docs/images/archives.png)](docs/images/archives.png) | [![Selecting Q4_K_M for a local GGUF](docs/images/quantization.png)](docs/images/quantization.png) |
| **Compare Hugging Face downloads** | **Inspect local model files** |
| [![Choosing a Qwen model variant to download](docs/images/discover.png)](docs/images/discover.png) | [![Qwen model files by quantization and size](docs/images/model-details.png)](docs/images/model-details.png) |

### Find models across drives

LoadedLLM indexes GGUF, SafeTensors and ONNX files in place.

1. On first launch, select **Choose folder**. To add more folders later, use **Settings → Add folder**. Select one or more model folders on a local drive.
2. Search with **Ctrl+K** (**⌘K** on Mac), switch between grid and list views, or open a model to inspect its local files. Click the drive bar at the bottom for Storage and drive selection.

### Download from Hugging Face

Open **Discover** to choose files from a Hugging Face repository. Downloads use a pinned commit and save under `Hugging Face\owner\repository` within the selected folder. Select all required shards and companion files. In **Downloads**, expand a model to see its files, resume interrupted transfers, or clear completed history while keeping the downloaded files.

Binary weights require a published SHA-256 at the pinned revision. Other files up to 4 MiB can use a published Git blob ID. The limits are 256 GiB per file, 512 files per batch and 1,024 pending files. For gated models, accept the publisher’s terms on Hugging Face and save a read token in Settings. LoadedLLM uses Windows Credential Manager, macOS Keychain or Linux Secret Service.

Pause before disconnecting a drive. Resume checks the pinned file and saved checkpoints. A digest mismatch requires a fresh transfer. If a destination contains different data, choose another folder or move the conflicting file yourself.

### Lossless archives

1. Choose **Archive** on a model or open **Archives**. Check the destination and free space. New libraries normally use a dedicated `LoadedLLM Archives` folder under the first library folder. Switching stores leaves the old store in place.
2. Compression keeps the originals, shares chunks between models and checks reconstructed data against SHA-256. Keep the whole store together. Removing individual packs, manifests or indexes can make several archives unreadable.
3. Use **Verify** to check stored data. Keep an independent backup before using **Delete originals**. The app verifies the archive and matching originals again. Once file deletion starts, cancellation is unavailable.
4. **Restore** writes verified files. Choose another folder if originals still exist. Add the destination in Settings to index a restored model outside the library. Export a portable `.llma` to a fresh filename and import it in a different store. Model titles, identifiers and relative filenames can still identify your work.
5. Savings depend on the weights and shared data. Already quantized models can save very little. The 128 MiB index limit depends on chunk count. Switch to a second store at the capacity warning. If an index is missing or corrupt, preserve the store and recover it from backup.

### Offline quantization

Open **Quantize** on a GGUF model in Library or Archives. Install the pinned llama.cpp tool once while online. With a linked repository, online preparation may also fetch recipe headers and an importance matrix. The cached tool and recipes work offline. Built-in presets work without a linked repository. Open **All variants** for alternate presets.

Use a complete F16, BF16 or F32 GGUF for best quality. Quantization creates a separate, lossy copy. Requantizing can further reduce quality. SafeTensors and vision projectors alone are unsupported. Archived input needs temporary space for the restored files and output. Keep the app open and reopen a background job from the footer. After a failure, check free space, reconnect the drive and verify the source before retrying.

## Privacy

- The background scanner checks registered folders roughly every 12 seconds. Select folders on local drives. The scanner skips junctions, symlinks, and files with multiple hard links, and retains the index for disconnected drives. Common numbered shards and quantization suffixes are grouped within a folder.
- File headers and nearby `config.json` files supply local metadata. Tensor-element counts appear as approximate parameter counts. Memory estimates cover model weights. Missing fields display **Unknown**.
- Automatic Hugging Face lookup is off by default, including for existing libraries. If you enable it in Settings, LoadedLLM can send an embedded Hugging Face repository ID or search using a filename or parent folder name. Local file hashes and contents stay on the device.
- **Work offline** pauses downloads and stops new online operations. With automatic lookup off you can still request downloads and search Discover while online. For network errors check HTTPS access, proxy settings and repository permissions.
- JSON metadata exports can contain local identifiers and cached model information. Imports merge metadata without granting access to more folders. Back up model files separately.
- Local app data lives under `%LOCALAPPDATA%/app.loadedllm.library` on Windows, `~/Library/Application Support/app.loadedllm.library` on macOS and `$XDG_DATA_HOME/app.loadedllm.library` on Linux (normally `~/.local/share/app.loadedllm.library`).
- If another instance is open, return to that window or let it finish closing. If an update fails, check the reported tool, network or disk issue. A fresh source build in a separate folder shows full compiler diagnostics. Redact private paths and credentials before sharing logs.

## App updates

Open **Settings → App updates → Check for updates**. Automatic checks run at launch and daily while online unless switched off. You choose when to install.

Choose **Build & Restart** to verify the signed source update and build it locally. The previous version stays beside the installed app for rollback. Close LoadedLLM before restoring a backup. Same-version updates are not offered.

See [development and testing](DEVELOPMENT.md) for build checks, benchmarks and release procedures.

## License and credits

LoadedLLM is available under the [MIT license](LICENSE).

Model cards identify publishers and model families using [Lobe Icons](https://github.com/lobehub/lobe-icons) under its [MIT license](src/assets/logos/LOBE-LICENSE.txt), the current [Google G](https://about.google/brand-resource-center/brand-elements/) and profile images from [Prism ML](https://huggingface.co/prism-ml) and [Thinking Machines Lab](https://huggingface.co/thinkingmachines). The library screenshot links to an earlier interface. All marks belong to their respective owners. No endorsement is implied.

See [third-party licenses and notices](THIRD_PARTY_LICENSES.md) or open **Settings → Licenses and notices** in a native build. Keep the project license and notices with redistributed copies.
