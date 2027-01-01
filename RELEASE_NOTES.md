# LoadedLLM 1.0.0

Keep more models. Use less storage.

LoadedLLM brings local GGUF, SafeTensors and ONNX files into one searchable library across drives on Windows x64, Apple Silicon Macs and Ubuntu 24.04 x64.

## Highlights

- **Lossless archives** share identical data across models. Verify stored files, restore to another folder or transfer a portable `.llma` archive. Keep an independent backup before deleting originals.
- **Hugging Face downloads** use pinned revisions, check published digests and resume from verified checkpoints. Gated downloads use credentials stored in Windows Credential Manager, macOS Keychain or Linux Secret Service.
- **Offline GGUF quantization** creates a separate, lossy copy from a local or archived model. Install the pinned llama.cpp tool and prepare any online recipes before disconnecting.
- **Privacy controls** keep automatic model lookup off by default. Enable Work offline to pause transfers and prevent new network requests.

## Platform notes

- **Windows x64** needs WebView2. Locally compiled executables are unsigned. Defender flagged earlier local builds as Bearfoos. Independent rebuilds passed targeted scans. The quarantined originals remain unverified. Keep protection enabled and stop if a security tool reports a warning.
- **Apple Silicon** builds are ad hoc signed locally and are not notarized. Intel Macs are untested.
- **Ubuntu 24.04 x64** requires desktop libraries and an unlocked Secret Service provider for saved tokens. Use a local filesystem with advisory locking and atomic no-overwrite renames. The CPU quantizer requires executable storage in the app data directory. Startup was tested under Xvfb. Wayland, hardware acceleration, large-model workloads and other Linux targets remain unverified.
- The Linux GTK stack uses Rust `glib` 0.18.5. [RUSTSEC-2024-0429](https://rustsec.org/advisories/RUSTSEC-2024-0429.html) describes an unsound string iterator fixed in 0.20.0. No direct use was found in LoadedLLM. Upstream compatibility work is still needed. See the README for additional dependency notes.

## Install or update

Download **LoadedLLM-v1.0.0-source.zip** and **SHA256SUMS.txt** from the release assets. Verify the ZIP checksum, extract it to a fresh folder and follow the included README. Run `node scripts/build-source.mjs` with the listed prerequisites installed. The automatic GitHub archives are unsuitable for the in-app updater.

This refreshed v1.0.0 source includes fixes for shared companion file deletion, archived quantization metadata, download recovery and local builds. If you installed an earlier v1.0.0, rebuild from the refreshed source to receive these fixes. The updater only offers newer versions. Keep the build tools installed for future signed updates.

Keep existing archive stores intact. Model files, archive data and credentials are outside the release package. See THIRD_PARTY_LICENSES.md for dependency and artwork notices.
