# LoadedLLM 1.0.0

Keep more models. Use less storage.

LoadedLLM brings local GGUF, SafeTensors and ONNX files into one searchable library across drives on Windows x64 and Apple Silicon Macs.

## Highlights

- **Lossless archives** share identical data across models. Verify stored files, restore to another folder or transfer a portable `.llma` archive. Keep an independent backup before deleting originals.
- **Hugging Face downloads** use pinned revisions, check published digests and resume from verified checkpoints. Gated downloads use credentials stored in Windows Credential Manager or macOS Keychain.
- **Offline GGUF quantization** creates a separate, lossy copy from a local or archived model. Install the pinned llama.cpp tool and prepare any online recipes before disconnecting.
- **Privacy controls** keep automatic model lookup off by default. Enable Work offline to pause transfers and prevent new network requests.

## Install or update

Download **LoadedLLM-v1.0.0-source.zip** and **SHA256SUMS.txt** from the release assets. Verify the ZIP checksum, extract it to a fresh folder and follow the included README. Run `node scripts/build-source.mjs` with the listed prerequisites installed. The automatic GitHub archives are unsuitable for the in-app updater.

Existing public source builds can use **Settings → App updates → Build & Restart** once the signed update is available. Keep the build tools installed. Legacy installer users need a one-time source installation. Private beta updates remain separate.

Keep existing archive stores intact. Model files, archive data and credentials are outside the release package. See THIRD_PARTY_LICENSES.md for dependency and artwork notices.
