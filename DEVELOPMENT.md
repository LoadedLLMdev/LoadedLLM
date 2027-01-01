# Developing LoadedLLM

For development, use `npm ci --ignore-scripts` followed by `npm run tauri dev`. Development builds cannot replace themselves.

References for supported formats and repository metadata are available in the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), [SafeTensors documentation](https://huggingface.co/docs/safetensors/index), and [Hugging Face Hub API](https://huggingface.co/docs/hub/api).

## Verification and notices

Run the default suites from the repository root.

```sh
npm run test:frontend
cargo test --locked --manifest-path llma/Cargo.toml
cargo test --locked --manifest-path src-tauri/Cargo.toml
```

For release verification, also run both commands below. Set `LOADEDLLM_TEST_ZIP` to the absolute path of the named source ZIP. Set `LOADEDLLM_PACKAGE_FIXTURES` to a directory containing the Windows x64 CPU ZIP and macOS ARM64 tar archive pinned in `src-tauri/src/quant_package.rs`. On Linux also include the pinned Ubuntu x64 tar archive and run with an unlocked test keyring. The first command compiles the ZIP in a temporary directory. The second uses an isolated native credential, checks both tool archives, runs the native quantizer on synthetic data and downloads a small public model from Hugging Face.

```sh
cargo test --locked --manifest-path src-tauri/Cargo.toml source_package_build -- --ignored --nocapture
cargo test --locked --manifest-path src-tauri/Cargo.toml -- --ignored --exact credentials::tests::isolated_native_store_roundtrip quant_package::tests::official_archives_unpack_without_running_tools quantize::native_quantizer_roundtrip transfers::tests::public_hub_verified_download --test-threads=1
```

For the v1.0.0 source revision pinned in the README, expect 76 default tests on Windows and 78 on macOS or Linux, one source build and four integration tests. Counts vary by revision. The lock test starts its own helper subprocess. Count the parent test once.

The command `cargo run --release --locked --manifest-path llma/Cargo.toml -- bench --size-mb 16` uses synthetic weights. To measure real savings, archive a disposable copy into an empty store, restore into a fresh directory and compare every SHA-256. Record model revision, mode, physical store bytes, drive, hardware and elapsed time. Measure shared variants separately.

See [third-party licenses and notices](THIRD_PARTY_LICENSES.md).

Generate a standalone HTML preview with `npm run preview:html`. Production builds skip this step.

## Publishing updates (repository checkout only)

The installation prompt pins an already verified source commit and the SHA-256 of its GitHub ZIP. When updating the prompt, verify the extracted tree against the reviewed commit, test a clean install and refresh both pins together. [GitHub can change ZIP compression](https://docs.github.com/en/repositories/working-with-files/using-files/downloading-source-code-archives). Investigate a mismatch before changing a digest. Keep source builds separate from distribution experiments.

A push to `main` runs checks. Confirm **Ubuntu native verification** passed for the release commit before tagging. Public source releases use version tags.

Keep the stable private signing key and a secure backup outside Git. Bump the version in Tauri, package manifests and lockfiles. Only push a matching `vX.Y.Z` tag when ready for public distribution. CI checks Windows and macOS builds before attaching the source ZIP and checksum to a GitHub release. Review the release and test it before offering it in the app.

On the signing machine, use PowerShell 7.4 or later at the tagged commit. Use the ZIP digest printed by the trusted release job.

```powershell
./scripts/publish-update.ps1 -SourceSha256 <zip-digest> -Publish
```

Omitting `-Publish` writes a local signed manifest without committing it. Publishing updates `source.json` on the `updates` branch and leaves the legacy feed intact.

GitHub counts downloads of the named source ZIP, including repeat downloads and updates. These counts do not measure unique installs.
