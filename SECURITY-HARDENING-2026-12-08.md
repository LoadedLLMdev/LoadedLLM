# LoadedLLM 0.1.1 security hardening

December 8, 2026 · Windows x64

The original LoadedLLM 0.1.0 executables remain quarantined. The old installer contains their exact payload and remains on hold. This work addresses the findings in the original audit. No LoadedLLM executable or compiled project test was launched as part of this work. [Original security audit](SECURITY-AUDIT-2026-12-08.md)

## Changes

| Finding | Change and evidence |
| --- | --- |
| Vulnerable JSON parser | Pinned `serde_json` 1.0.157, `url` 2.5.9, and `cookie` 0.18.3. Added independent limits for JSON bytes, depth, structural tokens, strings and retained metadata. Model headers and sidecars are read from verified handles. Models that exceed the limits can remain indexed with a metadata error. [Dependency declarations](src-tauri/Cargo.toml#L14) · [Lockfile](src-tauri/Cargo.lock#L359) · [JSON limits](src-tauri/src/metadata.rs#L4) · [Metadata extraction](src-tauri/src/formats.rs#L235) |
| Path checks separated from file operations | Start from a local volume handle, open names relative to verified parent handles, reject reparse points and multiple hard links, and bind the catalog to Windows file and root identities. Confirm deletion on a held, verified handle. Publish downloaded files through their existing handles without replacing a destination. [Windows file access](src-tauri/src/secure_fs.rs#L100) · [Identity validation](src-tauri/src/scanner.rs#L247) · [Handle-bound publication and deletion](src-tauri/src/secure_fs.rs#L423) |
| Predictable download staging and untrusted integrity data | Use random, exclusive staging files and store both file and parent identities for resume. Re-fetch the expected size and digest from the pinned Hugging Face revision. Check SHA-256 for LFS objects and use a published Git blob ID only for files up to 32 MiB. Require a known size, apply a 256 GiB per-file limit, reserve space, and verify bytes before publication. Imported repository cards cannot provide transfer integrity data. [Pinned metadata request](src-tauri/src/hub.rs#L168) · [Integrity and staging](src-tauri/src/transfers.rs#L275) · [Archive import](src-tauri/src/main.rs#L456) |
| Automatic disclosure of local names | Default automatic external metadata lookups to off for new and existing profiles. The Settings switch explains which names can be sent. Manual requests remain available while automatic lookup is off. Offline mode blocks both. [Default and policy](src-tauri/src/model.rs#L126) · [Automatic-request gate](src-tauri/src/library.rs#L310) · [Settings switch](src/main.tsx#L347) |
| System SQLite DLL search and local catalog risks | Statically link SQLite 3.54.1, use the normal per-user app data location, validate catalog paths and schema, and enable SQLite defensive mode. The production app no longer accepts a profile-directory environment override. [Database implementation](src-tauri/src/database.rs#L1) · [Application setup](src-tauri/src/main.rs#L552) |

Library folders must be on local volumes. Previously downloaded models and metadata remain in place. Partial files created by 0.1.0 stay untouched. Resuming those jobs creates a fresh stage.

## Verification

- TypeScript type-check and Rust `cargo check --release --tests --locked --offline` passed. The test sources compiled. The app and compiled tests were not run.
- A separate Windows API check used disposable files to verify local-volume opens, handle-relative enumeration, junction rejection, hard-link counts, no-overwrite publication, and handle-bound deletion. Windows denied permission to create the separate symbolic-link fixture, so that fixture was not tested. [Windows API check output](.verification/hardening/windows-api-check.txt)
- A direct HTTPS query against a public Hugging Face test repository confirmed that the pinned revision endpoint returns the commit, file sizes, LFS SHA-256, and Git blob IDs. This checked the endpoint without exercising the application transfer flow.
- The final source was staged in a fresh directory. The check matched 451 locked Rust archives, 11,623 extracted files from the 271 Windows build packages, and all 4,957 extracted files from the 43 installed npm packages. OSV covered 557 locked versions and returned zero matches in the Windows build graph. npm installation used the lockfile and disabled lifecycle scripts. [Clean input checks](.verification/hardening/clean-input-verification.json) · [Registry comparisons](.verification/hardening/registry-check.json)

## Build and Defender result

The offline build produced an unsigned Windows x64 executable. Static inspection verified SQLite 3.54.1 is bundled and the executable has no system SQLite DLL import. The delivery copy matched the build output. [Build log](.verification/hardening/final-build.txt) · [Static executable checks](.verification/hardening/final-pe.json) · [SHA-256](hardened-release/SHA256SUMS.txt)

Defender and real-time protection remained enabled with security intelligence version `1.465.8.0`. Defender's custom scans reported no threats for both the build output and the exact delivery copy. The project event review found zero new detections or remediation records from 5:05 p.m. through 5:15 p.m. Pacific on December 8. These results apply to this rebuild. The cause of the 0.1.0 detection remains undetermined. [Build-output scan](.verification/hardening/defender-candidate-scan.txt) · [Delivery scan](.verification/hardening/defender-delivery-scan.txt) · [Final event review](.verification/hardening/defender-final-events.json)
