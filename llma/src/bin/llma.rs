use llma::codecs::{compress_best, compress_standalone, decompress_chunk};
use llma::format::{CompressionMode, TensorDtype};
use llma::store::{collect_input_from_path, PackStore};
use std::env;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn fmt_bytes(b: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut val = b as f64;
    let mut idx = 0;
    while val >= 1024.0 && idx + 1 < UNITS.len() {
        val /= 1024.0;
        idx += 1;
    }
    if idx == 0 {
        format!("{b} B")
    } else {
        format!("{val:.2} {}", UNITS[idx])
    }
}

fn parse_mode(s: &str) -> CompressionMode {
    match s.to_ascii_lowercase().as_str() {
        "fast" => CompressionMode::Fast,
        "max" => CompressionMode::Max,
        _ => CompressionMode::Balanced,
    }
}

fn usage() {
    eprintln!(
        "llma — LoadedLLM Lossless Model Archive CLI (v0.1.0)\n\
         \n\
         Usage:\n\
           llma estimate <paths...> --store <dir> [--mode fast|balanced|max] [--json]\n\
           llma archive  <paths...> --store <dir> [--mode fast|balanced|max] [--json]\n\
           llma restore  <model-id> --store <dir> --out <dir> [--overwrite]\n\
           llma verify   <model-id|--all> --store <dir>\n\
           llma ls       --store <dir> [--json]\n\
           llma delete-preview <model-id> --store <dir>\n\
           llma delete   <model-id> --store <dir>\n\
           llma gc       --store <dir>\n\
           llma export   <model-id> --store <dir> --out <file.llma>\n\
           llma import   <file.llma> --store <dir>\n\
           llma bench    [--size-mb N] [real-model-paths...]"
    );
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        usage();
        return Ok(());
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];

    let mut store_dir: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut mode = CompressionMode::Balanced;
    let mut json_out = false;
    let mut overwrite = false;
    let mut verify_all = false;
    let mut size_mb: usize = 32;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--store" => {
                i += 1;
                store_dir = rest.get(i).map(PathBuf::from);
            }
            "--out" => {
                i += 1;
                out_path = rest.get(i).map(PathBuf::from);
            }
            "--mode" => {
                i += 1;
                if let Some(m) = rest.get(i) {
                    mode = parse_mode(m);
                }
            }
            "--size-mb" => {
                i += 1;
                if let Some(v) = rest.get(i) {
                    size_mb = v.parse().unwrap_or(32).clamp(4, 512);
                }
            }
            "--json" => json_out = true,
            "--overwrite" => overwrite = true,
            "--all" => verify_all = true,
            other => positional.push(other.to_owned()),
        }
        i += 1;
    }

    match cmd {
        "bench" => {
            run_bench(size_mb, mode, &positional)?;
        }
        "ls" => {
            let store = PackStore::open(store_dir.ok_or("Missing --store <dir>")?)?;
            let summary = store.summary()?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!("Store: {}", summary.store_path);
                println!(
                    "Models: {} | Logical: {} | Physical: {} | Saved: {} ({:.1}%)",
                    summary.model_count,
                    fmt_bytes(summary.total_logical_bytes),
                    fmt_bytes(summary.total_physical_bytes),
                    fmt_bytes(summary.total_saved_bytes),
                    summary.savings_pct
                );
                for m in &summary.models {
                    println!(
                        "  - {} [{}]  {} -> {} exclusive ({} ref, dedup {}, {} deltas, SHA-256 {})",
                        m.model_id,
                        m.title,
                        fmt_bytes(m.original_bytes),
                        fmt_bytes(m.exclusive_physical_bytes),
                        fmt_bytes(m.referenced_physical_bytes),
                        fmt_bytes(m.deduped_bytes),
                        m.delta_chunks,
                        if m.verified_sha256 { "OK" } else { "UNVERIFIED" }
                    );
                }
            }
        }
        "estimate" => {
            let store = PackStore::open(store_dir.ok_or("Missing --store <dir>")?)?;
            if positional.is_empty() {
                return Err("Provide one or more model file/directory paths".into());
            }
            let inputs: Vec<_> = positional
                .iter()
                .map(|p| collect_input_from_path(Path::new(p), None, None))
                .collect::<io::Result<_>>()?;
            let est = store.estimate_models(&inputs, mode)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&est)?);
            } else {
                for m in &est.models {
                    println!(
                        "  {} ({}): {} -> ~{} (save ~{}, {:.1}%){}",
                        m.title,
                        m.primary_dtype,
                        fmt_bytes(m.original_bytes),
                        fmt_bytes(m.estimated_stored_bytes),
                        fmt_bytes(m.estimated_saved_bytes),
                        m.estimated_savings_pct,
                        m.detected_base
                            .as_ref()
                            .map(|b| format!(" [shared/delta with {b}]"))
                            .unwrap_or_default()
                    );
                }
                println!(
                    "Total: {} -> ~{} (save ~{}, {:.1}%)",
                    fmt_bytes(est.total_original_bytes),
                    fmt_bytes(est.total_estimated_stored_bytes),
                    fmt_bytes(est.total_estimated_saved_bytes),
                    est.total_savings_pct
                );
                if let Some(w) = est.warning {
                    println!("WARNING: {w}");
                }
            }
        }
        "archive" => {
            let store = PackStore::open(store_dir.ok_or("Missing --store <dir>")?)?;
            if positional.is_empty() {
                return Err("Provide one or more model file/directory paths".into());
            }
            let mut all_stats = Vec::new();
            for p in &positional {
                let input = collect_input_from_path(Path::new(p), None, None)?;
                let stats = store.archive_model(&input, mode, None, |ev| {
                    if json_out {
                        if let Ok(line) = serde_json::to_string(&ev) {
                            println!("{line}");
                        }
                    } else {
                        let pct = if ev.bytes_total > 0 {
                            (ev.bytes_done as f64 / ev.bytes_total as f64) * 100.0
                        } else {
                            100.0
                        };
                        eprint!(
                            "\r[{}] {} {:5.1}% ({}/s)          ",
                            ev.stage,
                            ev.model_title,
                            pct,
                            fmt_bytes(ev.speed_bps)
                        );
                    }
                })?;
                if !json_out {
                    eprintln!();
                    let saved = stats.original_bytes.saturating_sub(stats.new_physical_bytes);
                    let pct = if stats.original_bytes > 0 {
                        (saved as f64 / stats.original_bytes as f64) * 100.0
                    } else {
                        0.0
                    };
                    println!(
                        "Archived {} ({}): {} -> {} added ({:.1}% saved, dedup {}, {} delta chunks, compress {}ms, verify {}ms, SHA-256 VERIFIED)",
                        stats.title,
                        stats.model_id,
                        fmt_bytes(stats.original_bytes),
                        fmt_bytes(stats.new_physical_bytes),
                        pct,
                        fmt_bytes(stats.deduped_bytes),
                        stats.delta_chunks,
                        stats.compress_ms,
                        stats.verify_ms
                    );
                }
                all_stats.push(stats);
            }
            if json_out {
                println!("{}", serde_json::to_string_pretty(&all_stats)?);
            }
        }
        "restore" => {
            let store = PackStore::open(store_dir.ok_or("Missing --store <dir>")?)?;
            let model_id = positional.first().ok_or("Missing <model-id>")?;
            let dest = out_path.ok_or("Missing --out <dir>")?;
            let restored = store.restore_model(model_id, &dest, overwrite, None, |ev| {
                let pct = if ev.bytes_total > 0 {
                    (ev.bytes_done as f64 / ev.bytes_total as f64) * 100.0
                } else {
                    100.0
                };
                eprint!(
                    "\r[{}] {} {:5.1}% ({}/s)          ",
                    ev.stage,
                    ev.model_title,
                    pct,
                    fmt_bytes(ev.speed_bps)
                );
            })?;
            eprintln!();
            println!(
                "Restored {} file(s) with SHA-256 verified to {}",
                restored.len(),
                dest.display()
            );
        }
        "verify" => {
            let store = PackStore::open(store_dir.ok_or("Missing --store <dir>")?)?;
            let ids: Vec<String> = if verify_all {
                store
                    .list_manifests()?
                    .into_iter()
                    .map(|m| m.model_id)
                    .collect()
            } else {
                vec![positional
                    .first()
                    .ok_or("Missing <model-id> or --all")?
                    .clone()]
            };
            for id in ids {
                let t0 = Instant::now();
                let m = store.verify_model(&id, None, |_, _| {})?;
                let secs = t0.elapsed().as_secs_f64().max(0.001);
                println!(
                    "VERIFIED OK: {} ({}) — {} in {:.2}s ({}/s)",
                    m.model_id,
                    m.title,
                    fmt_bytes(m.original_bytes),
                    secs,
                    fmt_bytes((m.original_bytes as f64 / secs) as u64)
                );
            }
        }
        "delete-preview" => {
            let store = PackStore::open(store_dir.ok_or("Missing --store <dir>")?)?;
            let id = positional.first().ok_or("Missing <model-id>")?;
            let p = store.delete_preview(id)?;
            println!(
                "Delete preview for {} ({}): reclaims {}, keeps {} shared with {:?}",
                p.model_id,
                p.title,
                fmt_bytes(p.reclaimable_bytes),
                fmt_bytes(p.kept_shared_bytes),
                p.shared_with_models
            );
        }
        "delete" => {
            let store = PackStore::open(store_dir.ok_or("Missing --store <dir>")?)?;
            let id = positional.first().ok_or("Missing <model-id>")?;
            let reclaimed = store.delete_model(id)?;
            println!("Deleted {id}. Reclaimed {}.", fmt_bytes(reclaimed));
        }
        "gc" => {
            let store = PackStore::open(store_dir.ok_or("Missing --store <dir>")?)?;
            let reclaimed = store.gc()?;
            println!("GC complete. Reclaimed {}.", fmt_bytes(reclaimed));
        }
        "export" => {
            let store = PackStore::open(store_dir.ok_or("Missing --store <dir>")?)?;
            let id = positional.first().ok_or("Missing <model-id>")?;
            let out = out_path.ok_or("Missing --out <file.llma>")?;
            let bytes = store.export_cold_archive(id, &out)?;
            println!("Exported {id} to {} ({}).", out.display(), fmt_bytes(bytes));
        }
        "import" => {
            let store = PackStore::open(store_dir.ok_or("Missing --store <dir>")?)?;
            let file = positional.first().ok_or("Missing <file.llma>")?;
            let m = store.import_cold_archive(file)?;
            println!(
                "Imported {} ({}) with SHA-256 verified.",
                m.model_id, m.title
            );
        }
        _ => {
            usage();
            return Err(format!("Unknown subcommand: {cmd}").into());
        }
    }
    Ok(())
}

// ============================================================================
// Phase 0 Benchmark Harness (Synthetic Realistic Weights + Real Models)
// ============================================================================

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn next_f32_normal(&mut self) -> f32 {
        // Approximate N(0, 1) via sum of 6 uniforms (Central Limit Theorem)
        let mut s = 0.0f32;
        for _ in 0..6 {
            let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            s += u;
        }
        (s - 3.0) * 1.4142135
    }
}

fn f32_to_bf16_bits(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}

fn generate_realistic_bf16(n_weights: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut out = Vec::with_capacity(n_weights * 2);
    for _ in 0..n_weights {
        let w = rng.next_f32_normal() * 0.025; // typical Transformer std=0.02..0.03
        out.extend_from_slice(&f32_to_bf16_bits(w).to_le_bytes());
    }
    out
}

fn generate_abliterated_bf16(base: &[u8], seed: u64) -> Vec<u8> {
    // Simulate rank-1 orthogonalization (abliteration): small perturbation ~0.0005..0.002 on modified layers
    let mut rng = Lcg(seed);
    let mut out = Vec::with_capacity(base.len());
    for pair in base.chunks_exact(2) {
        let b_bits = u16::from_le_bytes([pair[0], pair[1]]);
        let w = f32::from_bits(u32::from(b_bits) << 16);
        let delta = rng.next_f32_normal() * 0.0004;
        out.extend_from_slice(&f32_to_bf16_bits(w + delta).to_le_bytes());
    }
    out
}

fn generate_realistic_fp8_e4m3(n_weights: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut out = Vec::with_capacity(n_weights);
    for _ in 0..n_weights {
        let w = rng.next_f32_normal() * 0.025;
        let sign = if w < 0.0 { 1u8 } else { 0u8 };
        let aw = w.abs().max(1e-6);
        // Quantize log2 magnitude into 4-bit exponent (concentrated around 4..9 like real FP8 weights)
        let exp = ((aw.log2() + 11.0).round() as i32).clamp(0, 15) as u8;
        let mant = (rng.next_u64() & 0x07) as u8;
        out.push((sign << 7) | (exp << 3) | mant);
    }
    out
}

fn generate_realistic_mxfp4(n_blocks: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut out = Vec::with_capacity(n_blocks * 17);
    for _ in 0..n_blocks {
        // ue8m0 block scale concentrated in a narrow ~6 exponent range (120..126)
        let scale = (123i32 + (rng.next_f32_normal() * 1.1).round() as i32).clamp(115, 130) as u8;
        out.push(scale);
        for _ in 0..16 {
            out.push((rng.next_u64() >> 32) as u8);
        }
    }
    out
}

fn generate_realistic_q4k_pair(n_blocks: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
    let mut rng = Lcg(seed);
    let mut base = Vec::with_capacity(n_blocks * 144);
    let mut ablit = Vec::with_capacity(n_blocks * 144);
    for _ in 0..n_blocks {
        // d, dmin (f16)
        let d_b = (0x2800u16).wrapping_add((rng.next_u64() % 300) as u16);
        let dm_b = (0x2400u16).wrapping_add((rng.next_u64() % 300) as u16);
        base.extend_from_slice(&d_b.to_le_bytes());
        base.extend_from_slice(&dm_b.to_le_bytes());
        // Abliterated: ~85% of blocks have tiny ±0..1 scale nudge
        let d_a = if (rng.next_u64() % 10) < 7 {
            d_b
        } else {
            d_b.wrapping_add(1)
        };
        let dm_a = if (rng.next_u64() % 10) < 7 {
            dm_b
        } else {
            dm_b.wrapping_add(1)
        };
        ablit.extend_from_slice(&d_a.to_le_bytes());
        ablit.extend_from_slice(&dm_a.to_le_bytes());

        for _ in 0..12 {
            let s = (rng.next_u64() & 0x3F) as u8;
            base.push(s);
            let ds = if (rng.next_u64() % 10) < 8 { 0 } else { 1 };
            ablit.push(s.wrapping_add(ds));
        }
        for _ in 0..128 {
            let lo = (rng.next_u64() & 0x0F) as u8;
            let hi = ((rng.next_u64() >> 8) & 0x0F) as u8;
            base.push(lo | (hi << 4));
            // ~82% identical nibbles, ~15% ±1 nudge, ~3% ±2 nudge (realistic abliterated Q4_K modified tensor)
            let perturb = |q: u8, r: u64| -> u8 {
                let p = r % 100;
                if p < 82 {
                    q
                } else if p < 90 {
                    q.wrapping_add(1) & 0x0F
                } else if p < 97 {
                    q.wrapping_sub(1) & 0x0F
                } else {
                    q.wrapping_add(2) & 0x0F
                }
            };
            let alo = perturb(lo, rng.next_u64());
            let ahi = perturb(hi, rng.next_u64());
            ablit.push(alo | (ahi << 4));
        }
    }
    (base, ablit)
}

fn write_test_safetensors(path: &Path, tensors: &[(&str, &str, &[u8])]) -> io::Result<()> {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for &(name, dtype, bytes) in tensors {
        let end = offset + bytes.len();
        let elem_bytes = match dtype {
            "BF16" | "F16" => 2,
            "F32" => 4,
            _ => 1,
        };
        let entry = serde_json::json!({
            "dtype": dtype,
            "shape": [bytes.len() / elem_bytes],
            "data_offsets": [offset, end]
        });
        header.insert(name.to_owned(), entry);
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&header).unwrap();
    let mut f = File::create(path)?;
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    f.write_all(&header_bytes)?;
    for &(_, _, bytes) in tensors {
        f.write_all(bytes)?;
    }
    f.sync_all()?;
    Ok(())
}

fn run_bench(
    size_mb: usize,
    mode: CompressionMode,
    real_paths: &[String],
) -> Result<(), Box<dyn std::error::Error>> {
    println!("# LLMA Phase 0 Lossless Compression Benchmark (mode: {mode:?})");
    println!();
    println!(
        "| Workload | Raw Size | Zstd-3 Baseline | LLMA Stored | LLMA Savings | Compress | Decode | Exact |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|:---:|");

    let n_bytes = size_mb * 1024 * 1024;

    // 1. Standalone BF16
    {
        let data = generate_realistic_bf16(n_bytes / 2, 0xBEEF1);
        let zstd_sz = zstd::bulk::compress(&data, 3)?.len();
        let t0 = Instant::now();
        let enc = compress_standalone(&data, TensorDtype::BF16, mode)?;
        let c_s = t0.elapsed().as_secs_f64().max(1e-6);
        let t1 = Instant::now();
        let dec = decompress_chunk(enc.codec, &enc.payload, data.len(), None)?;
        let d_s = t1.elapsed().as_secs_f64().max(1e-6);
        let ok = dec == data;
        let pct = (1.0 - enc.payload.len() as f64 / data.len() as f64) * 100.0;
        let zpct = (1.0 - zstd_sz as f64 / data.len() as f64) * 100.0;
        println!(
            "| BF16 Standalone ({}) | {} | {} ({:.1}%) | {} | **{:.1}%** | {:.2} GB/s | {:.2} GB/s | {} |",
            enc.codec.label(),
            fmt_bytes(data.len() as u64),
            fmt_bytes(zstd_sz as u64),
            zpct,
            fmt_bytes(enc.payload.len() as u64),
            pct,
            (data.len() as f64 / 1e9) / c_s,
            (data.len() as f64 / 1e9) / d_s,
            if ok { "PASS" } else { "FAIL" }
        );
    }

    // 2. Standalone FP8 E4M3
    {
        let data = generate_realistic_fp8_e4m3(n_bytes, 0xF8E4);
        let zstd_sz = zstd::bulk::compress(&data, 3)?.len();
        let t0 = Instant::now();
        let enc = compress_standalone(&data, TensorDtype::F8E4M3, mode)?;
        let c_s = t0.elapsed().as_secs_f64().max(1e-6);
        let t1 = Instant::now();
        let dec = decompress_chunk(enc.codec, &enc.payload, data.len(), None)?;
        let d_s = t1.elapsed().as_secs_f64().max(1e-6);
        let ok = dec == data;
        let pct = (1.0 - enc.payload.len() as f64 / data.len() as f64) * 100.0;
        let zpct = (1.0 - zstd_sz as f64 / data.len() as f64) * 100.0;
        println!(
            "| FP8 E4M3 Standalone ({}) | {} | {} ({:.1}%) | {} | **{:.1}%** | {:.2} GB/s | {:.2} GB/s | {} |",
            enc.codec.label(),
            fmt_bytes(data.len() as u64),
            fmt_bytes(zstd_sz as u64),
            zpct,
            fmt_bytes(enc.payload.len() as u64),
            pct,
            (data.len() as f64 / 1e9) / c_s,
            (data.len() as f64 / 1e9) / d_s,
            if ok { "PASS" } else { "FAIL" }
        );
    }

    // 3. Standalone MXFP4 (DS-style)
    {
        let data = generate_realistic_mxfp4(n_bytes / 17, 0x4F4);
        let zstd_sz = zstd::bulk::compress(&data, 3)?.len();
        let t0 = Instant::now();
        let enc = compress_standalone(&data, TensorDtype::MXFP4, mode)?;
        let c_s = t0.elapsed().as_secs_f64().max(1e-6);
        let t1 = Instant::now();
        let dec = decompress_chunk(enc.codec, &enc.payload, data.len(), None)?;
        let d_s = t1.elapsed().as_secs_f64().max(1e-6);
        let ok = dec == data;
        let pct = (1.0 - enc.payload.len() as f64 / data.len() as f64) * 100.0;
        let zpct = (1.0 - zstd_sz as f64 / data.len() as f64) * 100.0;
        println!(
            "| MXFP4 Standalone ({}) | {} | {} ({:.1}%) | {} | **{:.1}%** | {:.2} GB/s | {:.2} GB/s | {} |",
            enc.codec.label(),
            fmt_bytes(data.len() as u64),
            fmt_bytes(zstd_sz as u64),
            zpct,
            fmt_bytes(enc.payload.len() as u64),
            pct,
            (data.len() as f64 / 1e9) / c_s,
            (data.len() as f64 / 1e9) / d_s,
            if ok { "PASS" } else { "FAIL" }
        );
    }

    // 4. BF16 Modified Tensor Delta (Base vs Abliterated)
    {
        let base = generate_realistic_bf16(n_bytes / 2, 0x1001);
        let ablit = generate_abliterated_bf16(&base, 0x2002);
        let t0 = Instant::now();
        let enc = compress_best(&ablit, Some(&base), TensorDtype::BF16, mode)?;
        let c_s = t0.elapsed().as_secs_f64().max(1e-6);
        let t1 = Instant::now();
        let dec = decompress_chunk(enc.codec, &enc.payload, ablit.len(), Some(&base))?;
        let d_s = t1.elapsed().as_secs_f64().max(1e-6);
        let ok = dec == ablit;
        let pct = (1.0 - enc.payload.len() as f64 / ablit.len() as f64) * 100.0;
        println!(
            "| BF16 Abliterated Modified Tensor ({}) | {} | N/A | {} | **{:.1}%** | {:.2} GB/s | {:.2} GB/s | {} |",
            enc.codec.label(),
            fmt_bytes(ablit.len() as u64),
            fmt_bytes(enc.payload.len() as u64),
            pct,
            (ablit.len() as f64 / 1e9) / c_s,
            (ablit.len() as f64 / 1e9) / d_s,
            if ok { "PASS" } else { "FAIL" }
        );
    }

    // 5. Q4_K Modified Tensor Delta (Base vs Abliterated)
    {
        let (base, ablit) = generate_realistic_q4k_pair(n_bytes / 144, 0x4444);
        let t0 = Instant::now();
        let enc = compress_best(&ablit, Some(&base), TensorDtype::Q4K, mode)?;
        let c_s = t0.elapsed().as_secs_f64().max(1e-6);
        let t1 = Instant::now();
        let dec = decompress_chunk(enc.codec, &enc.payload, ablit.len(), Some(&base))?;
        let d_s = t1.elapsed().as_secs_f64().max(1e-6);
        let ok = dec == ablit;
        let pct = (1.0 - enc.payload.len() as f64 / ablit.len() as f64) * 100.0;
        println!(
            "| Q4_K Abliterated Modified Tensor ({}) | {} | N/A | {} | **{:.1}%** | {:.2} GB/s | {:.2} GB/s | {} |",
            enc.codec.label(),
            fmt_bytes(ablit.len() as u64),
            fmt_bytes(enc.payload.len() as u64),
            pct,
            (ablit.len() as f64 / 1e9) / c_s,
            (ablit.len() as f64 / 1e9) / d_s,
            if ok { "PASS" } else { "FAIL" }
        );
    }

    // 6. Full End-to-End PackStore Pair Test: 2 full SafeTensors BF16 models (Base + Abliterated: 60% identical tensors, 40% abliterated!)
    {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp = env::temp_dir().join(format!("llma-bench-{}-{stamp}", std::process::id()));
        let store_dir = tmp.join("store");
        fs::create_dir(&tmp)?;
        let base_st = tmp.join("model-base.safetensors");
        let ablit_st = tmp.join("model-abliterated.safetensors");

        let chunk_w = (n_bytes / 2) / 5; // 5 tensors per model
        let t_embed = generate_realistic_bf16(chunk_w, 1);
        let t_q = generate_realistic_bf16(chunk_w, 2);
        let t_k = generate_realistic_bf16(chunk_w, 3);
        let t_o = generate_realistic_bf16(chunk_w, 4);
        let t_down = generate_realistic_bf16(chunk_w, 5);
        let t_o_ablit = generate_abliterated_bf16(&t_o, 104);
        let t_down_ablit = generate_abliterated_bf16(&t_down, 105);

        write_test_safetensors(
            &base_st,
            &[
                ("model.embed_tokens.weight", "BF16", &t_embed),
                ("model.layers.0.self_attn.q_proj.weight", "BF16", &t_q),
                ("model.layers.0.self_attn.k_proj.weight", "BF16", &t_k),
                ("model.layers.0.self_attn.o_proj.weight", "BF16", &t_o),
                ("model.layers.0.mlp.down_proj.weight", "BF16", &t_down),
            ],
        )?;
        write_test_safetensors(
            &ablit_st,
            &[
                ("model.embed_tokens.weight", "BF16", &t_embed),
                ("model.layers.0.self_attn.q_proj.weight", "BF16", &t_q),
                ("model.layers.0.self_attn.k_proj.weight", "BF16", &t_k),
                ("model.layers.0.self_attn.o_proj.weight", "BF16", &t_o_ablit),
                ("model.layers.0.mlp.down_proj.weight", "BF16", &t_down_ablit),
            ],
        )?;

        let store = PackStore::open(&store_dir)?;
        let in1 = collect_input_from_path(&base_st, Some("qwen-base"), Some("Base BF16"))?;
        let in2 = collect_input_from_path(
            &ablit_st,
            Some("qwen-ablit"),
            Some("Abliterated BF16"),
        )?;

        let t0 = Instant::now();
        let s1 = store.archive_model(&in1, mode, None, |_| {})?;
        let s2 = store.archive_model(&in2, mode, None, |_| {})?;
        let total_s = t0.elapsed().as_secs_f64().max(1e-6);
        let summary = store.summary()?;

        println!(
            "| **Pair: Base + Abliterated BF16 (PackStore)** | {} | N/A | {} | **{:.1}%** | {:.2} GB/s (incl. SHA256) | verified | {} |",
            fmt_bytes(summary.total_logical_bytes),
            fmt_bytes(summary.total_physical_bytes),
            summary.savings_pct,
            (summary.total_logical_bytes as f64 / 1e9) / total_s,
            if s1.verified_sha256 && s2.verified_sha256 { "PASS" } else { "FAIL" }
        );
        println!();
        println!(
            "  - Base stored: {} -> {} ({:.1}% saved)",
            fmt_bytes(s1.original_bytes),
            fmt_bytes(s1.new_physical_bytes),
            (1.0 - s1.new_physical_bytes as f64 / s1.original_bytes as f64) * 100.0
        );
        println!(
            "  - Abliterated added ONLY: {} -> {} ({:.1}% saved, dedup {}, {} delta chunks)",
            fmt_bytes(s2.original_bytes),
            fmt_bytes(s2.new_physical_bytes),
            (1.0 - s2.new_physical_bytes as f64 / s2.original_bytes as f64) * 100.0,
            fmt_bytes(s2.deduped_bytes),
            s2.delta_chunks
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    // 7. Optional real user-provided model files/folders!
    if !real_paths.is_empty() {
        println!();
        println!("## Real Model Paths Benchmark");
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp = env::temp_dir().join(format!("llma-real-bench-{stamp}"));
        let store = PackStore::open(&tmp)?;
        for p in real_paths {
            let input = collect_input_from_path(Path::new(p), None, None)?;
            let stats = store.archive_model(&input, mode, None, |_| {})?;
            let saved = stats.original_bytes.saturating_sub(stats.new_physical_bytes);
            let pct = if stats.original_bytes > 0 {
                (saved as f64 / stats.original_bytes as f64) * 100.0
            } else {
                0.0
            };
            println!(
                "- **{}**: {} -> {} added ({:.1}% saved, dedup {}, {} deltas, compress {:.2}s, verify {:.2}s, SHA-256 VERIFIED)",
                stats.title,
                fmt_bytes(stats.original_bytes),
                fmt_bytes(stats.new_physical_bytes),
                pct,
                fmt_bytes(stats.deduped_bytes),
                stats.delta_chunks,
                stats.compress_ms as f64 / 1000.0,
                stats.verify_ms as f64 / 1000.0
            );
        }
        let sum = store.summary()?;
        println!(
            "- **Combined Store Total**: {} logical -> {} physical (**{:.1}% saved**)",
            fmt_bytes(sum.total_logical_bytes),
            fmt_bytes(sum.total_physical_bytes),
            sum.savings_pct
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    Ok(())
}
