use crate::codecs::{
    compress_best, compress_delta, compress_standalone, decompress_chunk, merge_u16_rot1,
    merge_u16_rot1_scalar, split_u16_rot1, split_u16_rot1_scalar, TensorSketch,
};
use crate::format::{
    sanitize_rel_path, ChunkHeader, CodecId, CompressionMode, TensorDtype, CHUNK_HEADER_LEN,
    MAX_CHUNK_BYTES,
};
use crate::store::{collect_input_from_path, PackStore};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        // Use target/test-tmp inside workspace so tests work cleanly in sandboxed environments
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("test-tmp");
        let _ = fs::create_dir_all(&base);
        let dir = base.join(format!("{tag}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn pseudo_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;
    let mut out = vec![0u8; len];
    for b in &mut out {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *b = (x >> 56) as u8;
    }
    out
}

fn realistic_bf16(n_weights: usize, seed: u64) -> Vec<u8> {
    let mut x = seed;
    let mut out = Vec::with_capacity(n_weights * 2);
    for _ in 0..n_weights {
        let mut s = 0.0f32;
        for _ in 0..6 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s += ((x >> 40) as f32) / ((1u32 << 24) as f32);
        }
        let w = (s - 3.0) * 1.4142 * 0.025;
        let bits = (w.to_bits() >> 16) as u16;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn perturb_bf16(base: &[u8], seed: u64) -> Vec<u8> {
    let mut x = seed;
    let mut out = Vec::with_capacity(base.len());
    for pair in base.chunks_exact(2) {
        let bits = u16::from_le_bytes([pair[0], pair[1]]);
        let w = f32::from_bits(u32::from(bits) << 16);
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let d = (((x >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.0008;
        let nb = ((w + d).to_bits() >> 16) as u16;
        out.extend_from_slice(&nb.to_le_bytes());
    }
    out
}

#[test]
fn exhaustive_all_65536_u16_bit_patterns_roundtrip_bit_exact() {
    let mut all_u16 = Vec::with_capacity(65536 * 2);
    for v in 0u16..=u16::MAX {
        all_u16.extend_from_slice(&v.to_le_bytes());
    }
    let mut shifted = Vec::with_capacity(65536 * 2);
    for v in 0u16..=u16::MAX {
        shifted.extend_from_slice(&v.wrapping_add(3).to_le_bytes());
    }

    for dtype in [TensorDtype::BF16, TensorDtype::F16] {
        let enc = compress_standalone(&all_u16, dtype, CompressionMode::Balanced).unwrap();
        let dec = decompress_chunk(enc.codec, &enc.payload, all_u16.len(), None).unwrap();
        assert_eq!(dec, all_u16, "Standalone failed for {dtype:?}");

        let d_enc = compress_delta(&shifted, &all_u16, dtype, CompressionMode::Max)
            .unwrap()
            .unwrap();
        let d_dec =
            decompress_chunk(d_enc.codec, &d_enc.payload, shifted.len(), Some(&all_u16)).unwrap();
        assert_eq!(d_dec, shifted, "Delta failed for {dtype:?}");
    }
}

#[test]
fn simd_and_scalar_u16_rot1_are_bit_identical() {
    for count in [1usize, 7, 15, 16, 17, 31, 32, 33, 1023, 4096] {
        let input = pseudo_bytes(count * 2, 0xCAFE + count as u64);
        let mut exp_s = vec![0u8; count];
        let mut sm_s = vec![0u8; count];
        let mut exp_a = vec![0u8; count];
        let mut sm_a = vec![0u8; count];

        split_u16_rot1_scalar(&input, &mut exp_s, &mut sm_s);
        split_u16_rot1(&input, &mut exp_a, &mut sm_a);
        assert_eq!(exp_s, exp_a, "exp plane mismatch at count={count}");
        assert_eq!(sm_s, sm_a, "sm plane mismatch at count={count}");

        let mut merged_s = vec![0u8; count * 2];
        let mut merged_a = vec![0u8; count * 2];
        merge_u16_rot1_scalar(&exp_s, &sm_s, &mut merged_s);
        merge_u16_rot1(&exp_a, &sm_a, &mut merged_a);
        assert_eq!(merged_s, input);
        assert_eq!(merged_a, input);
    }
}

#[test]
fn all_dtypes_and_delta_codecs_roundtrip_bit_exact() {
    let cases: &[(TensorDtype, usize)] = &[
        (TensorDtype::BF16, 4096),
        (TensorDtype::F16, 4096),
        (TensorDtype::F32, 4096),
        (TensorDtype::F8E4M3, 4096),
        (TensorDtype::F8E5M2, 4096),
        (TensorDtype::MXFP4, 17 * 200),
        (TensorDtype::Q4K, 144 * 64),
        (TensorDtype::Q5K, 176 * 64),
        (TensorDtype::Q6K, 210 * 64),
        (TensorDtype::Q8_0, 34 * 128),
        (TensorDtype::Q4_0, 18 * 128),
        (TensorDtype::Raw, 4097),
    ];

    for &(dtype, len) in cases {
        let base = pseudo_bytes(len, 100 + len as u64);
        let mut target = base.clone();
        for (i, b) in target.iter_mut().enumerate() {
            if i % 7 == 0 {
                *b = b.wrapping_add(1);
            }
        }
        let s = compress_standalone(&base, dtype, CompressionMode::Balanced).unwrap();
        let sd = decompress_chunk(s.codec, &s.payload, base.len(), None).unwrap();
        assert_eq!(sd, base, "Standalone roundtrip failed for {dtype:?}");

        let d = compress_delta(&target, &base, dtype, CompressionMode::Balanced)
            .unwrap()
            .unwrap();
        let dd = decompress_chunk(d.codec, &d.payload, target.len(), Some(&base)).unwrap();
        assert_eq!(dd, target, "Delta roundtrip failed for {dtype:?}");
    }
}

#[test]
fn bf16_standalone_and_abliterated_delta_achieve_strong_lossless_savings() {
    let base = realistic_bf16(262_144, 0x1234); // 512 KiB
    let ablit = perturb_bf16(&base, 0x5678);

    // BF16 standalone should save >= 30%
    let enc = compress_standalone(&base, TensorDtype::BF16, CompressionMode::Balanced).unwrap();
    let ratio = enc.payload.len() as f64 / base.len() as f64;
    assert!(
        ratio < 0.70,
        "Expected BF16 standalone >= 30% savings, got {:.1}%",
        (1.0 - ratio) * 100.0
    );
    assert_eq!(
        decompress_chunk(enc.codec, &enc.payload, base.len(), None).unwrap(),
        base
    );

    // Sketch similarity should be very high for abliterated variant
    let s1 = TensorSketch::compute(&base, TensorDtype::BF16);
    let s2 = TensorSketch::compute(&ablit, TensorDtype::BF16);
    assert!(
        s1.similarity(s2) > 0.90,
        "Expected sketch similarity > 0.90, got {}",
        s1.similarity(s2)
    );

    // Abliterated delta should shrink much more than standalone (> 55% savings on modified tensor!)
    let d_enc = compress_best(&ablit, Some(&base), TensorDtype::BF16, CompressionMode::Balanced).unwrap();
    assert!(d_enc.codec.is_delta());
    let d_ratio = d_enc.payload.len() as f64 / ablit.len() as f64;
    assert!(
        d_ratio < 0.45,
        "Expected BF16 abliterated delta >= 55% savings, got {:.1}%",
        (1.0 - d_ratio) * 100.0
    );
    assert_eq!(
        decompress_chunk(d_enc.codec, &d_enc.payload, ablit.len(), Some(&base)).unwrap(),
        ablit
    );
}

fn write_safetensors(path: &Path, tensors: &[(&str, &str, &[u8])]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for &(name, dtype, bytes) in tensors {
        let end = offset + bytes.len();
        header.insert(
            name.to_owned(),
            serde_json::json!({
                "dtype": dtype,
                "shape": [bytes.len() / 2],
                "data_offsets": [offset, end]
            }),
        );
        offset = end;
    }
    let hbytes = serde_json::to_vec(&header).unwrap();
    let mut f = File::create(path).unwrap();
    f.write_all(&(hbytes.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hbytes).unwrap();
    for &(_, _, bytes) in tensors {
        f.write_all(bytes).unwrap();
    }
}

fn write_gguf_q4k(path: &Path, tensors: &[(&str, &[u8])]) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes()); // 1 kv: general.alignment = 32
    let key = b"general.alignment";
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key);
    buf.extend_from_slice(&4u32.to_le_bytes()); // u32
    buf.extend_from_slice(&32u32.to_le_bytes());

    let mut rel_off = 0u64;
    for &(name, data) in tensors {
        assert_eq!(data.len() % 144, 0);
        let elems = (data.len() / 144) as u64 * 256;
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // 1D
        buf.extend_from_slice(&elems.to_le_bytes());
        buf.extend_from_slice(&12u32.to_le_bytes()); // Q4_K
        buf.extend_from_slice(&rel_off.to_le_bytes());
        let padded = (data.len() as u64).div_ceil(32) * 32;
        rel_off += padded;
    }
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    for &(_, data) in tensors {
        buf.extend_from_slice(data);
        while buf.len() % 32 != 0 {
            buf.push(0xAA); // non-zero padding to verify exact preservation!
        }
    }
    fs::write(path, buf).unwrap();
}

#[test]
fn packstore_base_abliterated_dedup_delta_safe_delete_and_cold_export() {
    let tmp = TempDir::new("packstore");
    let store = PackStore::open(tmp.0.join("store")).unwrap();

    let t_same1 = realistic_bf16(131_072, 11);
    let t_same2 = realistic_bf16(131_072, 22);
    let t_mod = realistic_bf16(131_072, 33);
    let t_mod_ablit = perturb_bf16(&t_mod, 44);

    let base_path = tmp.0.join("base.safetensors");
    let ablit_path = tmp.0.join("abliterated.safetensors");
    write_safetensors(
        &base_path,
        &[
            ("model.embed_tokens.weight", "BF16", &t_same1),
            ("model.layers.0.q_proj.weight", "BF16", &t_same2),
            ("model.layers.0.o_proj.weight", "BF16", &t_mod),
        ],
    );
    write_safetensors(
        &ablit_path,
        &[
            ("model.embed_tokens.weight", "BF16", &t_same1),
            ("model.layers.0.q_proj.weight", "BF16", &t_same2),
            ("model.layers.0.o_proj.weight", "BF16", &t_mod_ablit),
        ],
    );

    let in_base = collect_input_from_path(&base_path, Some("base-model"), Some("Base")).unwrap();
    let in_ablit =
        collect_input_from_path(&ablit_path, Some("ablit-model"), Some("Abliterated")).unwrap();

    // Fast estimate should recognize the batch relationship
    let est = store
        .estimate_models(&[in_base.clone(), in_ablit.clone()], CompressionMode::Balanced)
        .unwrap();
    assert!(est.total_savings_pct > 45.0, "est = {est:?}");

    let s1 = store
        .archive_model(&in_base, CompressionMode::Balanced, None, |_| {})
        .unwrap();
    let s2 = store
        .archive_model(&in_ablit, CompressionMode::Balanced, None, |_| {})
        .unwrap();
    assert!(s1.verified_sha256 && s2.verified_sha256);
    assert!(s2.deduped_bytes > 0, "Expected exact deduped tensors");
    assert!(s2.delta_chunks > 0, "Expected delta chunks on modified tensor");
    assert!(s2.base_models.contains(&"base-model".to_string()));

    let summary = store.summary().unwrap();
    assert_eq!(summary.model_count, 2);
    assert!(
        summary.savings_pct > 55.0,
        "Expected combined pair savings > 55%, got {:.1}%",
        summary.savings_pct
    );

    // Export abliterated model (which has shared/delta deps on base!) to standalone cold .llma
    let cold_path = tmp.0.join("ablit.llma");
    store.export_cold_archive("ablit-model", &cold_path).unwrap();

    // Delete Base model -> shared blobs MUST remain alive so Abliterated restores bit-exact!
    let preview = store.delete_preview("base-model").unwrap();
    assert!(preview.kept_shared_bytes > 0);
    assert_eq!(preview.shared_with_models, vec!["ablit-model".to_string()]);
    store.delete_model("base-model").unwrap();

    let restore_dir = tmp.0.join("restored");
    store
        .restore_model("ablit-model", &restore_dir, false, None, |_| {})
        .unwrap();
    assert_eq!(
        fs::read(restore_dir.join("abliterated.safetensors")).unwrap(),
        fs::read(&ablit_path).unwrap()
    );

    // Refuses silent overwrite when restoring again without overwrite=true
    assert!(store
        .restore_model("ablit-model", &restore_dir, false, None, |_| {})
        .is_err());

    // Delete Abliterated -> ALL packfiles & blobs should be reclaimed!
    store.delete_model("ablit-model").unwrap();
    let empty_summary = store.summary().unwrap();
    assert_eq!(empty_summary.model_count, 0);
    assert_eq!(empty_summary.live_blob_count, 0);
    assert_eq!(empty_summary.total_physical_bytes, 0);
    let remaining_packs: Vec<_> = fs::read_dir(tmp.0.join("store").join("packs"))
        .unwrap()
        .flatten()
        .collect();
    assert!(
        remaining_packs.is_empty(),
        "Expected all .llmp packfiles deleted after removing all models, found {:?}",
        remaining_packs
    );

    // Re-import the cold .llma archive into the empty store -> should restore bit-exact!
    store.import_cold_archive(&cold_path).unwrap();
    let restore_dir2 = tmp.0.join("restored2");
    store
        .restore_model("ablit-model", &restore_dir2, false, None, |_| {})
        .unwrap();
    assert_eq!(
        fs::read(restore_dir2.join("abliterated.safetensors")).unwrap(),
        fs::read(&ablit_path).unwrap()
    );

    // Tamper 1 byte in cold archive -> BLAKE3 trailer MUST reject it
    let mut tampered = fs::read(&cold_path).unwrap();
    tampered[20] ^= 0x01;
    let tampered_path = tmp.0.join("tampered.llma");
    fs::write(&tampered_path, tampered).unwrap();
    assert!(store.import_cold_archive(&tampered_path).is_err());
}

#[test]
fn gguf_q4k_pair_preserves_exact_padding_and_detects_bitflip_corruption() {
    let tmp = TempDir::new("gguf-safety");
    let store = PackStore::open(tmp.0.join("store")).unwrap();

    let t1 = pseudo_bytes(144 * 64, 701);
    let t2 = pseudo_bytes(144 * 64, 702);
    let mut t2_ablit = t2.clone();
    for i in (16..t2_ablit.len()).step_by(23) {
        t2_ablit[i] = t2_ablit[i].wrapping_add(1);
    }

    let g1 = tmp.0.join("qwen-base.Q4_K_M.gguf");
    let g2 = tmp.0.join("qwen-ablit.Q4_K_M.gguf");
    write_gguf_q4k(&g1, &[("blk.0.attn_q.weight", &t1), ("blk.0.ffn_down.weight", &t2)]);
    write_gguf_q4k(&g2, &[("blk.0.attn_q.weight", &t1), ("blk.0.ffn_down.weight", &t2_ablit)]);

    let in1 = collect_input_from_path(&g1, Some("q4-base"), Some("Q4 Base")).unwrap();
    let in2 = collect_input_from_path(&g2, Some("q4-ablit"), Some("Q4 Ablit")).unwrap();

    store
        .archive_model(&in1, CompressionMode::Balanced, None, |_| {})
        .unwrap();
    let s2 = store
        .archive_model(&in2, CompressionMode::Balanced, None, |_| {})
        .unwrap();
    assert!(s2.deduped_bytes > 0);
    assert!(s2.delta_chunks > 0);

    let out = tmp.0.join("out");
    store.restore_model("q4-ablit", &out, false, None, |_| {}).unwrap();
    assert_eq!(
        fs::read(out.join("qwen-ablit.Q4_K_M.gguf")).unwrap(),
        fs::read(&g2).unwrap()
    );

    // Inject a 1-bit flip into a stored packfile -> verify and restore MUST fail cleanly
    let packs_root = tmp.0.join("store").join("packs");
    let mut flipped = false;
    for f in fs::read_dir(&packs_root).unwrap() {
        let p = f.unwrap().path();
        if p.extension().and_then(|e| e.to_str()) == Some("llmp") {
            let mut data = fs::read(&p).unwrap();
            let last = data.len() - 1;
            data[last] ^= 0x01;
            fs::write(&p, data).unwrap();
            flipped = true;
            break;
        }
    }
    assert!(flipped, "Expected at least one .llmp packfile in store/packs");
    let v1 = store.verify_model("q4-base", None, |_, _| {});
    let v2 = store.verify_model("q4-ablit", None, |_, _| {});
    assert!(v1.is_err() || v2.is_err(), "Bit-flip corruption MUST be detected!");
}

#[test]
fn security_rejects_path_traversal_reserved_names_and_chunk_bombs() {
    for bad in [
        "../escape.gguf",
        "a/../../b.gguf",
        "/abs/path.gguf",
        "C:\\evil.gguf",
        "model.gguf:ads",
        "NUL.safetensors",
        "CON",
        "COM1.gguf",
        "trailing.",
        "trailing ",
        " leading",
    ] {
        assert!(sanitize_rel_path(bad).is_err(), "Should reject {bad:?}");
    }
    assert_eq!(
        sanitize_rel_path("subdir\\model-00001-of-00002.safetensors").unwrap(),
        "subdir/model-00001-of-00002.safetensors"
    );

    // Chunk bomb: declared uncompressed_len > MAX_CHUNK_BYTES must fail on header decode before any alloc
    let bomb = ChunkHeader {
        codec: CodecId::Zstd,
        has_base: false,
        uncompressed_len: (MAX_CHUNK_BYTES as u32) + 1,
        payload_len: 100,
        raw_blake3: [0; 32],
        base_blake3: [0; 32],
    };
    let raw = bomb.encode();
    assert_eq!(raw.len(), CHUNK_HEADER_LEN);
    assert!(ChunkHeader::decode(&raw).is_err());
}

#[test]
fn concurrent_store_open_and_summary_during_archive_does_not_fail() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;

    let tmp = TempDir::new("concurrent-poll");
    let store_dir = tmp.0.join("store");
    let store = PackStore::open(&store_dir).unwrap();

    let t1 = realistic_bf16(262_144, 91);
    let t2 = realistic_bf16(262_144, 92);
    let t3 = realistic_bf16(262_144, 93);
    let model_path = tmp.0.join("concurrent.safetensors");
    write_safetensors(
        &model_path,
        &[
            ("a.weight", "BF16", &t1),
            ("b.weight", "BF16", &t2),
            ("c.weight", "BF16", &t3),
        ],
    );

    let done = Arc::new(AtomicBool::new(false));
    let done_bg = Arc::clone(&done);
    let dir_bg = store_dir.clone();
    let poller = thread::spawn(move || {
        while !done_bg.load(Ordering::Relaxed) {
            let s = PackStore::open(&dir_bg).unwrap();
            let _ = s.summary().unwrap();
        }
    });

    let input = collect_input_from_path(&model_path, Some("conc-model"), Some("Concurrent")).unwrap();
    let stats = store
        .archive_model(&input, CompressionMode::Balanced, None, |_| {})
        .unwrap();
    done.store(true, Ordering::Relaxed);
    poller.join().unwrap();

    assert!(stats.verified_sha256);
    assert_eq!(store.summary().unwrap().model_count, 1);
}

#[test]
fn rans_reciprocal_division_is_exact_across_all_freqs_and_edge_states() {
    let test_xs: [u32; 12] = [
        0,
        1,
        2,
        32767,
        32768,
        65535,
        65536,
        1_000_000,
        123_456_789,
        1_073_741_823,
        2_147_483_646,
        2_147_483_647, // 2^31 - 1 (max possible rANS state)
    ];
    for freq in 1u16..=4095u16 {
        let (mul, shift) = crate::codecs::rans_recip(freq);
        for &x in &test_xs {
            let approx = ((u64::from(x) * mul) >> shift) as u32;
            let exact = x / u32::from(freq);
            assert_eq!(approx, exact, "Mismatch for x={x}, freq={freq}");
        }
        // Also test near multiples of freq near the upper bound
        let f = u32::from(freq);
        let top_mult = (2_147_483_647 / f) * f;
        for delta in [0u32, 1, f.saturating_sub(1)] {
            let x = top_mult.saturating_sub(delta);
            let approx = ((u64::from(x) * mul) >> shift) as u32;
            assert_eq!(approx, x / f, "Boundary mismatch for x={x}, freq={freq}");
        }
    }
}

#[test]
fn packfile_compaction_reclaims_dead_blobs_while_preserving_shared_model() {
    let tmp = TempDir::new("pack-compact");
    let store = PackStore::open(tmp.0.join("store")).unwrap();

    // Model A has 3 large unique tensors + 1 shared tensor; Model B shares only the 1 shared tensor.
    let shared = realistic_bf16(65_536, 500);
    let uniq1 = realistic_bf16(131_072, 501);
    let uniq2 = realistic_bf16(131_072, 502);
    let uniq3 = realistic_bf16(131_072, 503);
    let b_only = realistic_bf16(65_536, 504);

    let p_a = tmp.0.join("model-a.safetensors");
    let p_b = tmp.0.join("model-b.safetensors");
    write_safetensors(
        &p_a,
        &[
            ("shared.weight", "BF16", &shared),
            ("u1.weight", "BF16", &uniq1),
            ("u2.weight", "BF16", &uniq2),
            ("u3.weight", "BF16", &uniq3),
        ],
    );
    write_safetensors(
        &p_b,
        &[
            ("shared.weight", "BF16", &shared),
            ("b.weight", "BF16", &b_only),
        ],
    );

    let in_a = collect_input_from_path(&p_a, Some("model-a"), Some("Model A")).unwrap();
    let in_b = collect_input_from_path(&p_b, Some("model-b"), Some("Model B")).unwrap();
    store
        .archive_model(&in_a, CompressionMode::Fast, None, |_| {})
        .unwrap();
    store
        .archive_model(&in_b, CompressionMode::Fast, None, |_| {})
        .unwrap();

    let packs_dir = tmp.0.join("store").join("packs");
    let bytes_before: u64 = fs::read_dir(&packs_dir)
        .unwrap()
        .flatten()
        .map(|e| e.metadata().unwrap().len())
        .sum();

    // Delete Model A -> >75% of Model A's packfile is now dead -> GC MUST compact it!
    let reclaimed = store.delete_model("model-a").unwrap();
    assert!(reclaimed > 200_000, "Expected packfile compaction to reclaim dead bytes, got {reclaimed}");

    let bytes_after: u64 = fs::read_dir(&packs_dir)
        .unwrap()
        .flatten()
        .map(|e| e.metadata().unwrap().len())
        .sum();
    assert!(
        bytes_after < bytes_before / 2,
        "Expected compacted pack size ({bytes_after}) < half of before ({bytes_before})"
    );

    // Model B MUST still verify & restore 100% bit-exact after compaction!
    store.verify_model("model-b", None, |_, _| {}).unwrap();
    let out = tmp.0.join("restored-b");
    store
        .restore_model("model-b", &out, false, None, |_| {})
        .unwrap();
    assert_eq!(fs::read(out.join("model-b.safetensors")).unwrap(), fs::read(&p_b).unwrap());
}

#[test]
fn gguf_recipe_extractor_collapses_layer_overrides_compactly() {
    let mut tensors = vec![
        ("token_embd.weight".to_owned(), 8u32),          // q8_0
        ("per_layer_token_embd.weight".to_owned(), 20),  // iq4_nl
        ("output_norm.weight".to_owned(), 0),            // f32 (skipped)
    ];
    for layer in 0..40u32 {
        tensors.push((format!("blk.{layer}.attn_q.weight"), 8)); // all q8_0 -> 1 rule
        let exp_type = if layer < 3 || layer == 39 { 14 } else { 12 }; // 4 layers q6_k, 36 layers q4_k -> 2 rules
        tensors.push((format!("blk.{layer}.ffn_down_exps.weight"), exp_type));
        tensors.push((format!("blk.{layer}.attn_norm.weight"), 0)); // f32 -> skipped
    }
    let recipe = crate::recipe::build_recipe_from_tensors(
        "UD-Q4_K_XL",
        Some("unsloth/Test-GGUF".into()),
        &tensors,
        Some("imatrix.gguf".into()),
    );
    assert_eq!(recipe.base_type, "Q4_K_M");
    assert!(recipe.from_unsloth_header);
    // 123 tensors collapsed into just 5 compact regex rules!
    assert_eq!(recipe.tensor_types.len(), 5, "rules = {:?}", recipe.tensor_types);
    assert!(recipe
        .tensor_types
        .iter()
        .any(|(re, ty)| re == r"^blk\.\d+\.attn_q\.weight$" && ty == "q8_0"));
    assert!(recipe
        .tensor_types
        .iter()
        .any(|(re, ty)| re == r"^blk\.(?:0|1|2|39)\.ffn_down_exps\.weight$" && ty == "q6_k"));
    assert!(recipe
        .tensor_types
        .iter()
        .any(|(re, ty)| re == r"^per_layer_token_embd\.weight$" && ty == "iq4_nl"));
}

#[test]
fn pack_index_missing_and_corrupt_fail_closed_preserving_packfiles() {
    let tmp = TempDir::new("pack-index-fail-closed");
    let store_dir = tmp.0.join("store");
    let store = PackStore::open(&store_dir).unwrap();

    // 1. Corrupt pack_index.json must fail closed even on an empty store
    let index_path = store_dir.join("pack_index.json");
    fs::write(&index_path, b"{not valid json").unwrap();
    assert!(store.summary().is_err());
    assert!(store.gc().is_err());
    fs::remove_file(&index_path).unwrap();

    // 2. Archive a real model so packs/*.llmp and a committed manifest exist
    let t1 = realistic_bf16(65_536, 71);
    let model_path = tmp.0.join("model.safetensors");
    write_safetensors(&model_path, &[("w.weight", "BF16", &t1)]);
    let input = collect_input_from_path(&model_path, Some("m-fail-closed"), Some("Model")).unwrap();
    let stats = store
        .archive_model(&input, CompressionMode::Balanced, None, |_| {})
        .unwrap();
    assert!(stats.verified_sha256);

    let count_packs = || -> usize {
        fs::read_dir(store_dir.join("packs"))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("llmp"))
            .count()
    };
    let packs_before = count_packs();
    assert!(packs_before >= 1);

    // 3. Delete pack_index.json while manifest + packfiles exist: summary, gc, and restore must fail closed
    //    and gc() MUST NOT delete any .llmp packfile!
    fs::remove_file(&index_path).unwrap();
    assert!(store.summary().is_err());
    assert!(store.gc().is_err());
    assert_eq!(count_packs(), packs_before);
    assert!(store
        .restore_model("m-fail-closed", tmp.0.join("restore"), false, None, |_| {})
        .is_err());
}

#[test]
fn concurrent_archive_and_summary_stress_across_multiple_models() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;

    let tmp = TempDir::new("concurrent-stress");
    let store_dir = tmp.0.join("store");
    let store = PackStore::open(&store_dir).unwrap();

    let done = Arc::new(AtomicBool::new(false));
    let mut pollers = Vec::new();
    for _ in 0..4 {
        let done_bg = Arc::clone(&done);
        let dir_bg = store_dir.clone();
        pollers.push(thread::spawn(move || {
            let mut polls = 0u64;
            while !done_bg.load(Ordering::Relaxed) {
                let s = PackStore::open(&dir_bg).unwrap();
                let summary = s.summary().unwrap();
                assert!(summary.model_count <= 4);
                polls += 1;
            }
            polls
        }));
    }

    for i in 0..4u64 {
        let t1 = realistic_bf16(65_536, 100 + i * 2);
        let t2 = realistic_bf16(65_536, 101 + i * 2);
        let p = tmp.0.join(format!("m{i}.safetensors"));
        write_safetensors(&p, &[("a.weight", "BF16", &t1), ("b.weight", "BF16", &t2)]);
        let input =
            collect_input_from_path(&p, Some(&format!("stress-{i}")), Some(&format!("Stress {i}")))
                .unwrap();
        let stats = store
            .archive_model(&input, CompressionMode::Balanced, None, |_| {})
            .unwrap();
        assert!(stats.verified_sha256);
    }

    done.store(true, Ordering::Relaxed);
    let total_polls: u64 = pollers.into_iter().map(|h| h.join().unwrap()).sum();
    assert!(total_polls > 0);
    assert_eq!(store.summary().unwrap().model_count, 4);
}

#[test]
fn cancelled_archive_during_pipeline_does_not_deadlock_on_gc() {
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    let tmp = TempDir::new("cancel-no-deadlock");
    let store_dir = tmp.0.join("store");
    let store = PackStore::open(&store_dir).unwrap();

    let t1 = realistic_bf16(65_536, 201);
    let p = tmp.0.join("cancel.safetensors");
    write_safetensors(&p, &[("a.weight", "BF16", &t1)]);
    let input = collect_input_from_path(&p, Some("cancel-m"), Some("Cancel")).unwrap();

    // Pre-set cancel flag so pipeline aborts immediately and triggers gc_unlocked()
    let cancel = Arc::new(AtomicBool::new(true));
    let res = store.archive_model(&input, CompressionMode::Balanced, Some(&cancel), |_| {});
    assert!(res.is_err());
    // Store lock must be released and store remains healthy
    assert_eq!(store.summary().unwrap().model_count, 0);
    assert!(store.gc().is_ok());
}
