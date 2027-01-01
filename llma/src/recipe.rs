use crate::format::validate_path_component;
use crate::parsers::parse_gguf_header_tensors;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

const MAX_RECIPE_FILE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_TENSOR_TYPE_RULES: usize = 512;
const MAX_TENSOR_PATTERN_LEN: usize = 512;

pub fn is_valid_base_type(s: &str) -> bool {
    matches!(
        s.to_ascii_uppercase().as_str(),
        "F32"
            | "F16"
            | "BF16"
            | "Q4_0"
            | "Q4_1"
            | "Q5_0"
            | "Q5_1"
            | "Q8_0"
            | "Q2_K"
            | "Q2_K_S"
            | "Q3_K"
            | "Q3_K_S"
            | "Q3_K_M"
            | "Q3_K_L"
            | "Q4_K"
            | "Q4_K_S"
            | "Q4_K_M"
            | "Q5_K"
            | "Q5_K_S"
            | "Q5_K_M"
            | "Q6_K"
            | "IQ1_S"
            | "IQ1_M"
            | "IQ2_XXS"
            | "IQ2_XS"
            | "IQ2_S"
            | "IQ2_M"
            | "IQ3_XXS"
            | "IQ3_XS"
            | "IQ3_S"
            | "IQ3_M"
            | "IQ4_XS"
            | "IQ4_NL"
            | "TQ1_0"
            | "TQ2_0"
            | "MXFP4"
    )
}

pub fn is_valid_tensor_type(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "f32"
            | "f16"
            | "bf16"
            | "q4_0"
            | "q4_1"
            | "q5_0"
            | "q5_1"
            | "q8_0"
            | "q2_k"
            | "q3_k"
            | "q4_k"
            | "q5_k"
            | "q6_k"
            | "iq2_xxs"
            | "iq2_xs"
            | "iq3_xxs"
            | "iq1_s"
            | "iq4_nl"
            | "iq3_s"
            | "iq2_s"
            | "iq4_xs"
            | "iq1_m"
            | "tq1_0"
            | "tq2_0"
            | "mxfp4"
    )
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct QuantRecipe {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_repo: Option<String>,
    pub base_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imatrix_file: Option<String>,
    /// Compact `llama-quantize --tensor-type <regex>=<ggml_type>` overrides.
    #[serde(default)]
    pub tensor_types: Vec<(String, String)>,
    #[serde(default)]
    pub from_unsloth_header: bool,
    #[serde(default)]
    pub tensor_count: usize,
}

impl QuantRecipe {
    /// Validate all fields before saving, loading, or passing to `llama-quantize`.
    pub fn validate(&self) -> io::Result<()> {
        if self.name.trim().is_empty()
            || self.name.len() > 128
            || self.name.chars().any(|c| c.is_control())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid recipe name",
            ));
        }
        if !is_valid_base_type(&self.base_type) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported quantization base type: {}", self.base_type),
            ));
        }
        if let Some(ref imatrix) = self.imatrix_file {
            validate_path_component(imatrix)?;
        }
        if self.tensor_types.len() > MAX_TENSOR_TYPE_RULES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Too many tensor-type override rules in recipe",
            ));
        }
        for (pattern, gtype) in &self.tensor_types {
            if pattern.is_empty()
                || pattern.len() > MAX_TENSOR_PATTERN_LEN
                || pattern.starts_with('-')
                || pattern.contains('=')
                || pattern.chars().any(|c| c.is_control())
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Invalid tensor-type regex pattern in recipe",
                ));
            }
            if !is_valid_tensor_type(gtype) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Unsupported tensor quantization type: {gtype}"),
                ));
            }
        }
        Ok(())
    }
}

/// Map official `ggml_type` u32 ID to the exact string accepted by `llama-quantize --tensor-type`.
pub fn ggml_type_to_cli_name(t: u32) -> Option<&'static str> {
    match t {
        0 => Some("f32"),
        1 => Some("f16"),
        2 => Some("q4_0"),
        3 => Some("q4_1"),
        6 => Some("q5_0"),
        7 => Some("q5_1"),
        8 => Some("q8_0"),
        10 => Some("q2_k"),
        11 => Some("q3_k"),
        12 => Some("q4_k"),
        13 => Some("q5_k"),
        14 => Some("q6_k"),
        16 => Some("iq2_xxs"),
        17 => Some("iq2_xs"),
        18 => Some("iq3_xxs"),
        19 => Some("iq1_s"),
        20 => Some("iq4_nl"),
        21 => Some("iq3_s"),
        22 => Some("iq2_s"),
        23 => Some("iq4_xs"),
        29 => Some("iq1_m"),
        30 => Some("bf16"),
        34 => Some("tq1_0"),
        35 => Some("tq2_0"),
        39 => Some("mxfp4"),
        _ => None,
    }
}

/// Standard built-in offline presets (always available even with zero Hugging Face recipes cached).
pub fn builtin_presets() -> Vec<QuantRecipe> {
    let presets = [
        ("Q4_K_M", "Q4_K_M"),
        ("Q5_K_M", "Q5_K_M"),
        ("Q6_K", "Q6_K"),
        ("Q8_0", "Q8_0"),
        ("IQ4_XS", "IQ4_XS"),
        ("Q3_K_M", "Q3_K_M"),
        ("Q2_K", "Q2_K"),
    ];
    presets
        .into_iter()
        .map(|(name, base)| QuantRecipe {
            name: name.to_owned(),
            source_repo: None,
            base_type: base.to_owned(),
            imatrix_file: None,
            tensor_types: Vec::new(),
            from_unsloth_header: false,
            tensor_count: 0,
        })
        .collect()
}

fn escape_regex_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        if matches!(
            c,
            '.' | '+' | '*' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '^' | '$' | '|' | '\\'
        ) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Split `blk.<layer>.<rest>` into `Some((layer_num, rest))`.
fn split_blk_tensor(name: &str) -> Option<(u32, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (num_str, tail) = rest.split_once('.')?;
    let layer: u32 = num_str.parse().ok()?;
    Some((layer, tail))
}

/// Infer a clean `llama-quantize` base quant type string from a recipe name (e.g. `UD-Q4_K_XL` -> `Q4_K_M`).
pub fn infer_base_type(recipe_name: &str, tensors: &[(String, u32)]) -> String {
    let up = recipe_name.to_ascii_uppercase();
    for candidate in [
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "IQ3_XS", "IQ3_S",
        "IQ3_M", "IQ4_XS", "IQ4_NL", "Q2_K_S", "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_K_S",
        "Q4_K_M", "Q4_0", "Q4_1", "Q5_K_S", "Q5_K_M", "Q5_0", "Q5_1", "Q6_K", "Q8_0", "MXFP4",
    ] {
        if up.contains(candidate) {
            return candidate.to_owned();
        }
    }
    // Map Unsloth `*_XL` names cleanly to their base K-quant
    if up.contains("Q4_K") {
        return "Q4_K_M".into();
    }
    if up.contains("Q5_K") {
        return "Q5_K_M".into();
    }
    if up.contains("Q3_K") {
        return "Q3_K_M".into();
    }
    if up.contains("Q2_K") {
        return "Q2_K".into();
    }
    // Fallback: most frequent non-F32 ggml_type
    let mut counts: HashMap<u32, usize> = HashMap::new();
    for (_, t) in tensors {
        if *t != 0 {
            *counts.entry(*t).or_default() += 1;
        }
    }
    counts
        .into_iter()
        .max_by_key(|(_, c)| *c)
        .and_then(|(t, _)| ggml_type_to_cli_name(t))
        .map(|s| s.to_ascii_uppercase())
        .unwrap_or_else(|| "Q4_K_M".into())
}

/// Build a compact, exact `QuantRecipe` from one or more GGUF shard headers (e.g. fetched via 2 MiB HTTP Range).
pub fn build_recipe_from_headers(
    name: &str,
    source_repo: Option<String>,
    header_slices: &[&[u8]],
    imatrix_file: Option<String>,
) -> io::Result<QuantRecipe> {
    let mut all_tensors: Vec<(String, u32)> = Vec::new();
    for slice in header_slices {
        all_tensors.extend(parse_gguf_header_tensors(slice)?);
    }
    if all_tensors.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "No tensors found in GGUF header(s)",
        ));
    }
    Ok(build_recipe_from_tensors(
        name,
        source_repo,
        &all_tensors,
        imatrix_file,
    ))
}

/// Build a compact, exact `QuantRecipe` from a parsed `(tensor_name, ggml_type)` list.
/// Collapses layer-indexed tensors (`blk.<N>.<suffix>`) into compact regexes so the resulting
/// `llama-quantize` command line stays well under Windows' 32 KB limit.
pub fn build_recipe_from_tensors(
    name: &str,
    source_repo: Option<String>,
    tensors: &[(String, u32)],
    imatrix_file: Option<String>,
) -> QuantRecipe {
    let base_type = infer_base_type(name, tensors);

    // Group `blk.<layer>.<suffix>` by `(suffix -> (ggml_type_cli -> Vec<layer>))`
    let mut blk_groups: BTreeMap<String, BTreeMap<&'static str, Vec<u32>>> = BTreeMap::new();
    let mut blk_total_layers: HashMap<String, usize> = HashMap::new();
    let mut non_blk: BTreeMap<String, &'static str> = BTreeMap::new();

    for (tname, gtype) in tensors {
        // F32 norms/biases are always preserved automatically by llama-quantize
        if *gtype == 0 {
            continue;
        }
        let Some(cli_type) = ggml_type_to_cli_name(*gtype) else {
            continue;
        };
        if let Some((layer, tail)) = split_blk_tensor(tname) {
            *blk_total_layers.entry(tail.to_owned()).or_default() += 1;
            blk_groups
                .entry(tail.to_owned())
                .or_default()
                .entry(cli_type)
                .or_default()
                .push(layer);
        } else {
            non_blk.insert(tname.clone(), cli_type);
        }
    }

    let mut rules: Vec<(String, String)> = Vec::new();

    // Non-layer tensors (e.g. token_embd.weight, output.weight, per_layer_token_embd.weight)
    for (tname, cli_type) in non_blk {
        rules.push((format!("^{}$", escape_regex_literal(&tname)), cli_type.to_owned()));
    }

    // Layer-indexed tensors collapsed by suffix
    for (tail, type_map) in blk_groups {
        let escaped_tail = escape_regex_literal(&tail);
        if type_map.len() == 1 {
            // Every layer with this suffix has the exact same quant type -> 1 tiny rule!
            let (&cli_type, _) = type_map.iter().next().unwrap();
            rules.push((
                format!(r"^blk\.\d+\.{escaped_tail}$"),
                cli_type.to_owned(),
            ));
        } else {
            // Multiple types across layers: emit 1 general fallback for the majority type
            // + explicit layer-list regexes for the minority overrides!
            let mut entries: Vec<(&'static str, Vec<u32>)> = type_map.into_iter().collect();
            entries.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(b.0)));

            // Emit explicit overrides FIRST (llama-quantize evaluates --tensor-type in order, first match wins!)
            // Split long layer-list patterns so every rule stays safely under MAX_TENSOR_PATTERN_LEN.
            let prefix_len = r"^blk\.(?:".len();
            let suffix_len = format!(r")\.{escaped_tail}$").len();
            let max_alt_len = MAX_TENSOR_PATTERN_LEN
                .saturating_sub(prefix_len + suffix_len + 16)
                .max(32);
            for (cli_type, mut layers) in entries.iter().skip(1).cloned() {
                layers.sort_unstable();
                layers.dedup();
                let mut chunk = String::new();
                for l in layers {
                    let s = l.to_string();
                    if !chunk.is_empty() && chunk.len() + 1 + s.len() > max_alt_len {
                        rules.push((
                            format!(r"^blk\.(?:{chunk})\.{escaped_tail}$"),
                            cli_type.to_owned(),
                        ));
                        chunk.clear();
                    }
                    if !chunk.is_empty() {
                        chunk.push('|');
                    }
                    chunk.push_str(&s);
                }
                if !chunk.is_empty() {
                    rules.push((
                        format!(r"^blk\.(?:{chunk})\.{escaped_tail}$"),
                        cli_type.to_owned(),
                    ));
                }
            }
            // Majority type catches remaining layers of this suffix
            let (maj_type, _) = &entries[0];
            rules.push((
                format!(r"^blk\.\d+\.{escaped_tail}$"),
                (*maj_type).to_owned(),
            ));
        }
    }

    QuantRecipe {
        name: name.to_owned(),
        source_repo,
        base_type,
        imatrix_file,
        tensor_types: rules,
        from_unsloth_header: true,
        tensor_count: tensors.len(),
    }
}

/// Directory for cached recipes + `imatrix.gguf` inside a Pack Store (keyed by sanitized repo/model key).
pub fn recipes_dir(store_root: &Path, key: &str) -> io::Result<PathBuf> {
    validate_path_component(key)?;
    Ok(store_root.join("recipes").join(key))
}

pub fn save_recipe(store_root: &Path, key: &str, recipe: &QuantRecipe) -> io::Result<PathBuf> {
    recipe.validate()?;
    let dir = recipes_dir(store_root, key)?;
    fs::create_dir_all(&dir)?;
    let safe_name: String = recipe
        .name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    validate_path_component(&safe_name)?;
    let path = dir.join(format!("{safe_name}.json"));
    let data = serde_json::to_vec_pretty(recipe)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if data.len() as u64 > MAX_RECIPE_FILE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Serialized recipe exceeds maximum allowed size",
        ));
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp = dir.join(format!("{safe_name}.json.{}-{stamp}.tmp", std::process::id()));
    {
        use std::io::Write;
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        f.write_all(&data)?;
        f.sync_all()?;
    }
    if let Err(e) = fs::rename(&tmp, &path) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(path)
}

pub fn load_recipes(store_root: &Path, key: &str) -> Vec<QuantRecipe> {
    let Ok(dir) = recipes_dir(store_root, key) else {
        return Vec::new();
    };
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(file) = File::open(&p) else {
            continue;
        };
        let mut bytes = Vec::new();
        if file
            .take(MAX_RECIPE_FILE_BYTES + 1)
            .read_to_end(&mut bytes)
            .is_err()
            || bytes.len() as u64 > MAX_RECIPE_FILE_BYTES
        {
            continue;
        }
        if let Ok(r) = serde_json::from_slice::<QuantRecipe>(&bytes) {
            if r.validate().is_ok() {
                out.push(r);
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}
