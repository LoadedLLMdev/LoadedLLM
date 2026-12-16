use crate::{
    metadata::{self, MODEL_FIELDS_LIMIT, TEXT_LIMIT},
    model::{json_string, valid_repo, Facts},
    secure_fs::{file_id, Directory, FileAccess, FileId},
};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    ffi::OsStr,
    fs::File,
    io::{self, BufReader, Read},
    os::windows::fs::MetadataExt,
};

const HEADER_LIMIT: u64 = 32 * 1024 * 1024;
type Fields = BTreeMap<String, Value>;

fn keep(fields: &mut Fields, budget: &mut usize, key: String, value: Value) {
    if key.len() > 512 || value.is_null() || fields.len() >= 512 {
        return;
    }
    if let Ok(bytes) = metadata::encode(&(&key, &value), *budget) {
        *budget -= bytes.len();
        fields.insert(key, value);
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

struct Header {
    file: BufReader<File>,
    pos: u64,
    end: u64,
    big: bool,
}

impl Header {
    fn open(file: File) -> io::Result<Self> {
        let end = file.metadata()?.len();
        Ok(Self {
            file: BufReader::with_capacity(64 * 1024, file),
            pos: 0,
            end,
            big: false,
        })
    }

    fn advance(&mut self, count: u64) -> io::Result<()> {
        self.pos = self
            .pos
            .checked_add(count)
            .filter(|&end| end <= self.end)
            .ok_or_else(|| invalid("Truncated or oversized model header"))?;
        Ok(())
    }

    fn read<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        self.advance(N as u64)?;
        let mut bytes = [0; N];
        self.file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn bytes(&mut self, count: u64, cap: u64) -> io::Result<Vec<u8>> {
        if count > cap {
            return Err(invalid("Model metadata field exceeds its size limit"));
        }
        self.advance(count)?;
        let mut bytes = vec![0; count as usize];
        self.file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn skip(&mut self, count: u64) -> io::Result<()> {
        self.advance(count)?;
        self.file
            .seek_relative(i64::try_from(count).map_err(|_| invalid("Invalid field length"))?)
    }

    fn number<const N: usize>(&mut self) -> io::Result<u64> {
        let mut value = [0; 8];
        let mut bytes = self.read::<N>()?;
        if self.big {
            bytes.reverse();
        }
        value[..N].copy_from_slice(&bytes);
        Ok(u64::from_le_bytes(value))
    }

    fn text(&mut self, count: u64) -> io::Result<String> {
        self.bytes(count, TEXT_LIMIT)
            .map(|x| String::from_utf8_lossy(&x).into_owned())
    }

    fn gguf_string(&mut self) -> io::Result<String> {
        let count = self.number::<8>()?;
        self.text(count)
    }

    fn varint(&mut self) -> io::Result<u64> {
        let mut value = 0;
        for shift in (0..=63).step_by(7) {
            let [byte] = self.read::<1>()?;
            if shift == 63 && byte > 1 {
                break;
            }
            value |= u64::from(byte & 0x7f) << shift;
            if byte < 128 {
                return Ok(value);
            }
        }
        Err(invalid("Invalid ONNX protobuf integer"))
    }

    fn skip_wire(&mut self, wire: u64) -> io::Result<()> {
        match wire {
            0 => {
                self.varint()?;
                Ok(())
            }
            1 => self.skip(8),
            2 => {
                let size = self.varint()?;
                self.skip(size)
            }
            5 => self.skip(4),
            _ => Err(invalid("Unsupported ONNX protobuf field")),
        }
    }
}

fn gguf_width(kind: u64) -> Option<u64> {
    match kind {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn gguf_value(header: &mut Header, kind: u64, keep: bool) -> io::Result<Value> {
    let value = match kind {
        0 => Value::from(header.number::<1>()?),
        1 => Value::from(header.number::<1>()? as i8),
        2 => Value::from(header.number::<2>()?),
        3 => Value::from(header.number::<2>()? as i16),
        4 => Value::from(header.number::<4>()?),
        5 => Value::from(header.number::<4>()? as i32),
        6 => Value::from(f32::from_bits(header.number::<4>()? as u32)),
        7 => Value::from(header.number::<1>()? != 0),
        8 => {
            let size = header.number::<8>()?;
            if keep && size <= TEXT_LIMIT {
                Value::from(header.text(size)?)
            } else {
                header.skip(size)?;
                Value::Null
            }
        }
        9 => {
            let item_type = header.number::<4>()?;
            let count = header.number::<8>()?;
            if count > 4_000_000 || item_type == 9 {
                return Err(invalid("Unsupported GGUF metadata array"));
            }
            if keep && count <= 32 && (item_type != 8 || count <= 8) {
                return (0..count)
                    .map(|_| gguf_value(header, item_type, true))
                    .collect();
            }
            if let Some(width) = gguf_width(item_type) {
                header.skip(width * count)?;
            } else if item_type == 8 {
                for _ in 0..count {
                    let size = header.number::<8>()?;
                    header.skip(size)?;
                }
            } else {
                return Err(invalid("Unknown GGUF array field type"));
            }
            Value::Null
        }
        10 => Value::from(header.number::<8>()?),
        11 => Value::from(header.number::<8>()? as i64),
        12 => Value::from(f64::from_bits(header.number::<8>()?)),
        _ => return Err(invalid("Unknown GGUF metadata field type")),
    };
    Ok(value)
}

fn gguf(header: &mut Header) -> io::Result<(Fields, Option<u64>)> {
    match &header.read::<4>()? {
        b"GGUF" | b"FUGG" => {}
        _ => return Err(invalid("The file has no GGUF header")),
    }
    let version = header.number::<4>()? as u32;
    header.big = matches!(version.swap_bytes(), 2 | 3);
    let version = if header.big {
        version.swap_bytes()
    } else {
        version
    };
    if !matches!(version, 2 | 3) {
        return Err(invalid("Unsupported GGUF version"));
    }
    header.end = header.end.min(HEADER_LIMIT);
    let tensors = header.number::<8>()?;
    let count = header.number::<8>()?;
    if count > 100_000 || tensors > 250_000 {
        return Err(invalid("Too many GGUF header records"));
    }
    let mut fields = Fields::from([("gguf.version".into(), Value::from(version))]);
    let mut budget = MODEL_FIELDS_LIMIT;
    for _ in 0..count {
        let key = header.gguf_string()?;
        let kind = header.number::<4>()?;
        let retain = !key.starts_with("tokenizer.")
            || matches!(key.as_str(), "tokenizer.ggml.model" | "tokenizer.ggml.pre");
        let value = gguf_value(header, kind, retain && budget > 0 && fields.len() < 512)?;
        if retain {
            keep(&mut fields, &mut budget, key, value);
        }
    }
    let mut elements = Some(0u64);
    for _ in 0..tensors {
        let name_length = header.number::<8>()?;
        header.skip(name_length)?;
        let dims = header.number::<4>()?;
        if dims > 8 {
            return Err(invalid("Invalid GGUF tensor dimensions"));
        }
        let mut product = Some(1u64);
        for _ in 0..dims {
            let dimension = header.number::<8>()?;
            product = product.and_then(|n| n.checked_mul(dimension));
        }
        elements = elements.zip(product).and_then(|(n, p)| n.checked_add(p));
        header.skip(12)?; // ggml type and aligned data offset
    }
    Ok((fields, elements.filter(|&n| n > 0)))
}

fn safetensors(header: &mut Header) -> io::Result<(Fields, Option<u64>)> {
    let length = header.number::<8>()?;
    let raw = header.bytes(length, HEADER_LIMIT)?;
    let value: Value = metadata::parse(&raw, HEADER_LIMIT as usize)?;
    let fields = value
        .as_object()
        .ok_or_else(|| invalid("Invalid SafeTensors header"))?;
    let data_size = header.end - header.pos;
    let mut elements = Some(0u64);
    let mut dtypes = std::collections::BTreeSet::new();
    for (name, tensor) in fields {
        if name == "__metadata__" {
            continue;
        }
        let shape = tensor["shape"]
            .as_array()
            .filter(|shape| shape.len() <= 32)
            .ok_or_else(|| invalid("Invalid SafeTensors shape"))?;
        let offsets = tensor["data_offsets"]
            .as_array()
            .filter(|o| o.len() == 2)
            .and_then(|o| o[0].as_u64().zip(o[1].as_u64()))
            .filter(|&(start, end)| start <= end && end <= data_size);
        if offsets.is_none() {
            return Err(invalid("SafeTensors data offsets exceed the file"));
        }
        if let Some(dtype) = tensor["dtype"]
            .as_str()
            .filter(|dtype| dtype.len() <= 24 && dtypes.len() < 32)
        {
            dtypes.insert(dtype);
        }
        let count = shape
            .iter()
            .try_fold(1u64, |acc, val| acc.checked_mul(val.as_u64()?));
        elements = elements.zip(count).and_then(|(n, p)| n.checked_add(p));
    }
    let mut metadata = Fields::new();
    let mut budget = MODEL_FIELDS_LIMIT;
    if let Some(object) = fields.get("__metadata__").and_then(Value::as_object) {
        for (key, value) in object
            .iter()
            .take(512)
            .filter(|(_, value)| value.is_string())
        {
            keep(&mut metadata, &mut budget, key.clone(), value.clone());
        }
    }
    if !dtypes.is_empty() {
        metadata.insert("safetensors.dtypes".into(), Value::from_iter(dtypes));
    }
    Ok((metadata, elements.filter(|&n| n > 0)))
}

fn onnx(header: &mut Header) -> io::Result<(Fields, Option<u64>)> {
    let mut fields = Fields::new();
    let mut has_graph = false;
    let mut count = 0;
    let mut budget = MODEL_FIELDS_LIMIT;
    let mut property_bytes = 0u64;
    while header.pos < header.end {
        count += 1;
        if count > 16_384 {
            return Err(invalid("Too many ONNX header fields"));
        }
        let token = header.varint()?;
        match (token >> 3, token & 7) {
            (1 | 5, 0) => {
                let key = if token >> 3 == 1 {
                    "onnx.ir_version"
                } else {
                    "onnx.model_version"
                };
                fields.insert(key.into(), Value::from(header.varint()?));
            }
            (2..=4 | 6, 2) => {
                let key = match token >> 3 {
                    2 => "onnx.producer_name",
                    3 => "onnx.producer_version",
                    4 => "onnx.domain",
                    _ => "description",
                };
                let len = header.varint()?;
                if len <= TEXT_LIMIT && budget > 0 {
                    keep(
                        &mut fields,
                        &mut budget,
                        key.into(),
                        Value::from(header.text(len)?),
                    );
                } else {
                    header.skip(len)?;
                }
            }
            (7, 2) => {
                has_graph = true;
                header.skip_wire(2)?; // Skip the graph and all embedded tensors in one seek.
            }
            (14, 2) => {
                let len = header.varint()?;
                if len > TEXT_LIMIT
                    || budget == 0
                    || property_bytes.saturating_add(len) > 2 * 1024 * 1024
                {
                    header.skip(len)?;
                    continue;
                }
                property_bytes += len;
                let end = header
                    .pos
                    .checked_add(len)
                    .filter(|&end| end <= header.end)
                    .ok_or_else(|| invalid("Truncated ONNX property"))?;
                let (mut key, mut value) = (None, None);
                let previous_end = std::mem::replace(&mut header.end, end);
                while header.pos < end {
                    match header.varint()? {
                        10 => {
                            let n = header.varint()?;
                            key = Some(header.text(n)?);
                        }
                        18 => {
                            let n = header.varint()?;
                            value = Some(header.text(n)?);
                        }
                        tag => header.skip_wire(tag & 7)?,
                    }
                }
                header.end = previous_end;
                if let Some((key, value)) = key.zip(value) {
                    keep(&mut fields, &mut budget, key, Value::from(value));
                }
            }
            (0, _) => return Err(invalid("Invalid ONNX protobuf field")),
            (_, wire) => header.skip_wire(wire)?,
        }
    }
    if !has_graph || !fields.contains_key("onnx.ir_version") {
        return Err(invalid("The file has no recognizable ONNX model header"));
    }
    Ok((fields, None))
}

pub fn read_sidecar(directory: &Directory) -> Option<(Value, u64, FileId)> {
    let file = directory
        .file(OsStr::new("config.json"), FileAccess::Read)
        .ok()?;
    let id = file_id(&file).ok()?;
    let stamp = file.metadata().ok()?.last_write_time();
    let mut data = Vec::new();
    file.take(TEXT_LIMIT + 1).read_to_end(&mut data).ok()?;
    Some((metadata::parse(&data, TEXT_LIMIT as usize).ok()?, stamp, id))
}

fn as_count(value: &Value) -> Option<u64> {
    value
        .as_u64()
        .or_else(|| value.as_str()?.parse().ok())
        .filter(|&n| n > 0)
}

fn quant_from_file_type(kind: u64) -> Option<&'static str> {
    match kind {
        0 => Some("F32"),
        1 => Some("F16"),
        2 => Some("Q4_0"),
        3 => Some("Q4_1"),
        7 => Some("Q8_0"),
        8 => Some("Q5_0"),
        9 => Some("Q5_1"),
        10 => Some("Q2_K"),
        11 => Some("Q3_K_S"),
        12 => Some("Q3_K_M"),
        13 => Some("Q3_K_L"),
        14 => Some("Q4_K_S"),
        15 => Some("Q4_K_M"),
        16 => Some("Q5_K_S"),
        17 => Some("Q5_K_M"),
        18 => Some("Q6_K"),
        19 => Some("IQ2_XXS"),
        20 => Some("IQ2_XS"),
        21 => Some("Q2_K_S"),
        22 => Some("IQ3_XS"),
        23 => Some("IQ3_XXS"),
        24 => Some("IQ1_S"),
        25 => Some("IQ4_NL"),
        26 => Some("IQ3_S"),
        27 => Some("IQ3_M"),
        28 => Some("IQ2_S"),
        29 => Some("IQ2_M"),
        30 => Some("IQ4_XS"),
        31 => Some("IQ1_M"),
        32 => Some("BF16"),
        36 => Some("TQ1_0"),
        37 => Some("TQ2_0"),
        38 => Some("MXFP4_MOE"),
        39 => Some("NVFP4"),
        _ => None,
    }
}

pub fn extract(
    file: File,
    format: &str,
    config: &Value,
) -> (Facts, Option<String>, Fields, Option<String>) {
    let result = Header::open(file).and_then(|mut header| match format {
        "GGUF" => gguf(&mut header),
        "SafeTensors" => safetensors(&mut header),
        "ONNX" => onnx(&mut header),
        _ => Err(invalid("Unsupported format")),
    });
    let (mut fields, elements, issue) = match result {
        Ok((fields, elements)) => (fields, elements, None),
        Err(error) => (Fields::new(), None, Some(error.to_string())),
    };
    let get = |keys: &[&str]| {
        keys.iter()
            .filter_map(|key| fields.get(*key))
            .find_map(json_string)
    };
    let number = |keys: &[&str]| {
        keys.iter()
            .filter_map(|key| fields.get(*key))
            .find_map(as_count)
    };
    let architecture = get(&[
        "general.architecture",
        "architecture",
        "model_type",
        "modelspec.architecture",
    ])
    .or_else(|| json_string(&config["model_type"]));
    let context = architecture
        .as_ref()
        .and_then(|arch| number(&[&format!("{arch}.context_length")]))
        .or_else(|| number(&["context_length", "max_position_embeddings"]))
        .or_else(|| as_count(&config["max_position_embeddings"]))
        .or_else(|| as_count(&config["text_config"]["max_position_embeddings"]));
    let repository = get(&[
        "general.repo_url",
        "repo_url",
        "huggingface_repo",
        "modelspec.source",
    ])
    .and_then(|url| valid_repo(&url).ok());
    let quantization = get(&["quantization", "quantization_method"])
        .or_else(|| {
            fields
                .get("general.file_type")
                .and_then(Value::as_u64)
                .and_then(quant_from_file_type)
                .map(str::to_owned)
        })
        .or_else(|| {
            fields
                .get("safetensors.dtypes")
                .and_then(Value::as_array)
                .filter(|values| values.len() == 1)
                .and_then(|values| json_string(&values[0]))
        })
        .or_else(|| json_string(&config["quantization_config"]["quant_method"]));
    let facts = Facts {
        name: get(&["general.name", "modelspec.title", "model_name"]),
        organization: get(&["general.organization", "organization"]),
        family: get(&["general.basename", "model_family"]),
        architecture,
        quantization,
        context,
        parameters: number(&["general.parameter_count", "parameter_count", "parameters"]),
        elements,
        license: get(&["general.license", "license", "modelspec.license"]),
        description: get(&[
            "general.description",
            "description",
            "modelspec.description",
        ]),
        inputs: get(&["input_modalities", "inputs"]),
        outputs: get(&["output_modalities", "outputs"]),
        kind: get(&["general.finetune", "model_variant"]).filter(|kind| {
            matches!(
                kind.to_ascii_lowercase().as_str(),
                "base" | "instruct" | "reasoning" | "fine-tuned" | "abliterated"
            )
        }),
        capabilities: fields
            .get("general.tags")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(json_string)
            .take(32)
            .collect(),
        ..Facts::default()
    };
    let mut extra = 4096;
    for key in [
        "model_type",
        "architectures",
        "max_position_embeddings",
        "quantization_config",
    ] {
        if let Some(value) = config.get(key) {
            keep(
                &mut fields,
                &mut extra,
                format!("config.json.{key}"),
                value.clone(),
            );
        }
    }
    (facts, repository, fields, issue)
}
