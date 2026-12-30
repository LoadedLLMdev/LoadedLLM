use crate::{
    metadata,
    model::{json_string, valid_repo, Card, Facts, Record, RemoteFile},
    scanner,
    secure_fs::FileAccess,
};
use reqwest::{
    blocking::{Client, Response},
    redirect, Url,
};
use serde::Serialize;
use serde_json::Value;
use std::{
    io::Read,
    sync::{LazyLock, RwLock},
    time::Duration,
};

const HOST: &str = "huggingface.co";
static HF_TOKEN: LazyLock<RwLock<Option<String>>> = LazyLock::new(|| RwLock::new(None));

pub fn set_token(token: Option<String>) {
    let cleaned = token
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    if let Ok(mut guard) = HF_TOKEN.write() {
        if let Some(mut old) = guard.take() {
            // Best-effort memory scrub of replaced token
            unsafe {
                let bytes = old.as_bytes_mut();
                for b in bytes.iter_mut() {
                    std::ptr::write_volatile(b, 0);
                }
            }
            std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
        }
        *guard = cleaned;
    }
}

pub fn has_token() -> bool {
    HF_TOKEN
        .read()
        .ok()
        .and_then(|g| g.as_ref().map(|t| !t.is_empty()))
        .unwrap_or(false)
}

fn current_token() -> Option<String> {
    HF_TOKEN.read().ok().and_then(|g| g.clone())
}

fn is_auth_host(url: &Url) -> bool {
    url.host_str().is_some_and(|host| {
        host.eq_ignore_ascii_case(HOST) || host.eq_ignore_ascii_case("hf.co")
    })
}

pub fn client() -> Result<Client, String> {
    Client::builder()
        .https_only(true)
        .referer(false)
        .connect_timeout(Duration::from_secs(7))
        .tcp_keepalive(Some(Duration::from_secs(30)))
        .timeout(Duration::from_secs(25))
        .user_agent(concat!("LoadedLLM/", env!("CARGO_PKG_VERSION")))
        .redirect(redirect::Policy::custom(|attempt| {
            let trusted = attempt.url().host_str().is_some_and(|host| {
                [HOST, "hf.co", "huggingfaceusercontent.com"]
                    .iter()
                    .any(|domain| {
                        host == *domain
                            || host.strip_suffix(domain).is_some_and(|s| s.ends_with('.'))
                    })
            });
            if attempt.previous().len() >= 8
                || attempt.url().scheme() != "https"
                || !trusted
                || !attempt.url().username().is_empty()
                || attempt.url().password().is_some()
                || attempt.url().port().is_some_and(|port| port != 443)
            {
                attempt.error("Blocked redirect outside the Hugging Face download hosts")
            } else {
                attempt.follow()
            }
        }))
        .build()
        .map_err(|error| error.to_string())
}

pub fn download_url(repo: &str, revision: &str, file: &str) -> Result<Url, String> {
    let repo = valid_repo(repo)?;
    validate_revision(revision)?;
    let segments: Vec<&str> = file.split('/').collect();
    if segments.is_empty()
        || segments.iter().any(|s| {
            s.is_empty()
                || *s == "."
                || *s == ".."
                || s.contains('\\')
                || s.chars().any(|c| c.is_control())
        })
    {
        return Err("Invalid repository file path.".into());
    }
    let mut url = Url::parse("https://huggingface.co/").unwrap();
    url.path_segments_mut()
        .unwrap()
        .extend(repo.split('/'))
        .extend(["resolve", revision])
        .extend(segments);
    Ok(url)
}

fn validate_revision(revision: &str) -> Result<(), String> {
    if revision.len() != 40 || !revision.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("Hugging Face did not provide a valid commit ID.".into());
    }
    Ok(())
}

pub fn response_error(response: &Response) -> String {
    match response.status().as_u16() {
        401 | 403 => "This repository or file requires permission on Hugging Face.".into(),
        404 => "Hugging Face could not find this repository or file.".into(),
        429 => "Hugging Face rate limited the request. Try again shortly.".into(),
        status => format!("Hugging Face returned HTTP {status}."),
    }
}

fn request_error(error: reqwest::Error) -> String {
    if error.is_timeout() {
        "The Hugging Face request timed out.".into()
    } else if error.is_connect() {
        "Could not connect to Hugging Face. Check your network or keep working offline.".into()
    } else {
        // Signed download URLs can include credentials. Keep URLs out of surfaced errors.
        error.without_url().to_string()
    }
}

pub fn get(
    client: &Client,
    url: Url,
    timeout: Option<Duration>,
    start: Option<u64>,
) -> Result<Response, String> {
    let auth = is_auth_host(&url).then(current_token).flatten();
    let mut request = client.get(url).header("Accept-Encoding", "identity");
    if let Some(token) = auth {
        request = request.bearer_auth(token);
    }
    if let Some(timeout) = timeout {
        request = request.timeout(timeout);
    }
    if let Some(start) = start {
        request = request.header("Range", format!("bytes={start}-"));
    }
    request.send().map_err(request_error)
}

/// Fetch an inclusive byte range `[start, end]` from Hugging Face (used for parallel multi-stream downloads).
pub fn get_range(
    client: &Client,
    url: Url,
    timeout: Option<Duration>,
    start: u64,
    end: u64,
) -> Result<Response, String> {
    let auth = is_auth_host(&url).then(current_token).flatten();
    let mut request = client
        .get(url)
        .header("Accept-Encoding", "identity")
        .header("Range", format!("bytes={start}-{end}"));
    if let Some(token) = auth {
        request = request.bearer_auth(token);
    }
    if let Some(timeout) = timeout {
        request = request.timeout(timeout);
    }
    request.send().map_err(request_error)
}

/// Fetch at most `max_bytes` from the start of a Hugging Face file using an HTTP Range request
/// (used to inspect GGUF headers without downloading multi-gigabyte weight payloads).
pub fn fetch_range_bytes(
    client: &Client,
    repo: &str,
    revision: &str,
    file: &str,
    max_bytes: u64,
) -> Result<Vec<u8>, String> {
    if max_bytes == 0 || max_bytes > 16 * 1024 * 1024 {
        return Err("Requested header range exceeds safety limit.".into());
    }
    let url = download_url(repo, revision, file)?;
    let auth = is_auth_host(&url).then(current_token).flatten();
    let mut req = client
        .get(url)
        .header("Accept-Encoding", "identity")
        .header("Range", format!("bytes=0-{}", max_bytes - 1))
        .timeout(Duration::from_secs(30));
    if let Some(token) = auth {
        req = req.bearer_auth(token);
    }
    let response = req.send().map_err(request_error)?;
    if !response.status().is_success() {
        return Err(response_error(&response));
    }
    let mut data = Vec::new();
    response
        .take(max_bytes)
        .read_to_end(&mut data)
        .map_err(|_| "Failed to read response from Hugging Face.".to_owned())?;
    Ok(data)
}

/// List all files in a Hugging Face repository along with its pinned commit SHA.
pub fn list_repo_files(repo: &str) -> Result<(String, Vec<RemoteFile>), String> {
    let client = client()?;
    let value = info(&client, repo, None)?;
    let revision = json_string(&value["sha"])
        .ok_or_else(|| "Hugging Face did not return a commit SHA.".to_owned())?;
    validate_revision(&revision)?;
    let mut out = Vec::new();
    if let Some(siblings) = value["siblings"].as_array() {
        for item in siblings.iter().take(10_000) {
            let Some(name) = json_string(&item["rfilename"]) else {
                continue;
            };
            if name.split('/').any(|s| {
                s.is_empty()
                    || s == "."
                    || s == ".."
                    || s.contains('\\')
                    || s.chars().any(|c| c.is_control())
            }) {
                continue;
            }
            let size = item["lfs"]["size"]
                .as_u64()
                .or_else(|| item["size"].as_u64());
            let hash = json_string(&item["lfs"]["sha256"])
                .or_else(|| json_string(&item["lfs"]["oid"]))
                .filter(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()));
            let git_blob = json_string(&item["blobId"])
                .filter(|h| h.len() == 40 && h.bytes().all(|b| b.is_ascii_hexdigit()));
            out.push(RemoteFile {
                name,
                size,
                hash,
                git_blob,
            });
        }
    }
    Ok((revision, out))
}

fn read_bounded(response: Response, cap: u64) -> Result<String, String> {
    if !response.status().is_success() {
        return Err(response_error(&response));
    }
    let mut data = Vec::new();
    response
        .take(cap + 1)
        .read_to_end(&mut data)
        .map_err(|_| "Failed to read metadata from Hugging Face.".to_owned())?;
    if data.len() as u64 > cap {
        return Err("Hugging Face metadata exceeds its size limit.".into());
    }
    String::from_utf8(data).map_err(|_| "Hugging Face returned invalid text.".into())
}

fn json(client: &Client, url: Url) -> Result<Value, String> {
    let raw = read_bounded(get(client, url, None, None)?, 8 * 1024 * 1024)?;
    metadata::parse(raw.as_bytes(), 8 * 1024 * 1024).map_err(|error| error.to_string())
}

fn info(client: &Client, repo: &str, revision: Option<&str>) -> Result<Value, String> {
    let repo = valid_repo(repo)?;
    let mut url = Url::parse("https://huggingface.co/api/models/").unwrap();
    {
        let mut path = url.path_segments_mut().unwrap();
        path.pop_if_empty().extend(repo.split('/'));
        if let Some(revision) = revision {
            validate_revision(revision)?;
            path.extend(["revision", revision]);
        }
    }
    url.query_pairs_mut().append_pair("blobs", "true");
    json(client, url)
}

fn files(value: &Value) -> Vec<RemoteFile> {
    value["siblings"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|item| {
            let name = json_string(&item["rfilename"])?;
            if !allowed_file(&name) {
                return None;
            }
            Some(RemoteFile {
                name,
                size: item["size"]
                    .as_u64()
                    .or_else(|| item["lfs"]["size"].as_u64()),
                hash: json_string(&item["lfs"]["sha256"])
                    .or_else(|| json_string(&item["lfs"]["oid"]))
                    .filter(|hash| hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit())),
                git_blob: if item.get("lfs").is_none_or(Value::is_null) {
                    json_string(&item["blobId"]).filter(|hash| {
                        hash.len() == 40 && hash.bytes().all(|b| b.is_ascii_hexdigit())
                    })
                } else {
                    None
                },
            })
        })
        .take(2048)
        .collect()
}

pub fn verified_download_file(
    repo: &str,
    revision: &str,
    name: &str,
    allowed: &impl Fn() -> bool,
) -> Result<RemoteFile, String> {
    if !allowed() {
        return Err("Download paused.".into());
    }
    let value = info(&client()?, repo, Some(revision))?;
    if !value["sha"]
        .as_str()
        .is_some_and(|commit| commit.eq_ignore_ascii_case(revision))
    {
        return Err("The repository did not confirm the pinned commit.".into());
    }
    files(&value)
        .into_iter()
        .find(|file| file.name == name)
        .ok_or_else(|| "The pinned commit did not confirm this file.".into())
}

pub fn allowed_file(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    name.ends_with(".onnx.data")
        || name.rsplit_once('.').is_some_and(|(_, extension)| {
            matches!(
                extension,
                "gguf" | "safetensors" | "onnx" | "onnx_data" | "json" | "md" | "txt" | "model"
            )
        })
}

fn introductory_text(readme: &str, max: usize) -> Option<String> {
    let mut paragraph = Vec::new();
    let mut inside_comment = false;
    for line in readme.lines().map(str::trim) {
        if line.starts_with("<!--") {
            inside_comment = true;
        }
        if inside_comment {
            if line.contains("-->") {
                inside_comment = false;
            }
            continue;
        }
        if line.is_empty() {
            if !paragraph.is_empty() {
                break;
            }
        } else if !line.starts_with(['#', '<', '!', '[', '|', '`']) && line != "---" {
            paragraph.push(line);
        }
    }
    let text = paragraph.join(" ");
    if text.chars().count() < 15 {
        return None;
    }
    Some(truncate(&text, max))
}

fn truncate(text: &str, limit: usize) -> String {
    let mut chars = text.chars();
    let mut result: String = chars.by_ref().take(limit).collect();
    if chars.next().is_some() {
        result.push('…');
    }
    result
}

// Preserve the full model card whenever it fits after serde_json escaping.
fn stored_readme(text: &str) -> String {
    let mut remaining = metadata::TEXT_LIMIT as usize;
    for (offset, ch) in text.char_indices() {
        let bytes = match ch {
            '"' | '\\' | '\n' | '\r' | '\t' | '\u{08}' | '\u{0c}' => 2,
            '\0'..='\u{1f}' => 6,
            _ => ch.len_utf8(),
        };
        if bytes > remaining {
            return text[..offset].to_owned();
        }
        remaining -= bytes;
    }
    text.to_owned()
}

fn section(readme: &str, headings: &[&str]) -> Option<String> {
    let lines: Vec<_> = readme.lines().collect();
    for (index, line) in lines.iter().enumerate() {
        let name = line.trim_start_matches('#').trim().to_ascii_lowercase();
        if !line.starts_with('#') || !headings.iter().any(|heading| name.starts_with(heading)) {
            continue;
        }
        let level = line.bytes().take_while(|&b| b == b'#').count();
        let body = lines
            .iter()
            .skip(index + 1)
            .take_while(|line| {
                !line.starts_with('#') || line.bytes().take_while(|&b| b == b'#').count() > level
            })
            .copied()
            .collect::<Vec<_>>()
            .join("\n");
        if let Some(paragraph) = introductory_text(&body, 600) {
            return Some(paragraph);
        }
    }
    None
}

fn known_modalities(task: &str) -> Option<(&'static str, &'static str)> {
    match task {
        "text-generation"
        | "text2text-generation"
        | "summarization"
        | "translation"
        | "fill-mask" => Some(("Text", "Text")),
        "text-classification" | "token-classification" => Some(("Text", "Labels")),
        "sentence-similarity" | "feature-extraction" => Some(("Text", "Embeddings")),
        "automatic-speech-recognition" => Some(("Audio", "Text")),
        "text-to-speech" | "text-to-audio" => Some(("Text", "Audio")),
        "audio-classification" => Some(("Audio", "Labels")),
        "text-to-image" => Some(("Text", "Image")),
        "image-to-image" => Some(("Image", "Image")),
        "image-to-text" => Some(("Image", "Text")),
        "image-text-to-text" | "visual-question-answering" => Some(("Image, text", "Text")),
        "image-classification" => Some(("Image", "Labels")),
        "object-detection" => Some(("Image", "Bounding boxes, labels")),
        _ => None,
    }
}

pub(crate) fn correct_repository_facts(card: &mut Card) {
    let official = card.id.eq_ignore_ascii_case("Qwen/Qwen4-35B-A3B");
    let atomic = card
        .id
        .eq_ignore_ascii_case("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF");
    if official || atomic {
        // Qwen's Model Overview reports these counts separately from n-gram and MTP tensors.
        card.facts.parameters = Some(35_000_000_000);
        card.facts.parameter_note = Some(
            "35B core, 3B active. Qwen lists n-gram embeddings and MTP weights separately.".into(),
        );
        card.facts.inputs = Some("Text, images".into());
        card.facts.outputs = Some("Text".into());
        if !card.facts.capabilities.iter().any(|tag| tag == "vision") {
            card.facts.capabilities.push("vision".into());
        }
    } else if let Some(parameters) = card.facts.parameters {
        // A Hub total can describe an adapter rather than the largest advertised weights.
        if card.related.iter().any(|file| {
            let path = std::path::Path::new(&file.name);
            crate::model::file_format(path).is_some()
                && file
                    .size
                    .is_some_and(|size| size > parameters.saturating_mul(16))
        }) {
            card.facts.parameters = None;
        }
    }
}

#[cfg(test)]
#[test]
fn corrects_cached_qwen_card_without_trusting_the_adapter_total() {
    let mut card = Card {
        id: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF".into(),
        facts: Facts {
            parameters: Some(26_817_024),
            ..Facts::default()
        },
        ..Card::default()
    };
    correct_repository_facts(&mut card);
    assert_eq!(card.facts.parameters, Some(35_000_000_000));
    assert_eq!(card.facts.inputs.as_deref(), Some("Text, images"));
    assert_eq!(card.facts.outputs.as_deref(), Some("Text"));
}

#[cfg(test)]
#[test]
fn large_readme_with_escapes_truncates_safely_for_catalog_encoding() {
    // 250 KiB raw README full of newlines and quotes (expands past 256 KiB if un-truncated)
    let big_readme = "line \"quoted\" \\\n".repeat(16_000);
    assert!(big_readme.len() > 200 * 1024);
    let stored = stored_readme(&big_readme);
    assert!(stored.len() < big_readme.len());
    let card = Card {
        id: "Owner/BigReadme".into(),
        readme: stored,
        ..Card::default()
    };
    assert!(metadata::encode(&card, metadata::CATALOG_LIMIT).is_ok());

    let plain = "a".repeat(metadata::TEXT_LIMIT as usize - 1);
    assert_eq!(stored_readme(&format!("{plain}🚀")), plain);
    let controls = stored_readme(&"\0".repeat(50_000));
    assert!(serde_json::to_vec(&controls).unwrap().len() <= metadata::TEXT_LIMIT as usize + 2);
}

fn card(client: &Client, repo: &str, value: &Value, permitted: &impl Fn() -> bool) -> Card {
    let id = json_string(&value["id"])
        .and_then(|id| valid_repo(&id).ok())
        .unwrap_or_else(|| repo.to_owned());
    let revision = json_string(&value["sha"]).unwrap_or_default();
    let related = files(value);
    let raw = download_url(&id, &revision, "README.md")
        .ok()
        .filter(|_| permitted() && related.iter().any(|file| file.name == "README.md"))
        .and_then(|url| get(client, url, None, None).ok())
        .and_then(|response| read_bounded(response, metadata::TEXT_LIMIT).ok())
        .unwrap_or_default();
    let readme = raw
        .strip_prefix("---")
        .and_then(|rest| rest.split_once("\n---").map(|(_, body)| body.trim()))
        .unwrap_or(raw.trim());
    let tags: Vec<_> = value["tags"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let task = value["pipeline_tag"].as_str().unwrap_or("");
    let modalities = known_modalities(task);
    let mut capabilities: Vec<String> = tags
        .iter()
        .filter(|&&tag| {
            known_modalities(tag).is_some()
                || matches!(
                    tag,
                    "code"
                        | "reasoning"
                        | "multilingual"
                        | "conversational"
                        | "embedding"
                        | "vision"
                        | "audio"
                )
        })
        .map(|&s| s.to_owned())
        .collect();
    if !task.is_empty() && !capabilities.iter().any(|tag| tag == task) {
        capabilities.insert(0, task.to_owned());
    }
    let license = match &value["cardData"]["license"] {
        Value::Array(values) => Some(
            values
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", "),
        ),
        value => json_string(value),
    }
    .or_else(|| {
        tags.iter()
            .find_map(|tag| tag.strip_prefix("license:"))
            .map(str::to_owned)
    });
    let kind = ["abliterated", "reasoning", "instruct", "fine-tuned", "base"]
        .into_iter()
        .find(|kind| tags.contains(kind))
        .map(str::to_owned)
        .or_else(|| {
            tags.iter()
                .any(|tag| tag.starts_with("base_model:finetune:"))
                .then(|| "Fine-tuned".into())
        });
    let text_config = &value["config"];
    let architecture = json_string(&text_config["model_type"])
        .or_else(|| json_string(&value["gguf"]["architecture"]));
    let facts = Facts {
        organization: id.split_once('/').map(|(owner, _)| owner.to_owned()),
        family: json_string(&value["cardData"]["model_family"]),
        architecture,
        description: json_string(&value["cardData"]["description"])
            .map(|s| truncate(&s, 700))
            .or_else(|| {
                section(
                    readme,
                    &[
                        "model overview",
                        "model description",
                        "overview",
                        "introduction",
                    ],
                )
            })
            .or_else(|| introductory_text(readme, 500)),
        uses: section(
            readme,
            &["intended use", "direct use", "use cases", "applications"],
        ),
        strengths: section(readme, &["strengths", "key capabilities", "key features"]),
        limitations: section(readme, &["limitations", "bias, risks", "known issues"]),
        parameters: value["safetensors"]["total"]
            .as_u64()
            .or_else(|| value["gguf"]["total"].as_u64()),
        context: text_config["max_position_embeddings"]
            .as_u64()
            .or_else(|| value["gguf"]["context_length"].as_u64()),
        inputs: modalities.map(|(input, _)| input.to_owned()),
        outputs: modalities.map(|(_, output)| output.to_owned()),
        kind,
        license,
        capabilities,
        ..Facts::default()
    };
    let mut card = Card {
        id,
        revision,
        facts,
        readme: stored_readme(readme),
        related,
    };
    correct_repository_facts(&mut card);
    card
}

pub fn lookup_if(repo: &str, permitted: &impl Fn() -> bool) -> Result<Card, String> {
    if !permitted() {
        return Err("External metadata lookup is disabled.".into());
    }
    let client = client()?;
    let value = info(&client, repo, None)?;
    Ok(card(&client, repo, &value, permitted))
}

pub fn identify(file: &Record, permitted: &impl Fn() -> bool) -> Result<Option<Card>, String> {
    let search = &file.search_name;
    let size = file.size;
    if search.chars().count() < 4 || search.chars().count() > 96 || size == 0 {
        return Ok(None);
    }
    let client = client()?;
    let mut search_url = Url::parse("https://huggingface.co/api/models").unwrap();
    search_url
        .query_pairs_mut()
        .append_pair("search", search)
        .append_pair("limit", "6");
    if !permitted() {
        return Ok(None);
    }
    let list = json(&client, search_url)?;
    let mut matches = Vec::new();
    let mut local_hash = file.hash.clone();
    for entry in list.as_array().into_iter().flatten().take(6) {
        let Some(repo) = json_string(&entry["id"]).and_then(|id| valid_repo(&id).ok()) else {
            continue;
        };
        if !permitted() {
            return Ok(None);
        }
        let Ok(value) = info(&client, &repo, None) else {
            continue;
        };
        let expected = files(&value)
            .into_iter()
            .find(|remote| {
                remote.name.rsplit('/').next() == Some(file.filename.as_str())
                    && remote.size == Some(size)
                    && remote.hash.is_some()
            })
            .and_then(|file| file.hash);
        if let Some(expected) = expected {
            if local_hash.is_none() {
                local_hash = scanner::checked_file(file, FileAccess::Read)
                    .and_then(|(_directory, mut file)| scanner::sha256(&mut file))
                    .ok();
            }
            if local_hash
                .as_deref()
                .is_some_and(|hash| hash.eq_ignore_ascii_case(&expected))
            {
                matches.push((repo, value));
            }
        }
    }
    if matches.len() != 1 {
        return Ok(None);
    }
    let (repo, value) = matches.pop().unwrap();
    Ok(Some(card(&client, &repo, &value, permitted)))
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HubSearchItem {
    pub id: String,
    pub owner: String,
    pub name: String,
    pub downloads: u64,
    pub likes: u64,
    pub gated: bool,
    pub gguf: bool,
    pub pipeline: Option<String>,
    pub tags: Vec<String>,
    pub updated: Option<String>,
}

fn is_trusted_publisher(owner: &str) -> bool {
    matches!(
        owner.to_ascii_lowercase().as_str(),
        "unsloth"
            | "liquidai"
            | "ggml-org"
            | "bartowski"
            | "qwen"
            | "google"
            | "meta-llama"
            | "mistralai"
            | "deepseek-ai"
            | "mradermacher"
            | "lmstudio-community"
            | "nvidia"
            | "microsoft"
    )
}

/// Search Hugging Face models by natural keyword (or fetch trending models when `query` is empty).
pub fn search_models(
    query: &str,
    gguf_only: bool,
    sort: &str,
) -> Result<Vec<HubSearchItem>, String> {
    let q = query.trim();
    if q.chars().count() > 120 {
        return Err("Search query is too long.".into());
    }
    let client = client()?;
    let mut url = Url::parse("https://huggingface.co/api/models").unwrap();
    let api_sort = match sort {
        "downloads" => "downloads",
        "likes" => "likes",
        _ => "trendingScore",
    };
    {
        let mut pairs = url.query_pairs_mut();
        if !q.is_empty() {
            pairs.append_pair("search", q);
        }
        if gguf_only {
            pairs.append_pair("filter", "gguf");
        }
        pairs
            .append_pair("sort", api_sort)
            .append_pair("direction", "-1")
            .append_pair("limit", "30");
    }
    let list = json(&client, url)?;
    let mut out = Vec::new();
    for entry in list.as_array().into_iter().flatten() {
        let Some(id) = json_string(&entry["id"]).and_then(|id| valid_repo(&id).ok()) else {
            continue;
        };
        let Some((owner, name)) = id.split_once('/') else {
            continue;
        };
        let tags: Vec<String> = entry["tags"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        let gguf = tags.iter().any(|t| t.eq_ignore_ascii_case("gguf"))
            || name.to_ascii_lowercase().contains("gguf");
        let gated = match &entry["gated"] {
            Value::Bool(b) => *b,
            Value::String(s) => !s.is_empty() && !s.eq_ignore_ascii_case("false"),
            _ => false,
        };
        let downloads = entry["downloads"].as_u64().unwrap_or(0);
        let likes = entry["likes"].as_u64().unwrap_or(0);
        let pipeline = json_string(&entry["pipeline_tag"]);
        let updated = json_string(&entry["lastModified"]);
        out.push(HubSearchItem {
            id: id.clone(),
            owner: owner.to_owned(),
            name: name.to_owned(),
            downloads,
            likes,
            gated,
            gguf,
            pipeline,
            tags: tags
                .into_iter()
                .filter(|t| {
                    matches!(
                        t.to_ascii_lowercase().as_str(),
                        "gguf"
                            | "safetensors"
                            | "vision"
                            | "image-text-to-text"
                            | "audio"
                            | "reasoning"
                            | "code"
                            | "multilingual"
                    )
                })
                .take(4)
                .collect(),
            updated,
        });
    }

    // When the user typed a search query, gently promote well-known/official GGUF publishers
    // so clean repos (Unsloth, LiquidAI, ggml-org, etc.) appear near the top.
    if !q.is_empty() {
        out.sort_by(|a, b| {
            let score = |item: &HubSearchItem| -> u64 {
                let base = match sort {
                    "likes" => item.likes.saturating_mul(20),
                    _ => item.downloads,
                };
                let trust_mult = if is_trusted_publisher(&item.owner) { 3 } else { 1 };
                let gguf_mult = if gguf_only || item.gguf { 2 } else { 1 };
                base.saturating_mul(trust_mult).saturating_mul(gguf_mult)
                    .saturating_add(if is_trusted_publisher(&item.owner) { 500 } else { 0 })
            };
            score(b).cmp(&score(a))
        });
    }

    out.truncate(24);
    Ok(out)
}
