use serde::{de::DeserializeOwned, Serialize};
use std::io::{self, Write};

pub const CATALOG_LIMIT: usize = 64 * 1024 * 1024;
pub const MODEL_FIELDS_LIMIT: usize = 32 * 1024;
pub const TEXT_LIMIT: u64 = 256 * 1024;
const MAX_DEPTH: usize = 64;
const MAX_STRUCTURAL_TOKENS: usize = 1_000_000;

// Apply independent limits before the JSON parser allocates or starts recursion.
pub fn parse<T: DeserializeOwned>(data: &[u8], limit: usize) -> io::Result<T> {
    validate_shape(data, limit)?;
    serde_json::from_slice(data).map_err(|error| invalid(error.to_string()))
}

fn validate_shape(data: &[u8], limit: usize) -> io::Result<()> {
    if data.len() > limit {
        return Err(invalid("JSON metadata exceeds its byte budget"));
    }
    let (mut depth, mut tokens, mut string_length) = (0usize, 0usize, 0usize);
    let (mut in_string, mut escaped) = (false, false);
    for &byte in data {
        if in_string {
            if byte == b'"' && !escaped {
                in_string = false;
            } else {
                string_length += 1;
                if string_length > TEXT_LIMIT as usize {
                    return Err(invalid("A JSON metadata string exceeds its size limit"));
                }
                escaped = byte == b'\\' && !escaped;
            }
            continue;
        }
        match byte {
            b'"' => {
                in_string = true;
                string_length = 0;
                escaped = false;
            }
            b'{' | b'[' => {
                depth += 1;
                tokens += 1;
                if depth > MAX_DEPTH {
                    return Err(invalid("JSON metadata is nested too deeply"));
                }
            }
            b'}' | b']' => {
                depth = depth
                    .checked_sub(1)
                    .ok_or_else(|| invalid("Invalid JSON structure"))?
            }
            b',' | b':' => tokens += 1,
            _ => {}
        }
        if tokens > MAX_STRUCTURAL_TOKENS {
            return Err(invalid("JSON metadata contains too many fields"));
        }
    }
    Ok(())
}

pub fn encode(value: &impl Serialize, limit: usize) -> io::Result<Vec<u8>> {
    struct Bounded(Vec<u8>, usize);
    impl Write for Bounded {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            if data.len() > self.1 - self.0.len() {
                return Err(invalid("Library metadata exceeds its size limit"));
            }
            self.0.extend_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut output = Bounded(Vec::new(), limit);
    serde_json::to_writer(&mut output, value).map_err(|error| invalid(error.to_string()))?;
    // Never persist a snapshot that our loader would reject on the next launch.
    validate_shape(&output.0, limit)?;
    Ok(output.0)
}

fn invalid(message: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
