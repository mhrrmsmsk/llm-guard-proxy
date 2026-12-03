pub mod handler;
pub mod router;
pub mod stream;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl ChatCompletionRequest {
    /// Returns true if the request defines tools/functions, forces tool choice,
    /// or includes tool/function call turns in message history.
    pub fn has_tools(&self) -> bool {
        if self
            .extra
            .get("tools")
            .and_then(|v| v.as_array())
            .is_some_and(|arr| !arr.is_empty())
        {
            return true;
        }
        if self
            .extra
            .get("functions")
            .and_then(|v| v.as_array())
            .is_some_and(|arr| !arr.is_empty())
        {
            return true;
        }
        if let Some(choice) = self.extra.get("tool_choice") {
            if !choice.is_null() && choice.as_str() != Some("none") {
                return true;
            }
        }
        self.messages.iter().any(|m| {
            matches!(m.role.as_str(), "tool" | "function")
                || m.extra
                    .get("tool_calls")
                    .and_then(|v| v.as_array())
                    .is_some_and(|arr| !arr.is_empty())
                || m.extra.get("function_call").is_some_and(|v| !v.is_null())
        })
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl ChatMessage {
    pub fn text_content(&self) -> String {
        extract_text_from_value(&self.content)
    }
}

fn extract_text_from_value(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut buf = Vec::new();
            for part in parts {
                if let Some(obj) = part.as_object() {
                    if obj.get("type").and_then(|t| t.as_str()) == Some("text") {
                        if let Some(text) = obj.get("text").and_then(|t| t.as_str()) {
                            buf.push(text.to_string());
                        }
                    } else if let Some(text) = obj.get("text").and_then(|t| t.as_str()) {
                        buf.push(text.to_string());
                    }
                }
            }
            buf.join("\n")
        }
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<Choice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl ChatCompletionResponse {
    pub fn has_tool_calls(&self) -> bool {
        self.choices.iter().any(|c| {
            matches!(
                c.finish_reason.as_deref(),
                Some("tool_calls") | Some("function_call")
            ) || c
                .message
                .extra
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .is_some_and(|arr| !arr.is_empty())
                || c.message
                    .extra
                    .get("function_call")
                    .is_some_and(|v| !v.is_null())
        })
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Choice {
    pub index: u32,
    pub message: ChatMessage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiErrorResponse {
    pub error: OpenAiErrorBody,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenAiErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    pub param: Option<String>,
    pub code: Option<String>,
}

impl OpenAiErrorResponse {
    pub fn into_response_with_status(
        status: StatusCode,
        message: impl Into<String>,
        error_type: impl Into<String>,
        code: Option<&str>,
    ) -> Response {
        let body = Self {
            error: OpenAiErrorBody {
                message: message.into(),
                error_type: error_type.into(),
                param: None,
                code: code.map(ToString::to_string),
            },
        };
        (status, Json(body)).into_response()
    }
}

pub fn extract_system_prompt(messages: &[ChatMessage]) -> String {
    messages
        .iter()
        .filter(|m| m.role == "system" || m.role == "developer")
        .map(ChatMessage::text_content)
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn extract_last_user_message(messages: &[ChatMessage]) -> Option<String> {
    messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(ChatMessage::text_content)
        .filter(|s| !s.trim().is_empty())
}

fn canonical_json_value(val: &Value) -> String {
    match val {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let items: Vec<String> = keys
                .into_iter()
                .map(|k| {
                    format!(
                        "{}:{}",
                        serde_json::to_string(k).unwrap_or_default(),
                        canonical_json_value(&map[k])
                    )
                })
                .collect();
            format!("{{{}}}", items.join(","))
        }
        Value::Array(arr) => {
            let items: Vec<String> = arr.iter().map(canonical_json_value).collect();
            format!("[{}]", items.join(","))
        }
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn hash_message(hasher: &mut Sha256, msg: &ChatMessage) {
    hasher.update(msg.role.as_bytes());
    hasher.update(b":");
    hasher.update(canonical_json_value(&msg.content).as_bytes());
    hasher.update(b"\n");
}

/// Computes SHA-256 hex digest over model, system prompt, messages, and key generation params.
/// Excludes `stream` so streaming and non-streaming requests share the same cache entry.
pub fn exact_cache_key(req: &ChatCompletionRequest) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"exact:v1\nmodel=");
    hasher.update(req.model.as_bytes());
    hasher.update(b"\nsystem=");
    hasher.update(extract_system_prompt(&req.messages).as_bytes());
    hasher.update(b"\nmessages=");
    for msg in &req.messages {
        hash_message(&mut hasher, msg);
    }
    if let Some(temp) = req.temperature {
        hasher.update(format!("temp={temp:.6}\n").as_bytes());
    }
    if let Some(max_tokens) = req.max_tokens {
        hasher.update(format!("max_tokens={max_tokens}\n").as_bytes());
    }
    if let Some(n) = req.n {
        hasher.update(format!("n={n}\n").as_bytes());
    }
    for key in [
        "tools",
        "tool_choice",
        "response_format",
        "seed",
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "stop",
    ] {
        if let Some(val) = req.extra.get(key) {
            hasher.update(key.as_bytes());
            hasher.update(b"=");
            hasher.update(canonical_json_value(val).as_bytes());
            hasher.update(b"\n");
        }
    }
    hex::encode(hasher.finalize())
}

/// Computes SHA-256 hex digest grouping semantic cache lookups by model, system prompt,
/// and any prior conversation turns before the last user message.
pub fn semantic_scope_key(req: &ChatCompletionRequest) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"scope:v1\nmodel=");
    hasher.update(req.model.as_bytes());
    hasher.update(b"\nsystem=");
    hasher.update(extract_system_prompt(&req.messages).as_bytes());

    let last_user_idx = req.messages.iter().rposition(|m| m.role == "user");
    hasher.update(b"\nprior=");
    if let Some(idx) = last_user_idx {
        for msg in &req.messages[..idx] {
            if msg.role != "system" && msg.role != "developer" {
                hash_message(&mut hasher, msg);
            }
        }
        for msg in &req.messages[idx + 1..] {
            hash_message(&mut hasher, msg);
        }
    }
    for key in ["tools", "tool_choice", "response_format"] {
        if let Some(val) = req.extra.get(key) {
            hasher.update(b"\n");
            hasher.update(key.as_bytes());
            hasher.update(b"=");
            hasher.update(canonical_json_value(val).as_bytes());
        }
    }
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_req(user_text: &str, stream: Option<bool>) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "gpt-4o-mini".to_string(),
            messages: vec![
                ChatMessage {
                    role: "system".to_string(),
                    content: Value::String("Be concise.".to_string()),
                    extra: Map::new(),
                },
                ChatMessage {
                    role: "user".to_string(),
                    content: Value::String(user_text.to_string()),
                    extra: Map::new(),
                },
            ],
            temperature: Some(0.1),
            stream,
            max_tokens: None,
            n: None,
            extra: Map::new(),
        }
    }

    #[test]
    fn exact_key_ignores_stream_flag() {
        let r1 = sample_req("Hello", Some(false));
        let r2 = sample_req("Hello", Some(true));
        assert_eq!(exact_cache_key(&r1), exact_cache_key(&r2));
    }

    #[test]
    fn semantic_scope_matches_same_system_and_model() {
        let r1 = sample_req("What is Rust?", Some(false));
        let r2 = sample_req("Tell me about Rust", Some(false));
        assert_eq!(semantic_scope_key(&r1), semantic_scope_key(&r2));
    }

    #[test]
    fn detects_tools_and_sampling_param_keys() {
        let mut r1 = sample_req("Check weather", Some(false));
        assert!(!r1.has_tools());

        let mut r2 = r1.clone();
        r2.extra.insert("top_p".to_string(), Value::from(0.5));
        assert_ne!(exact_cache_key(&r1), exact_cache_key(&r2));

        r1.extra.insert(
            "tools".to_string(),
            serde_json::json!([{"type": "function", "function": {"name": "get_weather"}}]),
        );
        assert!(r1.has_tools());

        let resp = ChatCompletionResponse {
            id: "1".to_string(),
            object: "chat.completion".to_string(),
            created: 0,
            model: "gpt-4o-mini".to_string(),
            choices: vec![Choice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_string(),
                    content: Value::Null,
                    extra: Map::from_iter([(
                        "tool_calls".to_string(),
                        serde_json::json!([{"id": "call_1"}]),
                    )]),
                },
                finish_reason: Some("tool_calls".to_string()),
                extra: Map::new(),
            }],
            usage: None,
            extra: Map::new(),
        };
        assert!(resp.has_tool_calls());
    }
}
