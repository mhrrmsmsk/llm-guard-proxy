use crate::proxy::router::ByteStream;
use crate::proxy::{ChatCompletionResponse, ChatMessage, Choice, Usage};
use axum::body::Body;
use bytes::Bytes;
use chrono::Utc;
use futures_util::StreamExt;
use serde_json::{json, Map, Value};
use std::future::Future;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing::warn;

/// Converts a cached non-streaming `ChatCompletionResponse` JSON into an OpenAI-compatible SSE stream.
pub fn sse_from_cached_response(resp_json: &str) -> Body {
    let mut events: Vec<Bytes> = Vec::new();

    if let Ok(resp) = serde_json::from_str::<ChatCompletionResponse>(resp_json) {
        let first_choice = resp.choices.first();
        let content = first_choice
            .map(|c| c.message.text_content())
            .unwrap_or_default();
        let finish_reason = first_choice
            .and_then(|c| c.finish_reason.clone())
            .unwrap_or_else(|| "stop".to_string());

        let chunk1 = json!({
            "id": resp.id,
            "object": "chat.completion.chunk",
            "created": resp.created,
            "model": resp.model,
            "choices": [{
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": content
                },
                "finish_reason": Value::Null
            }]
        });
        events.push(Bytes::from(format!("data: {chunk1}\n\n")));

        let mut chunk2 = json!({
            "id": resp.id,
            "object": "chat.completion.chunk",
            "created": resp.created,
            "model": resp.model,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason
            }]
        });
        if let Some(usage) = resp.usage {
            if let Some(obj) = chunk2.as_object_mut() {
                obj.insert(
                    "usage".to_string(),
                    serde_json::to_value(usage).unwrap_or(Value::Null),
                );
            }
        }
        events.push(Bytes::from(format!("data: {chunk2}\n\n")));
    }

    events.push(Bytes::from_static(b"data: [DONE]\n\n"));

    let stream = futures_util::stream::iter(
        events
            .into_iter()
            .map(Ok::<Bytes, std::convert::Infallible>),
    );
    Body::from_stream(stream)
}

#[derive(Debug, Clone)]
pub struct AccumulatedStreamResult {
    pub completed_cleanly: bool,
    pub assistant_text: String,
    pub tool_call_text: String,
    pub has_tool_calls: bool,
    pub usage: Option<Usage>,
    pub response: Option<ChatCompletionResponse>,
}

#[derive(Default)]
pub struct SseAccumulator {
    line_buf: Vec<u8>,
    id: Option<String>,
    model: Option<String>,
    created: Option<i64>,
    content: String,
    tool_call_text: String,
    has_tool_calls: bool,
    finish_reason: Option<String>,
    usage: Option<Usage>,
    done_seen: bool,
}

impl SseAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn feed(&mut self, bytes: &[u8]) {
        self.line_buf.extend_from_slice(bytes);
        while let Some(pos) = self.line_buf.iter().position(|&b| b == b'\n') {
            let mut line_bytes: Vec<u8> = self.line_buf.drain(..=pos).collect();
            if line_bytes.ends_with(b"\n") {
                line_bytes.pop();
            }
            if line_bytes.ends_with(b"\r") {
                line_bytes.pop();
            }
            if let Ok(line) = std::str::from_utf8(&line_bytes) {
                self.process_line(line);
            }
        }
    }

    pub fn finish(
        &mut self,
        fallback_model: &str,
        completed_cleanly: bool,
    ) -> AccumulatedStreamResult {
        if !self.line_buf.is_empty() {
            let tail = std::mem::take(&mut self.line_buf);
            if let Ok(line) = std::str::from_utf8(&tail) {
                self.process_line(line);
            }
        }

        // Never synthesize a cacheable ChatCompletionResponse if tool calls appeared in the stream.
        let response = if completed_cleanly
            && !self.has_tool_calls
            && (!self.content.is_empty() || self.done_seen)
        {
            Some(ChatCompletionResponse {
                id: self
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("chatcmpl-{}", uuid::Uuid::new_v4())),
                object: "chat.completion".to_string(),
                created: self.created.unwrap_or_else(|| Utc::now().timestamp()),
                model: self
                    .model
                    .clone()
                    .unwrap_or_else(|| fallback_model.to_string()),
                choices: vec![Choice {
                    index: 0,
                    message: ChatMessage {
                        role: "assistant".to_string(),
                        content: Value::String(self.content.clone()),
                        extra: Map::new(),
                    },
                    finish_reason: Some(
                        self.finish_reason
                            .clone()
                            .unwrap_or_else(|| "stop".to_string()),
                    ),
                    extra: Map::new(),
                }],
                usage: self.usage,
                extra: Map::new(),
            })
        } else {
            None
        };

        AccumulatedStreamResult {
            completed_cleanly,
            assistant_text: self.content.clone(),
            tool_call_text: self.tool_call_text.clone(),
            has_tool_calls: self.has_tool_calls,
            usage: self.usage,
            response,
        }
    }

    fn process_line(&mut self, line: &str) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(':') {
            return;
        }
        let Some(data) = trimmed.strip_prefix("data:").map(str::trim) else {
            return;
        };

        if data == "[DONE]" {
            self.done_seen = true;
            return;
        }

        let Ok(val) = serde_json::from_str::<Value>(data) else {
            return;
        };

        if self.id.is_none() {
            if let Some(id) = val.get("id").and_then(|v| v.as_str()) {
                self.id = Some(id.to_string());
            }
        }
        if self.model.is_none() {
            if let Some(m) = val.get("model").and_then(|v| v.as_str()) {
                self.model = Some(m.to_string());
            }
        }
        if self.created.is_none() {
            if let Some(c) = val.get("created").and_then(|v| v.as_i64()) {
                self.created = Some(c);
            }
        }
        if let Some(usage_val) = val.get("usage").filter(|u| !u.is_null()) {
            if let Ok(u) = serde_json::from_value::<Usage>(usage_val.clone()) {
                self.usage = Some(u);
            }
        }
        if let Some(choices) = val.get("choices").and_then(|v| v.as_array()) {
            if let Some(choice) = choices.first() {
                if let Some(delta) = choice.get("delta") {
                    if let Some(delta_content) = delta.get("content").and_then(|c| c.as_str()) {
                        self.content.push_str(delta_content);
                    }
                    if let Some(tool_calls) = delta.get("tool_calls").and_then(|t| t.as_array()) {
                        if !tool_calls.is_empty() {
                            self.has_tool_calls = true;
                            for tc in tool_calls {
                                if let Some(func) = tc.get("function") {
                                    if let Some(name) = func.get("name").and_then(|n| n.as_str()) {
                                        self.tool_call_text.push_str(name);
                                    }
                                    if let Some(args) =
                                        func.get("arguments").and_then(|a| a.as_str())
                                    {
                                        self.tool_call_text.push_str(args);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(fn_call) = delta.get("function_call").filter(|v| !v.is_null()) {
                        self.has_tool_calls = true;
                        if let Some(name) = fn_call.get("name").and_then(|n| n.as_str()) {
                            self.tool_call_text.push_str(name);
                        }
                        if let Some(args) = fn_call.get("arguments").and_then(|a| a.as_str()) {
                            self.tool_call_text.push_str(args);
                        }
                    }
                }
                if let Some(reason) = choice.get("finish_reason").and_then(|r| r.as_str()) {
                    if matches!(reason, "tool_calls" | "function_call") {
                        self.has_tool_calls = true;
                    }
                    self.finish_reason = Some(reason.to_string());
                }
            }
        }
    }
}

/// Forwards upstream SSE chunks immediately to the client while buffering and reconstructing
/// the full response in the background for cache & ledger recording.
pub fn spawn_streaming_tee<F, Fut>(
    first_chunk: Bytes,
    mut rest_stream: ByteStream,
    fallback_model: String,
    chunk_idle_timeout: Duration,
    on_complete: F,
) -> Body
where
    F: FnOnce(AccumulatedStreamResult) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);

    tokio::spawn(async move {
        let mut acc = SseAccumulator::new();
        acc.feed(&first_chunk);

        let mut completed_cleanly = true;
        if tx.send(Ok(first_chunk)).await.is_err() {
            completed_cleanly = false;
        } else {
            loop {
                match tokio::time::timeout(chunk_idle_timeout, rest_stream.next()).await {
                    Ok(Some(Ok(chunk))) => {
                        if chunk.is_empty() {
                            continue;
                        }
                        acc.feed(&chunk);
                        if tx.send(Ok(chunk)).await.is_err() {
                            completed_cleanly = false;
                            break;
                        }
                    }
                    Ok(Some(Err(err))) => {
                        warn!("Upstream streaming error: {err}");
                        completed_cleanly = false;
                        let _ = tx.send(Err(std::io::Error::other(err))).await;
                        break;
                    }
                    Ok(None) => break,
                    Err(_) => {
                        warn!(
                            idle_ms = chunk_idle_timeout.as_millis() as u64,
                            "Upstream stream chunk idle timeout"
                        );
                        completed_cleanly = false;
                        let _ = tx
                            .send(Err(std::io::Error::new(
                                std::io::ErrorKind::TimedOut,
                                "upstream stream chunk timeout",
                            )))
                            .await;
                        break;
                    }
                }
            }
        }

        let result = acc.finish(&fallback_model, completed_cleanly);
        on_complete(result).await;
    });

    Body::from_stream(ReceiverStream::new(rx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulates_split_sse_chunks_and_usage() {
        let mut acc = SseAccumulator::new();
        acc.feed(b"data: {\"id\":\"cmpl-1\",\"created\":1700000000,\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello \"},\"finish_reason\":null}]}\n\n");
        acc.feed(b"data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"con");
        acc.feed(b"tent\":\"world!\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"total_tokens\":12}}\n\n");
        acc.feed(b"data: [DONE]\n\n");

        let res = acc.finish("gpt-4o-mini", true);
        assert!(res.completed_cleanly);
        assert!(!res.has_tool_calls);
        assert_eq!(res.assistant_text, "Hello world!");
        let usage = res.usage.unwrap();
        assert_eq!(usage.prompt_tokens, 10);
        assert_eq!(usage.completion_tokens, 2);
        let resp = res.response.unwrap();
        assert_eq!(resp.choices[0].message.text_content(), "Hello world!");
    }

    #[test]
    fn detects_tool_calls_in_sse_and_skips_response_synthesis() {
        let mut acc = SseAccumulator::new();
        acc.feed(b"data: {\"id\":\"cmpl-t\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\"}}]},\"finish_reason\":null}]}\n\n");
        acc.feed(b"data: {\"id\":\"cmpl-t\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Istanbul\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n");
        acc.feed(b"data: [DONE]\n\n");

        let res = acc.finish("gpt-4o-mini", true);
        assert!(res.completed_cleanly);
        assert!(res.has_tool_calls);
        assert_eq!(res.tool_call_text, "get_weather{\"city\":\"Istanbul\"}");
        assert!(res.response.is_none());
    }
}
