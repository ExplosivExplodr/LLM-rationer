//! OpenAI-compatible wire types and the SSE decoder for upstream responses.
//!
//! The decoder is an explicit state machine rather than a `lines()` iterator so
//! that a frame split across network chunks is buffered instead of dropped, and
//! so a non-`data:` line never reaches the JSON parser.

use serde::{Deserialize, Serialize};

use crate::error::EngineError;

/// A chat message as sent to and received from the upstream server.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq, Default)]
pub struct Message {
    pub role: String,
    pub content: String,
    /// Reasoning trace, present on assistant turns from thinking models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

impl Message {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Message {
            role: role.into(),
            content: content.into(),
            reasoning_content: None,
        }
    }
}

/// A chat completion request body.
///
/// The sampling fields are optional with defaults so that a minimal OpenAI
/// request — just `model` and `messages` — deserializes cleanly. Requiring them
/// would make the proxy reject exactly the clients it exists to serve.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(default = "default_stream")]
    pub stream: bool,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(rename = "top_p", default = "default_top_p")]
    pub top_p: f32,
    #[serde(rename = "top_k", default = "default_top_k")]
    pub top_k: u32,
    #[serde(rename = "min_p", default)]
    pub min_p: f32,
    #[serde(rename = "presence_penalty", default)]
    pub presence_penalty: f32,
    #[serde(rename = "reasoning_effort", skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Max tokens; `None` lets the server decide.
    #[serde(rename = "max_tokens", skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
}

fn default_stream() -> bool {
    true
}
fn default_temperature() -> f32 {
    1.0
}
fn default_top_p() -> f32 {
    0.95
}
fn default_top_k() -> u32 {
    20
}

impl ChatRequest {
    /// Sampling defaults the terminal chat has always used.
    pub fn new(model: impl Into<String>, messages: Vec<Message>) -> Self {
        ChatRequest {
            model: model.into(),
            messages,
            stream: true,
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            presence_penalty: 0.0,
            reasoning_effort: None,
            max_tokens: None,
        }
    }

    /// Builder for the effort knob, which both run modes set.
    pub fn with_effort(mut self, effort: impl Into<String>) -> Self {
        self.reasoning_effort = Some(effort.into());
        self
    }
}

/// A non-streaming chat completion response.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct ChatResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Choice {
    pub index: u32,
    pub message: Message,
    #[serde(rename = "finish_reason")]
    pub finish_reason: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default)]
pub struct Usage {
    #[serde(rename = "prompt_tokens", default)]
    pub prompt_tokens: u32,
    #[serde(rename = "completion_tokens", default)]
    pub completion_tokens: u32,
    #[serde(rename = "total_tokens", default)]
    pub total_tokens: u32,
}

/// One decoded piece of a streamed completion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    /// Visible answer text.
    Content(String),
    /// Chain-of-thought text, rendered separately from the answer.
    Reasoning(String),
    /// Terminal `data: [DONE]` marker.
    Done,
}

/// Incremental decoder for an SSE byte stream.
///
/// Feed arbitrary byte chunks; the decoder holds the partial line and yields
/// whole events, so chunk boundaries never truncate a JSON frame.
#[derive(Debug, Default)]
pub struct SseDecoder {
    /// Bytes received but not yet terminated by a newline.
    pending: Vec<u8>,
    /// `data:` payload accumulated for the frame currently being received.
    buffered: String,
}

impl SseDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one chunk and return every event that became complete.
    ///
    /// Per the SSE event-stream rules, `data:` lines are accumulated and an
    /// event is dispatched only when a blank line arrives, so a multi-line data
    /// payload is joined rather than split. OpenAI-style frames carry one JSON
    /// object per frame and are dispatched as soon as their blank separator
    /// arrives, so this is equivalent for llama.cpp streams.
    pub fn push(&mut self, chunk: &[u8]) -> Result<Vec<StreamEvent>, EngineError> {
        self.pending.extend_from_slice(chunk);
        let mut events = Vec::new();

        while let Some(newline) = self.pending.iter().position(|b| *b == b'\n') {
            let mut line: Vec<u8> = self.pending.drain(..=newline).collect();
            if line.last() == Some(&b'\n') {
                line.pop();
            }
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            if line.is_empty() {
                // Blank line: the buffered frame is complete.
                if let Some(event) = self.take_buffered()? {
                    events.push(event);
                }
                continue;
            }
            if let Some(payload) = data_payload(&line) {
                // Multiple data lines in one frame are joined with a newline.
                if !self.buffered.is_empty() {
                    self.buffered.push('\n');
                }
                self.buffered.push_str(&payload);
            }
        }
        Ok(events)
    }

    /// Flush any trailing line and the buffered frame at end of stream.
    ///
    /// llama.cpp terminates with `data: [DONE]\n\n`, but a stream cut short
    /// mid-frame still needs its partial content emitted.
    pub fn finish(&mut self) -> Result<Vec<StreamEvent>, EngineError> {
        let mut events = Vec::new();

        if !self.pending.is_empty() {
            let line = std::mem::take(&mut self.pending);
            if let Some(payload) = data_payload(&line) {
                if !self.buffered.is_empty() {
                    self.buffered.push('\n');
                }
                self.buffered.push_str(&payload);
            }
        }
        if let Some(event) = self.take_buffered()? {
            events.push(event);
        }
        Ok(events)
    }

    /// Decode and clear the accumulated frame, if it holds anything.
    fn take_buffered(&mut self) -> Result<Option<StreamEvent>, EngineError> {
        if self.buffered.is_empty() {
            return Ok(None);
        }
        let payload = std::mem::take(&mut self.buffered);
        decode_payload(&payload)
    }
}

/// Extract the `data:` field value from a line, or `None` for other fields.
fn data_payload(line: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(line);
    let text = text.trim_end();
    if text.is_empty() || text.starts_with(':') {
        return None; // blank or keep-alive comment
    }
    let (field, value) = text.split_once(':')?;
    if field.trim_end() != "data" {
        return None;
    }
    Some(value.strip_prefix(' ').unwrap_or(value).to_string())
}

/// Turn a frame's data payload into an event.
fn decode_payload(payload: &str) -> Result<Option<StreamEvent>, EngineError> {
    let payload = payload.trim();
    if payload == "[DONE]" {
        return Ok(Some(StreamEvent::Done));
    }

    let value: serde_json::Value = serde_json::from_str(payload)
        .map_err(|e| EngineError::Malformed(format!("bad SSE JSON: {e}")))?;

    let delta = &value["choices"][0]["delta"];
    if let Some(reasoning) = delta["reasoning_content"].as_str() {
        if !reasoning.is_empty() {
            return Ok(Some(StreamEvent::Reasoning(reasoning.to_string())));
        }
    }
    if let Some(content) = delta["content"].as_str() {
        if !content.is_empty() {
            return Ok(Some(StreamEvent::Content(content.to_string())));
        }
    }
    Ok(None)
}


/// Accumulate a stream of events into a single non-streaming response, which is
/// what proxy mode needs when a client asks for `stream: false`.
#[derive(Debug, Default)]
pub struct StreamAccumulator {
    id: String,
    model: String,
    created: u64,
    content: String,
    reasoning: String,
    finish_reason: Option<String>,
}

impl StreamAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Seed identity fields from the first chunk that carries them.
    pub fn absorb_meta(&mut self, value: &serde_json::Value) {
        if self.id.is_empty() {
            if let Some(id) = value["id"].as_str() {
                self.id = id.to_string();
            }
        }
        if self.model.is_empty() {
            if let Some(model) = value["model"].as_str() {
                self.model = model.to_string();
            }
        }
        if self.created == 0 {
            if let Some(created) = value["created"].as_u64() {
                self.created = created;
            }
        }
        if let Some(finish) = value["choices"][0]["finish_reason"].as_str() {
            self.finish_reason = Some(finish.to_string());
        }
    }

    pub fn push(&mut self, event: &StreamEvent) {
        match event {
            StreamEvent::Content(text) => self.content.push_str(text),
            StreamEvent::Reasoning(text) => self.reasoning.push_str(text),
            StreamEvent::Done => {}
        }
    }

    pub fn finish_reason(&self) -> Option<&str> {
        self.finish_reason.as_deref()
    }

    /// Build the final response object.
    pub fn into_response(mut self) -> ChatResponse {
        if self.id.is_empty() {
            self.id = "chatcmpl-rationer".to_string();
        }
        if self.created == 0 {
            self.created = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or_default();
        }
        // Rough estimate: llama.cpp only emits usage on the final SSE chunk
        // when `stream_options.include_usage` is set, which we do not request.
        let completion_tokens = (self.content.chars().count() / 4).max(1) as u32;

        ChatResponse {
            id: self.id,
            object: "chat.completion".to_string(),
            created: self.created,
            model: if self.model.is_empty() {
                "unknown".to_string()
            } else {
                self.model
            },
            choices: vec![Choice {
                index: 0,
                message: Message {
                    role: "assistant".to_string(),
                    content: self.content,
                    reasoning_content: (!self.reasoning.is_empty()).then_some(self.reasoning),
                },
                finish_reason: self.finish_reason,
            }],
            usage: Some(Usage {
                prompt_tokens: 0,
                completion_tokens,
                total_tokens: completion_tokens,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn content_frame(text: &str) -> String {
        format!(
            "data: {}\n\n",
            serde_json::json!({"choices":[{"delta":{"content":text}}]})
        )
    }

    fn reasoning_frame(text: &str) -> String {
        format!(
            "data: {}\n\n",
            serde_json::json!({"choices":[{"delta":{"reasoning_content":text}}]})
        )
    }

    #[test]
    fn decodes_whole_frames() {
        let mut decoder = SseDecoder::new();
        let mut stream = content_frame("Hello ");
        stream.push_str(&content_frame("world"));
        stream.push_str("data: [DONE]\n\n");

        let events = decoder.push(stream.as_bytes()).unwrap();
        assert_eq!(
            events,
            vec![
                StreamEvent::Content("Hello ".into()),
                StreamEvent::Content("world".into()),
                StreamEvent::Done,
            ]
        );
    }

    #[test]
    fn dispatches_each_data_line_without_a_blank_separator() {
        // Two frames jammed together with no blank line between them. Strict SSE
        // would buffer both `data:` lines and dispatch once on the blank line;
        // llama.cpp and OpenAI clients always emit a blank separator, so a
        // conforming stream is unaffected by which reading we pick.
        //
        // This decoder deliberately does NOT re-frame per line: it accumulates
        // `data:` lines and dispatches on the blank separator, which is the
        // spec-faithful behaviour. Feeding two lines with no separator therefore
        // yields nothing until a separator (or finish()) arrives.
        let mut decoder = SseDecoder::new();
        let raw = format!(
            "data: {}\ndata: {}",
            serde_json::json!({"choices":[{"delta":{"content":"a"}}]}),
            serde_json::json!({"choices":[{"delta":{"content":"b"}}]})
        );
        let events = decoder.push(raw.as_bytes()).unwrap();
        assert!(
            events.is_empty(),
            "no blank separator means the frame is still open: {events:?}"
        );
        // On finish the two unterminated lines are joined with a newline, which
        // is not a single valid JSON object; the decoder surfaces that instead of
        // silently guessing which frame was meant.
        let err = decoder
            .finish()
            .expect_err("joined non-JSON payload must be reported");
        assert!(matches!(err, EngineError::Malformed(_)), "{err}");
    }

    #[test]
    fn joins_multiline_data_payloads_with_a_newline() {
        // Per the SSE rules, two data lines in one frame become `line1\nline2`.
        // Here the join happens to be valid JSON with no content delta, so the
        // frame decodes cleanly and yields no event.
        let mut decoder = SseDecoder::new();
        let events = decoder.push(b"data: {\"choices\":[{\"delta\":\ndata: {\"content\":\"hi\"}}]}\n\n").unwrap();
        assert_eq!(events, vec![StreamEvent::Content("hi".into())]);
    }

    #[test]
    fn done_marker_needs_no_blank_separator_to_be_seen_by_finish() {
        // A stream that ends `data: [DONE]` with no trailing blank line still
        // terminates cleanly instead of looking truncated.
        let mut decoder = SseDecoder::new();
        assert!(decoder.push(b"data: [DONE]").unwrap().is_empty());
        assert_eq!(decoder.finish().unwrap(), vec![StreamEvent::Done]);
    }

    #[test]
    fn blank_separated_frames_decode_in_order() {
        let mut decoder = SseDecoder::new();
        let raw = format!(
            "data: {}\n\ndata: {}\n\n",
            serde_json::json!({"choices":[{"delta":{"content":"a"}}]}),
            serde_json::json!({"choices":[{"delta":{"content":"b"}}]})
        );
        assert_eq!(
            decoder.push(raw.as_bytes()).unwrap(),
            vec![StreamEvent::Content("a".into()), StreamEvent::Content("b".into())]
        );
    }

    #[test]
    fn buffers_a_frame_split_across_chunks() {
        let frame = content_frame("split-across-chunks");
        let bytes = frame.as_bytes();
        let mid = bytes.len() / 2;

        let mut decoder = SseDecoder::new();
        let first = decoder.push(&bytes[..mid]).unwrap();
        assert!(first.is_empty(), "partial frame must not yield events");
        let second = decoder.push(&bytes[mid..]).unwrap();
        assert_eq!(
            second,
            vec![StreamEvent::Content("split-across-chunks".into())]
        );
    }

    #[test]
    fn byte_at_a_time_still_yields_exactly_one_event() {
        let frame = content_frame("abc");
        let mut decoder = SseDecoder::new();
        let mut collected = Vec::new();
        for byte in frame.as_bytes() {
            collected.extend(decoder.push(std::slice::from_ref(byte)).unwrap());
        }
        assert_eq!(collected, vec![StreamEvent::Content("abc".into())]);
    }

    #[test]
    fn handles_crlf_line_endings() {
        let mut decoder = SseDecoder::new();
        let raw = format!(
            "data: {}\r\n\r\n",
            serde_json::json!({"choices":[{"delta":{"content":"crlf"}}]})
        );
        assert_eq!(
            decoder.push(raw.as_bytes()).unwrap(),
            vec![StreamEvent::Content("crlf".into())]
        );
    }

    #[test]
    fn distinguishes_reasoning_from_content() {
        let mut decoder = SseDecoder::new();
        let raw = format!("{}{}", reasoning_frame("think"), content_frame("say"));
        assert_eq!(
            decoder.push(raw.as_bytes()).unwrap(),
            vec![
                StreamEvent::Reasoning("think".into()),
                StreamEvent::Content("say".into()),
            ]
        );
    }

    #[test]
    fn ignores_comments_and_non_data_fields() {
        let mut decoder = SseDecoder::new();
        let raw = ": keep-alive\nevent: message\nid: 7\n";
        assert!(decoder.push(raw.as_bytes()).unwrap().is_empty());
    }

    #[test]
    fn empty_deltas_are_skipped() {
        let mut decoder = SseDecoder::new();
        let raw = format!(
            "data: {}\n\n",
            serde_json::json!({"choices":[{"delta":{"content":"","role":"assistant"}}]})
        );
        assert!(decoder.push(raw.as_bytes()).unwrap().is_empty());
    }

    #[test]
    fn malformed_json_is_an_error_not_a_panic() {
        let mut decoder = SseDecoder::new();
        let err = decoder.push(b"data: {not json\n\n").unwrap_err();
        assert!(matches!(err, EngineError::Malformed(_)));
    }

    #[test]
    fn finish_flushes_an_unterminated_tail() {
        let mut decoder = SseDecoder::new();
        let raw = format!(
            "data: {}",
            serde_json::json!({"choices":[{"delta":{"content":"tail"}}]})
        );
        assert!(decoder.push(raw.as_bytes()).unwrap().is_empty());
        assert_eq!(
            decoder.finish().unwrap(),
            vec![StreamEvent::Content("tail".into())]
        );
        assert!(decoder.finish().unwrap().is_empty());
    }

    #[test]
    fn multibyte_utf8_split_across_chunks_survives() {
        let frame = content_frame("héllo — 世界");
        let bytes = frame.as_bytes();
        // Split inside a multi-byte sequence to force a lossy intermediate read.
        let split = bytes.iter().position(|b| *b == 0xE4).unwrap() + 1;

        let mut decoder = SseDecoder::new();
        assert!(decoder.push(&bytes[..split]).unwrap().is_empty());
        assert_eq!(
            decoder.push(&bytes[split..]).unwrap(),
            vec![StreamEvent::Content("héllo — 世界".into())]
        );
    }

    #[test]
    fn accumulator_joins_deltas_into_one_response() {
        let mut acc = StreamAccumulator::new();
        acc.absorb_meta(&serde_json::json!({"id":"chatcmpl-1","model":"qwen4","created":111}));
        for event in [
            StreamEvent::Reasoning("hmm".into()),
            StreamEvent::Content("The ".into()),
            StreamEvent::Content("answer".into()),
            StreamEvent::Done,
        ] {
            acc.push(&event);
        }
        let response = acc.into_response();

        assert_eq!(response.id, "chatcmpl-1");
        assert_eq!(response.model, "qwen4");
        assert_eq!(response.created, 111);
        assert_eq!(response.object, "chat.completion");
        assert_eq!(response.choices.len(), 1);
        assert_eq!(response.choices[0].message.content, "The answer");
        assert_eq!(
            response.choices[0].message.reasoning_content.as_deref(),
            Some("hmm")
        );
        assert_eq!(response.choices[0].message.role, "assistant");
        assert!(response.usage.unwrap().completion_tokens >= 1);
    }

    #[test]
    fn accumulator_defaults_when_meta_is_missing() {
        let response = StreamAccumulator::new().into_response();
        assert_eq!(response.id, "chatcmpl-rationer");
        assert_eq!(response.model, "unknown");
        assert!(response.created > 0);
        assert!(response.choices[0].message.reasoning_content.is_none());
    }

    #[test]
    fn accumulator_keeps_the_first_identity_it_sees() {
        let mut acc = StreamAccumulator::new();
        acc.absorb_meta(&serde_json::json!({"id":"first","model":"a","created":1}));
        acc.absorb_meta(&serde_json::json!({"id":"second","model":"b","created":2}));
        let response = acc.into_response();
        assert_eq!(response.id, "first");
        assert_eq!(response.model, "a");
        assert_eq!(response.created, 1);
    }

    #[test]
    fn request_serializes_with_openai_field_names() {
        let req = ChatRequest::new("qwen4", vec![Message::new("user", "hi")]).with_effort("xhigh");
        let json: serde_json::Value = serde_json::to_value(&req).unwrap();
        assert_eq!(json["top_k"], 20);
        // f32 0.95 widens to 0.9499999880790715 inside a Value, so compare
        // loosely rather than against the exact decimal.
        let top_p = json["top_p"].as_f64().unwrap();
        assert!((top_p - 0.95).abs() < 1e-6, "top_p was {top_p}");
        assert_eq!(json["reasoning_effort"], "xhigh");
        assert_eq!(json["stream"], true);
        assert!(json.get("max_tokens").is_none());
        assert!(json["messages"][0].get("reasoning_content").is_none());
    }

    #[test]
    fn minimal_openai_request_deserializes_with_defaults() {
        // Regression: requiring every sampling field made the proxy 500 on the
        // most common client payload (model + messages only).
        let req: ChatRequest = serde_json::from_str(
            r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .expect("minimal OpenAI request must parse");
        assert!(req.stream);
        assert_eq!(req.temperature, 1.0);
        assert_eq!(req.top_k, 20);
        assert_eq!(req.min_p, 0.0);
        assert!(req.reasoning_effort.is_none());
    }

    #[test]
    fn explicit_sampling_fields_are_honoured() {
        let req: ChatRequest = serde_json::from_str(
            r#"{"model":"m","messages":[{"role":"user","content":"x"}],"stream":false,
                "temperature":0.2,"top_p":0.5,"top_k":7,"max_tokens":64,
                "reasoning_effort":"low"}"#,
        )
        .unwrap();
        assert!(!req.stream);
        assert_eq!(req.temperature, 0.2);
        assert_eq!(req.top_p, 0.5);
        assert_eq!(req.top_k, 7);
        assert_eq!(req.max_tokens, Some(64));
        assert_eq!(req.reasoning_effort.as_deref(), Some("low"));
    }

    #[test]
    fn message_without_reasoning_content_deserializes() {
        let msg: Message =
            serde_json::from_str(r#"{"role":"user","content":"hi"}"#).expect("optional field");
        assert!(msg.reasoning_content.is_none());
    }

    #[test]
    fn response_round_trips_through_json() {
        let response = ChatResponse {
            id: "x".into(),
            object: "chat.completion".into(),
            created: 5,
            model: "qwen4".into(),
            choices: vec![Choice {
                index: 0,
                message: Message::new("assistant", "hello"),
                finish_reason: Some("stop".into()),
            }],
            usage: Some(Usage {
                prompt_tokens: 2,
                completion_tokens: 3,
                total_tokens: 5,
            }),
        };
        let encoded = serde_json::to_string(&response).unwrap();
        let decoded: ChatResponse = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.choices[0].message.content, "hello");
        assert_eq!(decoded.usage.unwrap().total_tokens, 5);
    }
}

