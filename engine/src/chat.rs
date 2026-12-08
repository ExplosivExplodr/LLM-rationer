//! The interactive terminal REPL.
//!
//! Turn execution is separated from terminal I/O: [`ChatSession::run_turn`]
//! takes a history and an [`Output`] sink, so the loop can be exercised in tests
//! with a capturing sink instead of a pty.

use std::io::{self, BufRead, Read};
use std::time::Instant;

use crate::api::{ChatRequest, Message, StreamEvent, SseDecoder};
use crate::config::{self, EngineConfig};
use crate::error::EngineError;
use crate::render::{self, Output};
use crate::telemetry;
use crate::tiers::{TelemetrySnapshot, TierPlan, LOW_RAM_TIP_THRESHOLD_MB};

/// Model name advertised on the wire.
const MODEL_NAME: &str = "qwen4";

/// Result of one completed turn.
#[derive(Debug, Clone, Default)]
pub struct TurnStats {
    pub token_count: usize,
    pub tokens_per_second: f64,
    pub l3_miss_mb: f64,
    pub reply_len: usize,
    /// Set when the request or the stream failed; the reply was discarded.
    pub error: Option<String>,
}

/// Mutable conversation state plus the settings each turn needs.
pub struct ChatSession<'a> {
    config: &'a EngineConfig,
    client: &'a reqwest::blocking::Client,
    out: &'a mut dyn Output,
    history: Vec<Message>,
    effort: String,
}

impl<'a> ChatSession<'a> {
    pub fn new(
        config: &'a EngineConfig,
        client: &'a reqwest::blocking::Client,
        out: &'a mut dyn Output,
        plan: &TierPlan,
    ) -> Self {
        let mut session = ChatSession {
            config,
            client,
            out,
            history: Vec::new(),
            effort: config.effort.clone(),
        };
        session.banner(plan);
        session
    }

    fn banner(&mut self, plan: &TierPlan) {
        self.out.line("=== AI-MODEL-RATIONER (3-TIER ENGINE) ===");
        self.out.line(&plan.describe());
        self.out.line(&format!("Thinking effort: {}", self.effort));
        if plan.ram_avail_mb < LOW_RAM_TIP_THRESHOLD_MB {
            self.out.line(&format!(
                "TIP: RAM is currently {} MB. Closing a browser frees several GB of L2 expert cache.",
                plan.ram_avail_mb
            ));
        }
        self.out.line("");
        self.out
            .line("Commands: /effort low|medium|high|xhigh | /tiers | /clear | /quit");
    }

    /// Read-evaluate loop over a reader (stdin in production, a cursor in tests).
    pub fn run(&mut self, input: impl io::Read) {
        let mut reader = io::BufReader::new(input);
        loop {
            self.out.token("\nYou> ");
            self.out.flush();

            let mut raw = String::new();
            match reader.read_line(&mut raw) {
                Ok(0) => break, // EOF
                Ok(_) => {}
                Err(e) => {
                    self.out.line(&format!("[Error] stdin read failed: {e}"));
                    break;
                }
            }

            let prompt = raw.trim();
            if prompt.is_empty() {
                continue;
            }
            if prompt == "/quit" {
                break;
            }
            if self.handle_command(prompt) {
                continue;
            }

            self.history.push(Message::new("user", prompt));
            let stats = self.run_turn();
            if let Some(err) = &stats.error {
                // Roll the user turn back so a retry does not duplicate it.
                self.history.pop();
                self.out.line(&format!("\n[Error] {err}"));
            }
        }
        self.out.flush();
    }

    /// Handle a slash command. Returns true when the input was a command.
    fn handle_command(&mut self, input: &str) -> bool {
        match input {
            "/clear" => {
                self.history.clear();
                self.out.line("[Context cleared]");
                true
            }
            "/tiers" => {
                let snap = TelemetrySnapshot::capture();
                self.out.line(&format!(
                    "[Telemetry] L1 VRAM free: {} MB | L2 RAM avail: {} MB",
                    snap.vram_free_mb, snap.ram_avail_mb
                ));
                true
            }
            other => {
                let Some(effort) = other.strip_prefix("/effort") else {
                    if other.starts_with('/') {
                        self.out.line(&format!("[Unknown command] {other}"));
                        return true;
                    }
                    return false;
                };
                let effort = effort.trim();
                if !effort.is_empty() {
                    self.effort = config::normalize_effort(effort);
                }
                self.out.line(&format!("[Thinking effort: {}]", self.effort));
                true
            }
        }
    }

    /// Send the history and stream the reply into the sink.
    pub fn run_turn(&mut self) -> TurnStats {
        let request = ChatRequest::new(MODEL_NAME, self.history.clone())
            .with_effort(self.effort.clone());

        let sectors_before = telemetry::disk_read_bytes();
        let started = Instant::now();
        let mut first_token_at: Option<Instant> = None;
        let mut stats = TurnStats::default();
        let mut reply = String::new();
        let mut reasoning = String::new();
        let mut in_reasoning = false;

        let streamed = self
            .client
            .post(self.config.chat_completions_url())
            .json(&request)
            .send()
            .map_err(EngineError::from)
            .and_then(|response| {
                stream_into(
                    response,
                    &mut stats,
                    &mut reply,
                    &mut reasoning,
                    &mut in_reasoning,
                    &mut first_token_at,
                    self.out,
                )
            });

        if in_reasoning {
            self.out.reasoning_end();
        }
        self.out.flush();

        if let Err(e) = streamed {
            stats.error = Some(e.to_string());
            return stats;
        }

        let snapshot =
            TelemetrySnapshot::with_l3_traffic(sectors_before, telemetry::disk_read_bytes());
        stats.l3_miss_mb = snapshot.l3_miss_mb();
        stats.reply_len = reply.chars().count();

        let elapsed = started.elapsed().as_secs_f64();
        stats.tokens_per_second = render::tokens_per_second(stats.token_count, elapsed);

        self.out.line(&render::stats_line(
            stats.tokens_per_second,
            stats.token_count,
            stats.l3_miss_mb,
            snapshot.vram_free_mb,
            snapshot.ram_avail_mb,
        ));

        self.history.push(Message {
            role: "assistant".into(),
            content: reply,
            reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
        });
        stats
    }

    /// The conversation so far.
    pub fn history(&self) -> &[Message] {
        &self.history
    }

    /// Current reasoning effort.
    pub fn effort(&self) -> &str {
        &self.effort
    }
}

/// Drain an upstream response into the sink until DONE or EOF.
///
/// Split out of [`ChatSession::run_turn`] so the error type is explicit; the
/// inline version inferred `reqwest::Error` from `.send()` and could not carry
/// the decoder's own [`EngineError`].
#[allow(clippy::too_many_arguments)]
fn stream_into(
    response: reqwest::blocking::Response,
    stats: &mut TurnStats,
    reply: &mut String,
    reasoning: &mut String,
    in_reasoning: &mut bool,
    first_token_at: &mut Option<Instant>,
    out: &mut dyn Output,
) -> Result<(), EngineError> {
    let mut decoder = SseDecoder::new();
    let mut stream = response;
    let mut buffer = [0u8; 8192];
    let mut finished = false;

    while !finished {
        let read = stream.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        for event in decoder.push(&buffer[..read])? {
            if event == StreamEvent::Done {
                finished = true;
                break;
            }
            if first_token_at.is_none() {
                *first_token_at = Some(Instant::now());
            }
            stats.token_count += 1;
            render_event(event, reply, reasoning, in_reasoning, out);
        }
    }

    if !finished {
        // Upstream closed without a DONE sentinel; flush the tail.
        for event in decoder.finish()? {
            stats.token_count += 1;
            render_event(event, reply, reasoning, in_reasoning, out);
        }
    }
    Ok(())
}

/// Write one decoded event to the sink, accumulating the reply text.
fn render_event(
    event: StreamEvent,
    reply: &mut String,
    reasoning: &mut String,
    in_reasoning: &mut bool,
    out: &mut dyn Output,
) {
    match event {
        StreamEvent::Reasoning(text) => {
            if !*in_reasoning {
                *in_reasoning = true;
                out.reasoning_start();
            }
            reasoning.push_str(&text);
            out.token(&text);
        }
        StreamEvent::Content(text) => {
            if *in_reasoning {
                *in_reasoning = false;
                out.reasoning_end();
            }
            reply.push_str(&text);
            out.token(&text);
        }
        StreamEvent::Done => {}
    }
}

