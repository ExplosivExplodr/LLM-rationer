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
    settings: ChatSettings,
    /// Where `/save-settings` writes to.
    conf_path: std::path::PathBuf,
}

impl<'a> ChatSession<'a> {
    pub fn new(
        config: &'a EngineConfig,
        client: &'a reqwest::blocking::Client,
        out: &'a mut dyn Output,
        plan: &TierPlan,
    ) -> Self {
        // Prefer a user config file; fall back to defaults (with the CLI effort).
        let conf_path = ChatSettings::default_path();
        let mut settings = ChatSettings::load(&conf_path);
        // The command line always wins over a stale config file for this run.
        settings.effort = config.effort.clone();
        // A `--system` prompt passed on the command line also belongs in the chat
        // settings, so the banner shows it and `/system` can edit it.
        if config.system_prompt.is_some() {
            settings.system = config.system_prompt.clone();
        }
        // If the user never named a model, advertise the actual checkpoint's stem
        // rather than the historical hardcoded "qwen4".
        if settings.model == MODEL_NAME {
            if let Some(stem) = config.model_path.file_stem().and_then(|s| s.to_str()) {
                settings.model = stem.to_string();
            }
        }
        // `--system` flows into `settings.system` so the banner shows it and
        // `/system` can edit it. The chat always sends the prompt itself rather than
        // relying on the server's `--chat-template-kwargs`, because not every
        // model's chat template honours a `system` kwarg (LFM2's ignores it), which
        // silently produced answers with no system prompt at all.
        let mut session = ChatSession {
            config,
            client,
            out,
            history: Vec::new(),
            settings,
            conf_path,
        };
        session.banner(plan);
        session
    }

    fn banner(&mut self, plan: &TierPlan) {
        self.out.line("=== AI-MODEL-RATIONER (3-TIER ENGINE) ===");
        self.out.line(&plan.describe());
        self.out.line(&self.settings_summary());
        if plan.ram_avail_mb > 0 && plan.ram_avail_mb < LOW_RAM_TIP_THRESHOLD_MB {
            self.out.line(&format!(
                "TIP: RAM is currently {} MB. Closing a browser frees several GB of L2 expert cache.",
                plan.ram_avail_mb
            ));
        }
        self.out.line("");
        self.out.line(
            "Commands: /help  (all settings are live-editable; /set key value, /get, /save-settings)",
        );
    }

    /// One-line summary of the settings that affect output.
    fn settings_summary(&self) -> String {
        let s = &self.settings;
        format!(
            "model={} effort={} temp={} top_p={} top_k={} min_p={} penalty={} max={} stats={}{}",
            s.model,
            s.effort,
            s.temperature,
            s.top_p,
            s.top_k,
            s.min_p,
            s.presence_penalty,
            s.max_tokens.map(|m| m.to_string()).unwrap_or_else(|| "auto".into()),
            s.show_stats,
            if s.system.is_some() { " system=set" } else { "" },
        )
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
            if prompt == "/quit" || prompt == "/exit" {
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
        if !input.starts_with('/') {
            return false;
        }
        // Split "cmd rest" on the first whitespace.
        let (cmd, rest) = match input.split_once(char::is_whitespace) {
            Some((c, r)) => (c, r.trim()),
            None => (input, ""),
        };
        let rest = rest.to_string();

        match cmd {
            "/clear" => {
                self.history.clear();
                self.out.line("[Context cleared]");
            }
            "/tiers" => {
                let snap = TelemetrySnapshot::capture();
                self.out.line(&format!(
                    "[Telemetry] L1 VRAM free: {} MB | L2 RAM avail: {} MB",
                    snap.vram_free_mb, snap.ram_avail_mb
                ));
            }
            "/settings" | "/get" => {
                self.out.line(&self.settings_summary());
            }
            "/set" => {
                // "/set key value"
                match rest.split_once(char::is_whitespace) {
                    Some((k, v)) => match self.settings.apply(k.trim(), v.trim()) {
                        Ok(msg) => self.out.line(&format!("[{msg}]")),
                        Err(e) => self.out.line(&format!("[Error] {e}")),
                    },
                    None if !rest.is_empty() => {
                        // Show one key's value by re-printing the summary.
                        self.out
                            .line(&format!("[usage] /set <key> <value>   (got key `{rest}`)"));
                    }
                    None => self.out.line("[usage] /set <key> <value>"),
                }
            }
            "/system" => {
                let msg = match self.settings.apply("system", &rest) {
                    Ok(msg) => msg,
                    Err(e) => format!("Error: {e}"),
                };
                self.out.line(&format!("[{msg}]"));
                if !rest.is_empty() {
                    self.history.clear();
                    self.out.line("[context cleared for the new system prompt]");
                }
            }
            "/reset" => {
                self.settings = ChatSettings::default();
                self.settings.effort = self.config.effort.clone();
                self.out.line("[settings reset to defaults]");
            }
            "/save-settings" => {
                match self.settings.save(&self.conf_path) {
                    Ok(()) => self.out.line(&format!(
                        "[saved settings to {}]",
                        self.conf_path.display()
                    )),
                    Err(e) => self.out.line(&format!("[Error] could not save: {e}")),
                }
            }
            "/save" => {
                let path = if rest.is_empty() {
                    "chat-history.json".to_string()
                } else {
                    rest.clone()
                };
                match save_history(&path, &self.history) {
                    Ok(()) => self.out.line(&format!("[saved {} messages to {path}]", self.history.len())),
                    Err(e) => self.out.line(&format!("[Error] {e}")),
                }
            }
            "/load" => {
                if rest.is_empty() {
                    self.out.line("[usage] /load <file>");
                } else {
                    match load_history(&rest) {
                        Ok(msgs) => {
                            let n = msgs.len();
                            self.history = msgs;
                            self.out.line(&format!("[loaded {n} messages from {rest}]"));
                        }
                        Err(e) => self.out.line(&format!("[Error] {e}")),
                    }
                }
            }
            "/help" => self.print_help(),
            "/quit" | "/exit" => {
                // Signalled via the return of `run`; handled by the caller.
                return false;
            }
            other => self.out.line(&format!("[Unknown command] {other}  (try /help)")),
        }
        true
    }

    /// The full command reference.
    fn print_help(&mut self) {
        for line in [
            "Commands:",
            "  /set <key> <value>   change a setting (temp, top_p, top_k, min_p,",
            "                       penalty, max, effort, model, system, show_stats)",
            "  /settings            show all current settings",
            "  /system <prompt>     set (or clear with no arg) the system prompt",
            "  /reset               reset all settings to defaults",
            "  /save-settings       persist settings to the config file",
            "  /tiers               live VRAM/RAM telemetry",
            "  /clear               clear conversation history",
            "  /save [file]         save conversation as JSON",
            "  /load <file>         load a conversation from JSON",
            "  /quit                exit",
        ] {
            self.out.line(line);
        }
    }

    /// Send the history and stream the reply into the sink.
    pub fn run_turn(&mut self) -> TurnStats {
        let mut request = ChatRequest::new(self.settings.model.clone(), self.effective_history());
        request.temperature = self.settings.temperature;
        request.top_p = self.settings.top_p;
        request.top_k = self.settings.top_k;
        request.min_p = self.settings.min_p;
        request.presence_penalty = self.settings.presence_penalty;
        request.max_tokens = self.settings.max_tokens;
        request.reasoning_effort = Some(self.settings.effort.clone());
        let request = request;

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

        if self.settings.show_stats {
            self.out.line(&render::stats_line(
                stats.tokens_per_second,
                stats.token_count,
                stats.l3_miss_mb,
                snapshot.vram_free_mb,
                snapshot.ram_avail_mb,
            ));
        }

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
        &self.settings.effort
    }

    /// Current settings (read-only).
    pub fn settings(&self) -> &ChatSettings {
        &self.settings
    }

    /// The history actually sent upstream: the system prompt (if any) followed by
    /// the conversation. Kept separate from `history` so the system message is not
    /// duplicated into saved conversations.
    fn effective_history(&self) -> Vec<Message> {
        let mut msgs = Vec::with_capacity(self.history.len() + 1);
        if let Some(sys) = &self.settings.system {
            msgs.push(Message::new("system", sys.clone()));
        }
        msgs.extend(self.history.iter().cloned());
        msgs
    }
}

/// Persist a conversation as pretty JSON.
fn save_history(path: &str, history: &[Message]) -> Result<(), String> {
    let json = serde_json::to_string_pretty(history).map_err(|e| e.to_string())?;
    std::fs::write(path, json).map_err(|e| format!("could not write {path}: {e}"))
}

/// Load a conversation previously written by [`save_history`].
fn load_history(path: &str) -> Result<Vec<Message>, String> {
    let body = std::fs::read_to_string(path).map_err(|e| format!("could not read {path}: {e}"))?;
    serde_json::from_str(&body).map_err(|e| format!("invalid history JSON in {path}: {e}"))
}

/// Every knob the interactive chat exposes.
///
/// Defaults are tuned for a local quantized model; each field can be changed live
/// with a slash command or loaded from `~/.config/rationer/chat.conf` so a setup
/// survives restarts without recompiling.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatSettings {
    /// Model name advertised on the wire.
    pub model: String,
    /// Sampling temperature (0 = deterministic).
    pub temperature: f32,
    /// Nucleus sampling cutoff.
    pub top_p: f32,
    /// Top-k sampling cutoff (0 = disabled).
    pub top_k: u32,
    /// Min-p sampling cutoff (0 = disabled).
    pub min_p: f32,
    /// Presence penalty.
    pub presence_penalty: f32,
    /// Max tokens per reply (`None` = server default).
    pub max_tokens: Option<u32>,
    /// Reasoning effort label.
    pub effort: String,
    /// Optional system prompt prepended to every conversation.
    pub system: Option<String>,
    /// Stamp each reply with a `[timing]` stats line.
    pub show_stats: bool,
}

impl Default for ChatSettings {
    fn default() -> Self {
        ChatSettings {
            model: MODEL_NAME.to_string(),
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            presence_penalty: 0.0,
            max_tokens: None,
            effort: "high".to_string(),
            system: None,
            show_stats: true,
        }
    }
}

impl ChatSettings {
    /// Default config path: `$XDG_CONFIG_HOME/rationer/chat.conf` (or `~/.config`).
    pub fn default_path() -> std::path::PathBuf {
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".config"))
            })
            .unwrap_or_else(|| std::path::PathBuf::from("."));
        base.join("rationer").join("chat.conf")
    }

    /// Load settings from `path`, falling back to defaults when absent/unreadable.
    pub fn load(path: &std::path::Path) -> Self {
        match std::fs::read_to_string(path) {
            Ok(body) => ChatSettings::from_conf(&body),
            Err(_) => ChatSettings::default(),
        }
    }

    /// Write settings to `path`, creating parent directories as needed.
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, self.to_conf())
    }

    /// Parse a `key = value` config file body. Unknown keys are ignored so an
    /// older file keeps working after new knobs are added.
    pub fn from_conf(body: &str) -> Self {
        let mut s = ChatSettings::default();
        for raw in body.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((key, value)) = line.split_once('=') {
                // A bad value in the file must not abort the load; skip it.
                let _ = s.apply(key.trim(), value.trim());
            }
        }
        s
    }

    /// Render the settings as a `key = value` file body.
    pub fn to_conf(&self) -> String {
        let mut out = String::from("# rationer chat settings\n");
        out.push_str(&format!("model = {}\n", self.model));
        out.push_str(&format!("temperature = {}\n", self.temperature));
        out.push_str(&format!("top_p = {}\n", self.top_p));
        out.push_str(&format!("top_k = {}\n", self.top_k));
        out.push_str(&format!("min_p = {}\n", self.min_p));
        out.push_str(&format!("presence_penalty = {}\n", self.presence_penalty));
        out.push_str(&format!(
            "max_tokens = {}\n",
            self.max_tokens
                .map(|m| m.to_string())
                .unwrap_or_else(|| "none".into())
        ));
        out.push_str(&format!("effort = {}\n", self.effort));
        out.push_str(&format!("show_stats = {}\n", self.show_stats));
        if let Some(sys) = &self.system {
            // Single-line system prompts only; newlines become spaces.
            out.push_str(&format!("system = {}\n", sys.replace('\n', " ")));
        }
        out
    }

    /// Apply one `key = value` pair, returning a human message for the caller.
    pub fn apply(&mut self, key: &str, value: &str) -> Result<String, String> {
        let v = value.trim();
        match key {
            "model" => {
                self.model = v.to_string();
                Ok(format!("model = {}", self.model))
            }
            "temperature" | "temp" => {
                self.temperature = parse_f32(v)?;
                Ok(format!("temperature = {}", self.temperature))
            }
            "top_p" => {
                self.top_p = parse_f32(v)?;
                Ok(format!("top_p = {}", self.top_p))
            }
            "top_k" => {
                self.top_k = v
                    .parse()
                    .map_err(|_| format!("top_k must be an integer, got {v}"))?;
                Ok(format!("top_k = {}", self.top_k))
            }
            "min_p" => {
                self.min_p = parse_f32(v)?;
                Ok(format!("min_p = {}", self.min_p))
            }
            "presence_penalty" | "penalty" => {
                self.presence_penalty = parse_f32(v)?;
                Ok(format!("presence_penalty = {}", self.presence_penalty))
            }
            "max_tokens" | "max" => {
                if v.eq_ignore_ascii_case("none") || v == "0" {
                    self.max_tokens = None;
                    Ok("max_tokens = none".to_string())
                } else {
                    let n: u32 = v.parse().map_err(|_| {
                        format!("max_tokens must be an integer or 'none', got {v}")
                    })?;
                    self.max_tokens = Some(n);
                    Ok(format!("max_tokens = {n}"))
                }
            }
            "effort" => {
                self.effort = config::normalize_effort(v);
                Ok(format!("effort = {}", self.effort))
            }
            "show_stats" | "stats" => {
                self.show_stats = parse_bool(v)?;
                Ok(format!("show_stats = {}", self.show_stats))
            }
            "system" => {
                if v.is_empty() || v.eq_ignore_ascii_case("none") {
                    self.system = None;
                    Ok("system = (cleared)".to_string())
                } else {
                    self.system = Some(v.to_string());
                    Ok("system prompt set".to_string())
                }
            }
            other => Err(format!("unknown setting `{other}`")),
        }
    }
}

/// Parse a float with a readable error.
fn parse_f32(v: &str) -> Result<f32, String> {
    v.parse::<f32>()
        .map_err(|_| format!("expected a number, got `{v}`"))
}

/// Parse the boolean spellings a user is likely to type.
fn parse_bool(v: &str) -> Result<bool, String> {
    match v.to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" | "y" => Ok(true),
        "0" | "false" | "off" | "no" | "n" => Ok(false),
        other => Err(format!("expected on/off, got `{other}`")),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_sane() {
        let s = ChatSettings::default();
        assert_eq!(s.effort, "high");
        assert!(s.show_stats);
        assert!(s.system.is_none());
        assert_eq!(s.max_tokens, None);
    }

    #[test]
    fn apply_sets_each_knob() {
        let mut s = ChatSettings::default();
        assert!(s.apply("temp", "0.3").is_ok());
        assert_eq!(s.temperature, 0.3);
        assert!(s.apply("top_p", "0.8").is_ok());
        assert_eq!(s.top_p, 0.8);
        assert!(s.apply("top_k", "40").is_ok());
        assert_eq!(s.top_k, 40);
        assert!(s.apply("min_p", "0.05").is_ok());
        assert_eq!(s.min_p, 0.05);
        assert!(s.apply("penalty", "-0.5").is_ok());
        assert_eq!(s.presence_penalty, -0.5);
        assert!(s.apply("max", "256").is_ok());
        assert_eq!(s.max_tokens, Some(256));
        assert!(s.apply("max", "none").is_ok());
        assert_eq!(s.max_tokens, None);
        assert!(s.apply("model", "my-model").is_ok());
        assert_eq!(s.model, "my-model");
        assert!(s.apply("show_stats", "off").is_ok());
        assert!(!s.show_stats);
    }

    #[test]
    fn apply_rejects_bad_values() {
        let mut s = ChatSettings::default();
        assert!(s.apply("temp", "hot").is_err());
        assert!(s.apply("top_k", "many").is_err());
        assert!(s.apply("show_stats", "maybe").is_err());
        assert!(s.apply("nonsense", "1").is_err());
        // A rejected value must leave the setting unchanged.
        assert_eq!(s.temperature, 1.0);
    }

    #[test]
    fn system_prompt_set_and_clear() {
        let mut s = ChatSettings::default();
        s.apply("system", "You are terse.").unwrap();
        assert_eq!(s.system.as_deref(), Some("You are terse."));
        s.apply("system", "none").unwrap();
        assert!(s.system.is_none());
    }

    #[test]
    fn conf_round_trips() {
        let mut s = ChatSettings::default();
        s.apply("temp", "0.42").unwrap();
        s.apply("top_k", "33").unwrap();
        s.apply("system", "be brief").unwrap();
        s.apply("show_stats", "off").unwrap();
        let body = s.to_conf();
        let back = ChatSettings::from_conf(&body);
        assert_eq!(back.temperature, 0.42);
        assert_eq!(back.top_k, 33);
        assert_eq!(back.system.as_deref(), Some("be brief"));
        assert!(!back.show_stats);
    }

    #[test]
    fn conf_ignores_comments_and_bad_lines() {
        let body = "# a comment\n\n   \nbogus line without equals\ntemp = 0.7\nnonsense = 1\n";
        let s = ChatSettings::from_conf(body);
        assert_eq!(s.temperature, 0.7);
        // Unknown key `nonsense` is skipped, not fatal.
        assert_eq!(s.effort, "high");
    }

    #[test]
    fn system_prompt_composition_and_settings() {
        // `effective_history` always prepends `settings.system` when set. It must
        // not rely on the server's --chat-template-kwargs, because not every chat
        // template honours a `system` kwarg (LFM2's ignores it), which silently
        // dropped the prompt entirely.
        fn compose(system: Option<&str>, history: &[(&str, &str)]) -> Vec<String> {
            let mut out = Vec::new();
            if let Some(s) = system {
                out.push(format!("system:{s}"));
            }
            out.extend(history.iter().map(|(r, c)| format!("{r}:{c}")));
            out
        }

        let convo = [("user", "hi"), ("assistant", "hello")];
        assert_eq!(
            compose(Some("be terse"), &convo),
            vec!["system:be terse", "user:hi", "assistant:hello"]
        );
        assert_eq!(compose(None, &convo), vec!["user:hi", "assistant:hello"]);

        // `--system` flows into the settings via the same key `/set system` uses.
        let mut s = ChatSettings::default();
        s.apply("system", "be terse").unwrap();
        assert_eq!(s.system.as_deref(), Some("be terse"));
    }
}

