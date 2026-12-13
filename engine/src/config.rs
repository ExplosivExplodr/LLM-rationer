//! Command line parsing and the knobs both run modes share.

use std::path::PathBuf;
use std::time::Duration;

use crate::error::EngineError;

/// Port `llama-server` listens on when not overridden.
pub const DEFAULT_PORT: u16 = 8089;
/// Context window requested from `llama-server`.
const CONTEXT_TOKENS: &str = "8192";
/// Per-request timeout applied to the upstream client.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
/// Pause between readiness probes while the model loads.
const READINESS_INTERVAL: Duration = Duration::from_millis(500);
/// Give up waiting for the server after this long.
const READINESS_DEADLINE: Duration = Duration::from_secs(900);

/// Which run mode the binary was asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Interactive terminal chat (the original behaviour).
    Chat,
    /// OpenAI-compatible HTTP proxy in front of `llama-server`.
    Proxy,
}

/// Everything the engine needs to run, resolved from argv.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineConfig {
    /// Path to the `llama-server` executable.
    pub server_bin: PathBuf,
    /// Path to the `.gguf` model file.
    pub model_path: PathBuf,
    /// Reasoning effort: `low`, `medium`, `high` or `xhigh`.
    pub effort: String,
    /// Port `llama-server` listens on.
    pub port: u16,
    /// Port the proxy binds to in proxy mode.
    pub proxy_listen_port: u16,
    /// Run mode.
    pub mode: Mode,
    /// Skip the L2 page-cache pre-warm pass.
    pub no_prewarm: bool,
    /// Do not spawn a server; assume one is already reachable.
    pub external_server: bool,
    /// Print the derived `llama-server` arguments and exit without launching.
    pub print_args: bool,
    /// LoRA adapter GGUF paths (each optionally with `:scale`), passed to `--lora`.
    pub loras: Vec<String>,
    /// System prompt applied server-side via `--chat-template-kwargs`, so every
    /// client (proxy and chat) gets it. `None` when unset.
    pub system_prompt: Option<String>,
    /// Explicit context size, overriding the planner's choice.
    pub ctx_override: Option<u32>,
    /// Explicit `--n-cpu-moe` value, overriding the planner's arithmetic.
    pub n_cpu_moe_override: Option<u32>,
    /// Speculative decoding type (`ngram-simple`, `draft-mtp`, `none`, ...).
    pub spec_type: Option<String>,
    /// Draft/MTP model path for speculative decoding (`-md`).
    pub spec_draft_model: Option<String>,
    /// Tokens to draft ahead (`--spec-draft-n-max`).
    pub spec_draft_n_max: Option<u32>,
    /// Test seam: overrides [`READINESS_DEADLINE`] when set.
    readiness_override: Option<Duration>,
}

impl EngineConfig {
    /// Parse the supported argument forms.
    ///
    /// ```text
    /// engine [--proxy] [--port N] [--listen N] [--no-prewarm] [--external]
    ///        <path/to/llama-server> <path/to/model.gguf> [low|medium|high|xhigh]
    /// ```
    ///
    /// Positionals keep the leading position for backwards compatibility with
    /// `engine <server> <model> high`.
    pub fn from_args<I: IntoIterator<Item = String>>(args: I) -> Result<Self, EngineError> {
        let argv: Vec<String> = args.into_iter().collect();
        let program = argv
            .first()
            .cloned()
            .unwrap_or_else(|| "engine".to_string());

        let mut flags: Vec<(String, Option<String>)> = Vec::new();
        let mut positionals: Vec<String> = Vec::new();
        let mut iter = argv.iter().skip(1).peekable();

        while let Some(arg) = iter.next() {
            if arg == "--" {
                positionals.extend(iter.cloned());
                break;
            }
            let Some(flag) = arg.strip_prefix("--") else {
                positionals.push(arg.clone());
                continue;
            };
            // Value flags accept both `--port 80` and `--port=80`.
            if let Some((name, value)) = flag.split_once('=') {
                flags.push((name.to_string(), Some(value.to_string())));
                continue;
            }
            match flag {
                "proxy" | "no-prewarm" | "external" | "print-args" => {
                    flags.push((flag.to_string(), None))
                }
                "port" | "listen" | "lora" | "system" | "ctx" | "n-cpu-moe" | "spec-type"
                | "spec-draft" | "spec-draft-n-max" => {
                    let value = iter
                        .next()
                        .ok_or_else(|| EngineError::Usage(format!("--{flag} requires a value")))?;
                    flags.push((flag.to_string(), Some(value.clone())));
                }
                other => return Err(EngineError::Usage(format!("unknown flag --{other}"))),
            }
        }

        if positionals.len() < 2 {
            return Err(EngineError::Usage(usage(&program)));
        }

        let flag_value = |name: &str| -> Option<String> {
            flags
                .iter()
                .find(|(k, _)| k == name)
                .and_then(|(_, v)| v.clone())
        };
        let has_flag = |name: &str| flags.iter().any(|(k, _)| k == name);

        let parse_port = |name: &str, raw: String| -> Result<u16, EngineError> {
            raw.parse::<u16>()
                .map_err(|_| EngineError::Usage(format!("--{name} must be a number, got {raw}")))
        };

        let port = match flag_value("port") {
            Some(v) => parse_port("port", v)?,
            None => DEFAULT_PORT,
        };
        let proxy_listen_port = match flag_value("listen") {
            Some(v) => parse_port("listen", v)?,
            // The proxy must not default to `port`: that is where llama-server
            // listens, so binding it too fails with EADDRINUSE. Default to the
            // next port up (8000 -> 8001) so `--proxy` works with no extra flags.
            None => port
                .checked_add(1)
                .ok_or_else(|| EngineError::Usage("cannot derive a proxy port from 65535; pass --listen".to_string()))?,
        };

        // An external server has no child to manage and no tiers for us to
        // program, so it implies skipping the pre-warm as well.
        let external = has_flag("external");

        Ok(EngineConfig {
            server_bin: PathBuf::from(&positionals[0]),
            model_path: PathBuf::from(&positionals[1]),
            effort: normalize_effort(positionals.get(2).map(|s| s.as_str()).unwrap_or("high")),
            port,
            proxy_listen_port,
            mode: if has_flag("proxy") { Mode::Proxy } else { Mode::Chat },
            no_prewarm: has_flag("no-prewarm") || external,
            external_server: external,
            print_args: has_flag("print-args"),
            loras: flags
                .iter()
                .filter(|(k, _)| k == "lora")
                .filter_map(|(_, v)| v.clone())
                .collect(),
            system_prompt: match flag_value("system") {
                Some(raw) => Some(resolve_prompt(&raw)?),
                None => None,
            },
            ctx_override: parse_opt_u32(flag_value("ctx"), "ctx")?,
            n_cpu_moe_override: parse_opt_u32(flag_value("n-cpu-moe"), "n-cpu-moe")?,
            spec_type: flag_value("spec-type"),
            spec_draft_model: flag_value("spec-draft"),
            spec_draft_n_max: parse_opt_u32(flag_value("spec-draft-n-max"), "spec-draft-n-max")?,
            readiness_override: None,
        })
    }

    /// Reject paths that do not exist before anything is launched.
    ///
    /// Called from `main` rather than `from_args` so argument parsing stays a pure
    /// function that tests can exercise with placeholder paths. Without this check a
    /// stale `--lora` or `--spec-draft` path surfaced only as "llama-server exited
    /// during startup with exit status: 1" after a full model load.
    pub fn validate_paths(&self) -> Result<(), EngineError> {
        for (flag, path) in self.existing_path_args() {
            if !path.exists() {
                return Err(EngineError::Usage(format!(
                    "--{flag} path does not exist: {}",
                    path.display()
                )));
            }
        }
        Ok(())
    }

    /// The (flag name, path) pairs the user supplied that must exist on disk.
    fn existing_path_args(&self) -> Vec<(&'static str, PathBuf)> {
        let mut out = Vec::new();
        // In external mode the engine never touches these, so a stale path is the
        // caller's problem, not ours.
        if self.external_server {
            return out;
        }
        out.push(("path to llama-server", self.server_bin.clone()));
        // The model is passed positionally, so it has no `--flag` name.
        out.push(("model", self.model_path.clone()));
        for lora in &self.loras {
            // A `path:scale` entry must be checked on the path half only.
            let path = match lora.rsplit_once(':') {
                Some((p, s)) if s.parse::<f32>().is_ok() && p.ends_with(".gguf") => p,
                _ => lora.as_str(),
            };
            out.push(("lora", PathBuf::from(path)));
        }
        if let Some(draft) = &self.spec_draft_model {
            out.push(("spec-draft", PathBuf::from(draft)));
        }
        out
    }

    /// Override the readiness deadline; intended for tests.
    pub fn with_readiness_deadline(mut self, deadline: Duration) -> Self {
        self.readiness_override = Some(deadline);
        self
    }


    /// Base URL of the inference endpoint.
    ///
    /// Both the readiness probe and the chat completion request derive from
    /// here, so host and port can never drift apart. That drift is what left the
    /// original code pointing at the non-existent host `http://127.0.0` while
    /// starting the server on port 8089.
    pub fn endpoint(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// Full URL of the chat completions route.
    pub fn chat_completions_url(&self) -> String {
        format!("{}/v1/chat/completions", self.endpoint())
    }

    /// URL of the server health route.
    pub fn health_url(&self) -> String {
        format!("{}/health", self.endpoint())
    }

    /// Socket address the proxy binds to.
    pub fn proxy_listen_addr(&self) -> String {
        format!("127.0.0.1:{}", self.proxy_listen_port)
    }

    /// Per-request upstream timeout.
    pub fn request_timeout(&self) -> Duration {
        REQUEST_TIMEOUT
    }

    /// Pause between readiness probes.
    pub fn readiness_interval(&self) -> Duration {
        READINESS_INTERVAL
    }

    /// Total budget for the readiness wait.
    pub fn readiness_deadline(&self) -> Duration {
        self.readiness_override.unwrap_or(READINESS_DEADLINE)
    }

    /// Context window tokens requested from the server.
    pub fn context_tokens(&self) -> &'static str {
        CONTEXT_TOKENS
    }
}

/// Parse an optional numeric flag, giving a clear message when malformed.
fn parse_opt_u32(value: Option<String>, name: &str) -> Result<Option<u32>, EngineError> {
    match value {
        Some(raw) => raw
            .trim()
            .parse::<u32>()
            .map(Some)
            .map_err(|_| EngineError::Usage(format!("--{name} must be a number, got {raw}"))),
        None => Ok(None),
    }
}

/// Resolve a `--system` value: `@path` reads the prompt from a file, anything else
/// is taken literally. Reading a file lets a long coding primer live on disk
/// instead of in the command line.
pub fn resolve_prompt(raw: &str) -> Result<String, EngineError> {
    if let Some(path) = raw.strip_prefix('@') {
        std::fs::read_to_string(path)
            .map(|body| body.trim_end().to_string())
            .map_err(|e| EngineError::Usage(format!("--system @{path}: {e}")))
    } else {
        Ok(raw.to_string())
    }
}

/// Clamp free-form effort input to the values upstream accepts.
pub fn normalize_effort(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "low" => "low".to_string(),
        "medium" | "med" => "medium".to_string(),
        "xhigh" | "max" => "xhigh".to_string(),
        _ => "high".to_string(),
    }
}

/// Help text, also used as the body of the usage error.
pub fn usage(program: &str) -> String {
    format!(
        "Usage: {program} [--proxy] [--port N] [--listen N] [--no-prewarm] [--external] [--print-args] \
         <path/to/llama-server> <path/to/model.gguf> [low|medium|high|xhigh]\n\
         \x20 --proxy       expose an OpenAI-compatible endpoint instead of terminal chat\n\
         \x20 --port        llama-server port (default {DEFAULT_PORT})\n\
         \x20 --listen      port the proxy binds to (default: --port + 1)\n\
         \x20 --external    do not spawn a server; use one already running on --port\n\
         \x20 --no-prewarm  skip the L2 page-cache warm-up pass\n\
         \x20 --print-args  print the derived llama-server command and exit without launching\n\
         \x20 --lora PATH   LoRA adapter .gguf to apply (repeatable; PATH:SCALE tunes strength)\n\
         \x20 --system S    server-side system prompt (use @file to read it from disk)\n\
         \x20 --ctx N       context size, overriding the planner's choice\n\
         \x20 --n-cpu-moe N keep the first N layers' experts on the CPU (tuning override)\n\
         \x20 --spec-type T speculative decoding: ngram-simple (no draft) or draft-mtp\n\
         \x20 --spec-draft F draft/MTP model .gguf (required by draft-mtp)\n\
         \x20 --spec-draft-n-max N tokens to draft ahead (default 3; try 2 for MTP)"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn legacy_positional_invocation_still_parses() {
        let cfg =
            EngineConfig::from_args(args(&["engine", "/bin/ls", "/m.gguf", "xhigh"])).unwrap();
        assert_eq!(cfg.server_bin, PathBuf::from("/bin/ls"));
        assert_eq!(cfg.model_path, PathBuf::from("/m.gguf"));
        assert_eq!(cfg.effort, "xhigh");
        assert_eq!(cfg.port, DEFAULT_PORT);
        assert_eq!(cfg.mode, Mode::Chat);
        assert!(!cfg.no_prewarm);
    }

    #[test]
    fn effort_defaults_to_high() {
        let cfg = EngineConfig::from_args(args(&["e", "/s", "/m"])).unwrap();
        assert_eq!(cfg.effort, "high");
    }

    #[test]
    fn too_few_positionals_is_a_usage_error() {
        let err = EngineConfig::from_args(args(&["e", "/s"])).unwrap_err();
        assert!(matches!(err, EngineError::Usage(_)));
        assert!(err.to_string().contains("Usage:"));
    }

    #[test]
    fn flags_before_positionals() {
        let cfg =
            EngineConfig::from_args(args(&["e", "--proxy", "--port", "9000", "/s", "/m"])).unwrap();
        assert_eq!(cfg.mode, Mode::Proxy);
        assert_eq!(cfg.port, 9000);
        // The proxy must not share llama-server's port: binding both fails with
        // EADDRINUSE, which used to make plain `--proxy` unusable.
        assert_eq!(cfg.proxy_listen_port, 9001);
        assert_ne!(cfg.proxy_listen_port, cfg.port);
    }

    #[test]
    fn validate_paths_rejects_missing_aux_files() {
        // A stale --lora / --spec-draft path must be caught before launch, not by
        // llama-server after a full model load.
        let cfg = EngineConfig::from_args(args(&[
            "e",
            "/bin/sh",
            "/tmp",
            "--lora",
            "/nonexistent/adapter.gguf",
        ]))
        .unwrap();
        let err = cfg.validate_paths().expect_err("missing lora must fail");
        assert!(err.to_string().contains("--lora path does not exist"), "{err}");

        let cfg = EngineConfig::from_args(args(&[
            "e",
            "/bin/sh",
            "/tmp",
            "--spec-draft",
            "/nonexistent/mtp.gguf",
        ]))
        .unwrap();
        let err = cfg.validate_paths().expect_err("missing draft must fail");
        assert!(err.to_string().contains("--spec-draft path does not exist"), "{err}");

        // Real paths (server binary and model dir both exist here) pass.
        let cfg = EngineConfig::from_args(args(&["e", "/bin/sh", "/tmp"])).unwrap();
        cfg.validate_paths().expect("existing paths must pass");
    }

    #[test]
    fn validate_paths_checks_the_path_half_of_scale_suffix() {
        let cfg = EngineConfig::from_args(args(&[
            "e",
            "/bin/sh",
            "/tmp",
            "--lora",
            "/nonexistent/adapter.gguf:0.7",
        ]))
        .unwrap();
        let err = cfg.validate_paths().expect_err("must check the path, not path:scale");
        assert!(
            err.to_string().contains("/nonexistent/adapter.gguf"),
            "should report the bare path, got: {err}"
        );
    }

    #[test]
    fn explicit_listen_port_still_wins() {
        let cfg =
            EngineConfig::from_args(args(&["e", "--proxy", "--port", "9000", "--listen", "9100", "/s", "/m"]))
                .unwrap();
        assert_eq!(cfg.proxy_listen_port, 9100);
    }

    #[test]
    fn equals_form_flags() {
        let cfg =
            EngineConfig::from_args(args(&["e", "--port=7001", "--listen=8123", "/s", "/m"]))
                .unwrap();
        assert_eq!(cfg.port, 7001);
        assert_eq!(cfg.proxy_listen_port, 8123);
        assert_eq!(cfg.proxy_listen_addr(), "127.0.0.1:8123");
    }

    #[test]
    fn external_implies_no_spawn_and_no_prewarm() {
        let cfg = EngineConfig::from_args(args(&["e", "--external", "/s", "/m"])).unwrap();
        assert!(cfg.external_server);
        assert!(cfg.no_prewarm);
    }

    #[test]
    fn non_numeric_port_is_rejected() {
        let err = EngineConfig::from_args(args(&["e", "--port", "abc", "/s", "/m"])).unwrap_err();
        assert!(err.to_string().contains("must be a number"));
    }

    #[test]
    fn value_less_flag_is_rejected() {
        let err = EngineConfig::from_args(args(&["e", "--port"])).unwrap_err();
        assert!(matches!(err, EngineError::Usage(_)));
    }

    #[test]
    fn unknown_flag_is_rejected() {
        let err = EngineConfig::from_args(args(&["e", "--bogus", "/s", "/m"])).unwrap_err();
        assert!(err.to_string().contains("unknown flag"));
    }

    #[test]
    fn double_dash_passes_positionals_through() {
        let cfg = EngineConfig::from_args(args(&["e", "--", "/s", "/m", "low"])).unwrap();
        assert_eq!(cfg.effort, "low");
    }

    #[test]
    fn effort_is_normalized_and_clamped() {
        assert_eq!(normalize_effort("XHIGH"), "xhigh");
        assert_eq!(normalize_effort(" medium "), "medium");
        assert_eq!(normalize_effort("nonsense"), "high");
    }

    #[test]
    fn endpoint_is_derived_from_port() {
        let mut cfg = EngineConfig::from_args(args(&["e", "/s", "/m"])).unwrap();
        assert_eq!(cfg.endpoint(), "http://127.0.0.1:8089");
        assert_eq!(
            cfg.chat_completions_url(),
            "http://127.0.0.1:8089/v1/chat/completions"
        );
        assert_eq!(cfg.health_url(), "http://127.0.0.1:8089/health");
        cfg.port = 9099;
        assert_eq!(cfg.endpoint(), "http://127.0.0.1:9099");
        assert_eq!(cfg.chat_completions_url(), "http://127.0.0.1:9099/v1/chat/completions");
    }
}
