//! Ownership of the `llama-server` child process.
//!
//! Teardown is unconditional: whether the REPL exits normally or a request
//! panics, the guard's drop reaps the child rather than orphaning it.

use std::io::Write;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::config::EngineConfig;
use crate::error::EngineError;
use crate::telemetry;
use crate::tiers::TierPlan;

/// The `llama-server` process, plus the arguments derived from the tier plan.
pub struct Server {
    child: Option<Child>,
    config: EngineConfig,
    /// True when we spawned the child and therefore have to reap it.
    spawned: bool,
}

impl Server {
    /// Start `llama-server` from an [`AdaptationPlan`] instead of a static
    /// [`TierPlan`]. This is the adaptive entry point used by `main`.
    ///
    /// When `config.external_server` is set, no process is started and the
    /// existing listener on `config.port` is adopted instead.
    pub fn start_adaptive(
        plan: &crate::adapt::AdaptationPlan,
        config: &EngineConfig,
    ) -> Result<Self, EngineError> {
        if config.external_server {
            return Ok(Server {
                child: None,
                config: config.clone(),
                spawned: false,
            });
        }

        let args = server_args_adaptive(config, plan);
        let threads = telemetry::thread_count();

        println!(
            "[Engine] Starting llama-server (strategy: {}, -t {threads})...",
            plan.strategy.label()
        );

        let child = Command::new(&config.server_bin)
            .args(&args)
            .stdout(Stdio::null())
            .stderr(server_log_sink())
            .spawn()
            .map_err(|e| {
                EngineError::Server(format!(
                    "failed to start {}: {e}",
                    config.server_bin.display()
                ))
            })?;

        Ok(Server {
            child: Some(child),
            config: config.clone(),
            spawned: true,
        })
    }

    /// Start `llama-server` with the offload rule from `plan` and the KV cache
    /// settings the L1 budget assumes.
    ///
    /// When `config.external_server` is set, no process is started and the
    /// existing listener on `config.port` is adopted instead.
    pub fn start(plan: &TierPlan, config: &EngineConfig) -> Result<Self, EngineError> {
        if config.external_server {
            return Ok(Server {
                child: None,
                config: config.clone(),
                spawned: false,
            });
        }

        let ot_rule = plan.offload_regex();
        let args = server_args(config, &ot_rule);
        let threads = telemetry::thread_count();

        println!(
            "[Engine] Starting llama-server with -ot \"{}\" (-t {threads})...",
            if ot_rule.is_empty() {
                "<none: all experts on GPU>"
            } else {
                &ot_rule
            }
        );

        let child = Command::new(&config.server_bin)
            .args(&args)
            .stdout(Stdio::null())
            .stderr(server_log_sink())
            .spawn()
            .map_err(|e| {
                EngineError::Server(format!(
                    "failed to start {}: {e}",
                    config.server_bin.display()
                ))
            })?;

        Ok(Server {
            child: Some(child),
            config: config.clone(),
            spawned: true,
        })
    }

    /// Poll the health endpoint until the server answers successfully.
    ///
    /// Returns an error once [`EngineConfig::readiness_deadline`] elapses, so a
    /// server that dies during model load surfaces as a failure instead of an
    /// endless stream of dots. A child that has already exited is detected
    /// immediately via `try_wait`.
    pub fn wait_until_ready(
        &mut self,
        client: &reqwest::blocking::Client,
        mut on_progress: impl FnMut(),
    ) -> Result<(), EngineError> {
        let deadline = Instant::now() + self.config.readiness_deadline();

        loop {
            if let Ok(resp) = client.get(self.config.health_url()).send() {
                if resp.status().is_success() {
                    return Ok(());
                }
            }

            // Fail fast if the child crashed while loading the model.
            if let Some(child) = self.child.as_mut() {
                if let Ok(Some(status)) = child.try_wait() {
                    return Err(EngineError::Server(format!(
                        "llama-server exited during startup with {status}"
                    )));
                }
            }

            if Instant::now() >= deadline {
                return Err(EngineError::Server(format!(
                    "llama-server did not become ready within {:?}",
                    self.config.readiness_deadline()
                )));
            }

            on_progress();
            let _ = std::io::stdout().flush();
            thread::sleep(self.config.readiness_interval());
        }
    }

    /// Whether this instance owns a spawned child process.
    pub fn is_spawned(&self) -> bool {
        self.spawned
    }

    /// Stop the child explicitly instead of waiting for the destructor.
    pub fn shutdown(mut self) {
        stop_child(&mut self.child);
    }

    /// Take ownership of an already-spawned child. Test-only seam used to swap
    /// in a long-lived stand-in process when exercising the readiness timeout.
    #[cfg(test)]
    fn adopt_child(&mut self, child: Child) {
        self.child = Some(child);
        self.spawned = true;
    }

    /// The endpoint this server serves.
    pub fn endpoint(&self) -> String {
        self.config.endpoint()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        stop_child(&mut self.child);
    }
}

fn stop_child(child: &mut Option<Child>) {
    if let Some(mut child) = child.take() {
        let _ = child.kill();
        let _ = child.wait();
    }
}

/// Where llama-server's stderr goes.
///
/// The engine used to send it to `/dev/null`, so a startup failure (bad flag,
/// CUDA OOM, unsupported template) surfaced only as "exited with status 1" with
/// no clue why. Now it is written to `$RATIONER_SERVER_LOG`, or
/// `<tmp>/rationer-server-<pid>.log`, and the path is reported so the user can
/// read it. When the file cannot be created we fall back to discarding, matching
/// the old behaviour rather than failing startup.
fn server_log_sink() -> Stdio {
    let path = std::env::var_os("RATIONER_SERVER_LOG")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::env::temp_dir().join(format!("rationer-server-{}.log", std::process::id()))
        });
    match std::fs::File::create(&path) {
        Ok(file) => {
            eprintln!("[Engine] llama-server stderr -> {}", path.display());
            Stdio::from(file)
        }
        Err(_) => Stdio::null(),
    }
}


///
/// This is the adaptive counterpart to [`server_args`]: the placement flags
/// (`-ngl`, `-c`, `--n-cpu-moe`, `--moe-cache-mib`, `-ot`) come from the plan,
/// while the process-level flags (`-m`, `--port`, `-t`, `-np`, KV type) stay
/// here. Kept separate so the exact flags are assertable without launching.
pub fn server_args_adaptive(
    config: &EngineConfig,
    plan: &crate::adapt::AdaptationPlan,
) -> Vec<String> {
    let threads = telemetry::thread_count().to_string();
    let mut args = vec![
        "-m".to_string(),
        config.model_path.to_string_lossy().into_owned(),
        "--port".to_string(),
        config.port.to_string(),
        "-t".to_string(),
        threads,
        "-np".to_string(),
        "1".to_string(),
        "--cache-type-k".to_string(),
        "q8_0".to_string(),
        "--cache-type-v".to_string(),
        "q8_0".to_string(),
        "--no-mmproj-offload".to_string(),
    ];
    // Placement flags come from the plan (`-ngl`, `-c`, optional `--n-cpu-moe`,
    // `--moe-cache-mib`, and a static `-ot` rule when the strategy uses one).
    args.extend(plan.server_args());

    // LoRA adapters. A `path:scale` value goes through `--lora-scaled` so the
    // adapter strength can be tuned; a bare path uses `--lora`.
    for lora in &config.loras {
        match lora.rsplit_once(':') {
            Some((path, scale))
                if !scale.is_empty()
                    && scale.parse::<f32>().is_ok()
                    && path.ends_with(".gguf") =>
            {
                args.push("--lora-scaled".to_string());
                args.push(format!("{path}:{scale}"));
            }
            _ => {
                args.push("--lora".to_string());
                args.push(lora.clone());
            }
        }
    }

    // Server-side system prompt, applied through the chat template so every
    // client (proxy and chat) sees it.
    if let Some(system) = &config.system_prompt {
        args.push("--chat-template-kwargs".to_string());
        args.push(format!("{{\"system\":{}}}", json_string(system)));
    }

    // Speculative decoding. `--spec-draft` supplies a draft/MTP model (`-md`),
    // and `--spec-type` selects the strategy (e.g. ngram-simple needs no draft,
    // draft-mtp needs the MTP head).
    if let Some(draft) = &config.spec_draft_model {
        args.push("-md".to_string());
        args.push(draft.clone());
    }
    if let Some(kind) = &config.spec_type {
        args.push("--spec-type".to_string());
        args.push(kind.clone());
    }
    if let Some(n) = config.spec_draft_n_max {
        args.push("--spec-draft-n-max".to_string());
        args.push(n.to_string());
    }
    args
}

/// Encode `s` as a JSON string literal (quotes, backslashes, control chars).
fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Build the `llama-server` command line from the config and offload rule.
///
/// Kept separate from [`Server::start`] so the exact flags are assertable
/// without launching anything.
pub fn server_args(config: &EngineConfig, ot_rule: &str) -> Vec<String> {
    let threads = telemetry::thread_count().to_string();
    let mut args = vec![
        "-m".to_string(),
        config.model_path.to_string_lossy().into_owned(),
        "--port".to_string(),
        config.port.to_string(),
        "-ngl".to_string(),
        "99".to_string(),
        "-t".to_string(),
        threads,
        "-np".to_string(),
        "1".to_string(),
        "-c".to_string(),
        config.context_tokens().to_string(),
        "--cache-type-k".to_string(),
        "q8_0".to_string(),
        "--cache-type-v".to_string(),
        "q8_0".to_string(),
        "--no-mmproj-offload".to_string(),
    ];
    // An empty rule means "keep everything on the GPU"; handing llama-server an
    // empty -ot expression would fail its own regex parse.
    if !ot_rule.is_empty() {
        args.push("-ot".to_string());
        args.push(ot_rule.to_string());
    }
    args
}

/// Build a client with the configured timeout; shared by both run modes.
pub fn build_client(config: &EngineConfig) -> Result<reqwest::blocking::Client, EngineError> {
    build_client_with_timeout(config.request_timeout())
}

/// Variant of [`build_client`] with an explicit timeout, for tests.
pub fn build_client_with_timeout(
    timeout: Duration,
) -> Result<reqwest::blocking::Client, EngineError> {
    reqwest::blocking::Client::builder()
        .timeout(timeout)
        .build()
        .map_err(EngineError::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config_with(args: &[&str]) -> EngineConfig {
        let mut argv: Vec<String> = vec!["engine".to_string()];
        argv.extend(args.iter().map(|s| s.to_string()));
        EngineConfig::from_args(argv).unwrap()
    }

    /// Expect a usage error and return its message, for negative tests.
    fn config_with_err(args: &[&str]) -> String {
        let mut argv: Vec<String> = vec!["engine".to_string()];
        argv.extend(args.iter().map(|s| s.to_string()));
        EngineConfig::from_args(argv)
            .expect_err("expected a usage error")
            .to_string()
    }

    #[test]
    fn client_builder_succeeds() {
        assert!(build_client_with_timeout(Duration::from_secs(1)).is_ok());
    }

    #[test]
    fn external_mode_adopts_without_spawning() {
        let config = config_with(&["--external", "/s", "/m"]);
        let server = Server::start(&TierPlan::from_headroom(8000, 20_000), &config).unwrap();
        assert!(!server.is_spawned());
        assert_eq!(server.endpoint(), "http://127.0.0.1:8089");
        drop(server); // Must not panic on a child we never owned.
    }

    #[test]
    fn missing_binary_produces_a_server_error() {
        let config = config_with(&["/nonexistent/llama-server", "/nonexistent/model.gguf"]);
        let err = match Server::start(&TierPlan::from_headroom(8000, 20_000), &config) {
            Ok(server) => panic!("expected a failure, got a server at {}", server.endpoint()),
            Err(err) => err,
        };
        assert!(matches!(err, EngineError::Server(_)));
        assert!(err.to_string().contains("failed to start"));
    }

    #[test]
    fn readiness_fails_fast_on_a_dead_child() {
        // `sleep` stands in for a server that dies mid-load; try_wait must see
        // the exited status so readiness errors instead of spinning to deadline.
        //
        // `--port 1` matters: these tests probe the health URL, and the default
        // port (8089) may be answering a real server on a developer's machine, in
        // which case readiness would wrongly succeed. Port 1 is privileged, so no
        // userspace server binds it and the connection is refused deterministically.
        let config = config_with(&["/bin/sleep", "/m", "--port", "1"]);
        let mut server = Server::start(&TierPlan::from_headroom(8000, 20_000), &config).unwrap();
        assert!(server.is_spawned());

        if let Some(child) = server.child.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }

        let client = build_client_with_timeout(Duration::from_millis(200)).unwrap();
        let err = server
            .wait_until_ready(&client, || {})
            .expect_err("expected readiness to fail");
        assert!(err.to_string().contains("exited during startup"), "{err}");
    }

    #[test]
    fn readiness_gives_up_at_the_deadline() {
        // A live child that never serves HTTP must reach the deadline and time
        // out rather than hang. `sleep 30` stays up for the whole window, so the
        // dead-child path cannot mask the timeout path.
        let config = config_with(&["/bin/sleep", "/m", "--port", "1"])
            .with_readiness_deadline(Duration::from_millis(400));
        let plan = TierPlan::from_headroom(8000, 20_000);
        let mut server = Server::start(&plan, &config).expect("sleep is spawnable");

        // Replace the failed child with a long-lived stand-in that owns the slot.
        let stand_in = std::process::Command::new("/bin/sleep")
            .arg("30")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn sleep 30");
        server.adopt_child(stand_in);

        let client = build_client_with_timeout(Duration::from_millis(200)).unwrap();
        let started = Instant::now();
        let err = server
            .wait_until_ready(&client, || {})
            .expect_err("expected readiness to time out");
        assert!(err.to_string().contains("did not become ready"), "{err}");
        assert!(started.elapsed() < Duration::from_secs(20));
        server.shutdown();
    }

    #[test]
    fn lora_flags_are_parsed_and_forwarded() {
        let cfg = config_with(&[
            "/bin/llama-server",
            "/m.gguf",
            "--lora",
            "/a/one.gguf",
            "--lora",
            "/b/two.gguf:0.7",
        ]);
        assert_eq!(cfg.loras, vec!["/a/one.gguf", "/b/two.gguf:0.7"]);

        let plan = crate::adapt::plan_for(
            &crate::telemetry::HardwareProfile {
                has_cuda: false,
                vram_free_mb: 0,
                vram_total_mb: 0,
                ram_avail_mb: 32000,
                threads: 4,
            },
            &crate::tiers::ModelProfile {
                geometry: crate::tiers::ModelGeometry {
                    block_count: 8,
                    expert_block_mb: 10,
                    measured: true,
                },
                expert_count: 1,
                expert_used_count: 1,
                context_length: 4096,
                file_size_mb: 100,
            },
        );
        let args = server_args_adaptive(&cfg, &plan).join(" ");
        // A bare path uses --lora; `path:scale` becomes --lora-scaled.
        assert!(args.contains("--lora /a/one.gguf"), "{args}");
        assert!(args.contains("--lora-scaled /b/two.gguf:0.7"), "{args}");
    }

    #[test]
    fn system_prompt_becomes_chat_template_kwargs() {
        let cfg = config_with(&["/bin/llama-server", "/m.gguf", "--system", "You are terse."]);
        assert_eq!(cfg.system_prompt.as_deref(), Some("You are terse."));
        let plan = crate::adapt::plan_for(
            &crate::telemetry::HardwareProfile {
                has_cuda: false,
                vram_free_mb: 0,
                vram_total_mb: 0,
                ram_avail_mb: 32000,
                threads: 4,
            },
            &crate::tiers::ModelProfile {
                geometry: crate::tiers::ModelGeometry {
                    block_count: 8,
                    expert_block_mb: 10,
                    measured: true,
                },
                expert_count: 1,
                expert_used_count: 1,
                context_length: 4096,
                file_size_mb: 100,
            },
        );
        let args: Vec<String> = server_args_adaptive(&cfg, &plan);
        let idx = args
            .iter()
            .position(|a| a == "--chat-template-kwargs")
            .expect("flag present");
        assert_eq!(args[idx + 1], r#"{"system":"You are terse."}"#);
    }

    #[test]
    fn spec_and_override_flags_parse() {
        let cfg = config_with(&[
            "/s",
            "/m.gguf",
            "--ctx",
            "16384",
            "--n-cpu-moe",
            "30",
            "--spec-type",
            "draft-mtp",
            "--spec-draft",
            "/mtp.gguf",
            "--spec-draft-n-max",
            "2",
        ]);
        assert_eq!(cfg.ctx_override, Some(16384));
        assert_eq!(cfg.n_cpu_moe_override, Some(30));
        assert_eq!(cfg.spec_type.as_deref(), Some("draft-mtp"));
        assert_eq!(cfg.spec_draft_model.as_deref(), Some("/mtp.gguf"));
        assert_eq!(cfg.spec_draft_n_max, Some(2));
    }

    #[test]
    fn bad_numeric_override_is_rejected() {
        let err = config_with_err(&["/s", "/m", "--ctx", "lots"]);
        assert!(err.contains("--ctx must be a number"), "{err}");
    }

    #[test]
    fn overrides_apply_to_the_plan() {
        use crate::adapt::Strategy;
        let hw = crate::telemetry::HardwareProfile {
            has_cuda: true,
            vram_free_mb: 5747,
            vram_total_mb: 6144,
            ram_avail_mb: 16000,
            threads: 16,
        };
        let model = crate::tiers::ModelProfile {
            geometry: crate::tiers::ModelGeometry {
                block_count: 41,
                expert_block_mb: 416,
                measured: true,
            },
            expert_count: 256,
            expert_used_count: 8,
            context_length: 32768,
            file_size_mb: 29000,
        };
        let base = crate::adapt::plan_for(&hw, &model);
        assert_eq!(base.strategy, Strategy::MoECache);
        assert_eq!(base.context, 8192);

        let tuned = base.clone().with_overrides(Some(16384), Some(30));
        assert_eq!(tuned.context, 16384);
        assert_eq!(tuned.n_cpu_moe, Some(30));
        // The override is recorded so --print-args shows it.
        assert!(tuned.notes.iter().any(|n| n.contains("context overridden")));
    }

    #[test]
    fn spec_flags_reach_the_command() {
        let cfg = config_with(&[
            "/s",
            "/m.gguf",
            "--spec-type",
            "draft-mtp",
            "--spec-draft",
            "/mtp.gguf",
            "--spec-draft-n-max",
            "2",
        ]);
        let hw = crate::telemetry::HardwareProfile {
            has_cuda: false,
            vram_free_mb: 0,
            vram_total_mb: 0,
            ram_avail_mb: 32000,
            threads: 4,
        };
        let model = crate::tiers::ModelProfile {
            geometry: crate::tiers::ModelGeometry {
                block_count: 8,
                expert_block_mb: 10,
                measured: true,
            },
            expert_count: 1,
            expert_used_count: 1,
            context_length: 4096,
            file_size_mb: 100,
        };
        let plan = crate::adapt::plan_for(&hw, &model);
        let args = server_args_adaptive(&cfg, &plan).join(" ");
        assert!(args.contains("-md /mtp.gguf"), "{args}");
        assert!(args.contains("--spec-type draft-mtp"), "{args}");
        assert!(args.contains("--spec-draft-n-max 2"), "{args}");
    }

    #[test]
    fn json_string_escapes_specials() {
        assert_eq!(json_string("plain"), r#""plain""#);
        assert_eq!(json_string("a\"b\\c"), r#""a\"b\\c""#);
        assert_eq!(json_string("l1\nl2"), r#""l1\nl2""#);
        // A control char is \u-escaped.
        assert_eq!(json_string("\u{1}"), r#""\u0001""#);
    }

    #[test]
    fn server_args_encode_the_tier_decision() {
        let config = config_with(&["/bin/llama-server", "/models/m.gguf", "--port", "9000"]);
        let args = server_args(&config, "BLKRULE");

        let joined = args.join(" ");
        assert!(joined.contains("-m /models/m.gguf"), "{joined}");
        assert!(joined.contains("--port 9000"), "{joined}");
        assert!(joined.contains("-ot BLKRULE"), "{joined}");
        assert!(joined.contains("--cache-type-k q8_0"));
        assert!(joined.contains("-ngl 99"));
    }

    #[test]
    fn empty_offload_rule_omits_the_ot_flag() {
        let config = config_with(&["/bin/llama-server", "/m.gguf"]);
        let args = server_args(&config, "");
        assert!(!args.iter().any(|a| a == "-ot"), "{args:?}");
    }

    #[test]
    fn shutdown_is_idempotent_with_drop() {
        let config = config_with(&["/bin/sleep", "/m"]);
        let server = Server::start(&TierPlan::from_headroom(8000, 20_000), &config).unwrap();
        server.shutdown();
        // Second shutdown path runs Drop on an already-taken child: no panic.
    }
}

