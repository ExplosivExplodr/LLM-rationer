//! Entry point: parse argv, program the tiers, start the server, then run the
//! selected mode. All real work lives in the `rationer` library.

use std::io::Write;
use std::process::ExitCode;

use rationer::adapt::plan_for;
use rationer::chat::ChatSession;
use rationer::config::{EngineConfig, Mode};
use rationer::error::EngineError;
use rationer::prewarm;
use rationer::proxy::Proxy;
use rationer::render::{self, Output};
use rationer::server::{self, Server};
use rationer::telemetry::HardwareProfile;
use rationer::tiers::{ModelProfile, TierPlan};

fn main() -> ExitCode {
    let config = match EngineConfig::from_args(std::env::args()) {
        Ok(config) => config,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };

    // Fail fast on a stale --lora / --spec-draft path instead of letting
    // llama-server discover it after a multi-gigabyte model load.
    if let Err(e) = config.validate_paths() {
        eprintln!("{e}");
        return ExitCode::from(2);
    }

    match run(config) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[fatal] {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(config: EngineConfig) -> Result<(), EngineError> {
    let mut out: Box<dyn Output> = render::default_sink();

    // `tier` drives the pre-warm budget and the chat banner; `adaptation` decides
    // the actual launch flags. They are computed from the same probe, but kept
    // separate so the adaptive strategy can diverge from the static tier split.
    let (plan, adaptation) = if config.external_server {
        out.line("=== AI-MODEL-RATIONER (EXTERNAL SERVER) ===");
        out.line(&format!(
            "Using llama-server already listening on {}",
            config.endpoint()
        ));
        let hw = HardwareProfile {
            has_cuda: false,
            vram_free_mb: 0,
            vram_total_mb: 0,
            ram_avail_mb: 0,
            threads: 1,
        };
        let model = ModelProfile::probe(&config.model_path);
        (
            TierPlan::from_headroom(0, 0),
            plan_for(&hw, &model),
        )
    } else {
        let plan = TierPlan::compute(&config.model_path);
        let hw = HardwareProfile::probe();
        let model = ModelProfile::probe(&config.model_path);
        let mut adaptation = plan_for(&hw, &model);
        // A speculative-decoding draft head loads onto the GPU and needs its own
        // VRAM. Reserve it *before* user overrides so it competes with the planner's
        // own budget rather than with an already-saturated split.
        if let Some(draft) = &config.spec_draft_model {
            let draft_mb = std::fs::metadata(draft)
                .map(|m| m.len().div_ceil(1024 * 1024))
                .unwrap_or(1024);
            // Measured on a 6 GB RTX 3060: the 1.5 GB MTP head allocated ~980 MiB of
            // GPU buffer, i.e. roughly two thirds of its file size (the rest stays in
            // host memory). Charging the full file size over-offloads experts and
            // throws away the GPU cache, so estimate at that measured ratio.
            let reserve_mb = draft_mb / 3 * 2 + 128;
            adaptation.reserve_for_draft(
                reserve_mb,
                model.geometry.effective_expert_block_mb(),
                model.geometry.block_count,
            );
        }
        let adaptation = adaptation
            .with_overrides(config.ctx_override, config.n_cpu_moe_override);
        out.line("=== AI-MODEL-RATIONER (ADAPTIVE ENGINE) ===");
        out.line(&plan.describe());
        out.line(&format!(
            "Strategy: {} | hardware: {} MB VRAM free / {} MB total, {} MB RAM, cuda={}",
            adaptation.strategy.label(),
            hw.vram_free_mb,
            hw.vram_total_mb,
            hw.ram_avail_mb,
            hw.has_cuda
        ));
        for note in &adaptation.notes {
            out.line(&format!("  - {note}"));
        }
        out.flush();

        if !config.no_prewarm && !config.print_args {
            let outcome = prewarm::prewarm(&config.model_path, plan.l2_budget_mb)?;
            out.line(&prewarm::describe(&outcome));
        }
        out.flush();
        (plan, adaptation)
    };

    // Print the command the planner would launch and exit without starting it.
    if config.print_args {
        if config.external_server {
            out.line("--print-args with --external: no server is spawned, so there are no derived arguments to print.");
        } else {
            let args = server::server_args_adaptive(&config, &adaptation);
            out.line(&format!(
                "{} {}",
                config.server_bin.display(),
                args.join(" ")
            ));
        }
        out.flush();
        return Ok(());
    }

    let mut server = Server::start_adaptive(&adaptation, &config)?;
    let client = server::build_client(&config)?;

    print!("[Engine] Loading L1/L2 tensors");
    let ready = server.wait_until_ready(&client, || {
        print!(".");
        let _ = std::io::stdout().flush();
    });
    println!();
    ready?;
    out.line("-> Ready");
    out.flush();

    let result = match config.mode {
        Mode::Chat => {
            let mut session = ChatSession::new(&config, &client, out.as_mut(), &plan);
            session.run(std::io::stdin());
            Ok(())
        }
        Mode::Proxy => {
            let proxy = Proxy::bind(&config)?;
            out.line(&format!(
                "[proxy] OpenAI-compatible endpoint: http://{}/v1/chat/completions",
                proxy.local_addr()
            ));
            out.flush();
            proxy.serve(&client)
        }
    };

    // Reap the child even when the run mode bailed out with an error.
    if server.is_spawned() {
        server.shutdown();
    }
    result
}
