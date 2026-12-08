//! Entry point: parse argv, program the tiers, start the server, then run the
//! selected mode. All real work lives in the `rationer` library.

use std::io::Write;
use std::process::ExitCode;

use rationer::chat::ChatSession;
use rationer::config::{EngineConfig, Mode};
use rationer::error::EngineError;
use rationer::prewarm;
use rationer::proxy::Proxy;
use rationer::render::{self, Output};
use rationer::server::{self, Server};
use rationer::tiers::TierPlan;

fn main() -> ExitCode {
    let config = match EngineConfig::from_args(std::env::args()) {
        Ok(config) => config,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };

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

    // Tier planning is skipped for an external server: we did not start it, so
    // we must not pretend to know how its weights were rationed.
    let plan = if config.external_server {
        out.line("=== AI-MODEL-RATIONER (EXTERNAL SERVER) ===");
        out.line(&format!(
            "Using llama-server already listening on {}",
            config.endpoint()
        ));
        TierPlan::from_headroom(0, 0)
    } else {
        let plan = TierPlan::compute(&config.model_path);
        out.line("=== AI-MODEL-RATIONER (3-TIER ENGINE) ===");
        out.line(&plan.describe());
        out.line(&format!(
            "L3 NVMe tier: cold experts + Engram table via mmap | Thinking effort: {}",
            config.effort
        ));
        out.flush();

        if !config.no_prewarm {
            let outcome = prewarm::prewarm(&config.model_path, plan.l2_budget_mb)?;
            out.line(&prewarm::describe(&outcome));
        }
        out.flush();
        plan
    };

    let mut server = Server::start(&plan, &config)?;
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
