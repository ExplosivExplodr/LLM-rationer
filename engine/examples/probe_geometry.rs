//! Reads a real model's geometry and prints the plan it would produce.
//!
//! Run with a GGUF path: `cargo run --example probe_geometry <model.gguf>`
//!
//! Uses live hardware telemetry (free VRAM via `nvidia-smi`, available RAM via
//! `/proc/meminfo`) so the plan reflects this machine rather than a guess.

use std::path::Path;

use rationer::tiers::{probe_moe_info, ModelGeometry, ModelProfile, TierPlan};

fn main() {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("usage: probe_geometry <model.gguf>");
        std::process::exit(2);
    };

    let geometry = ModelGeometry::probe(Path::new(&path));
    let moe = probe_moe_info(Path::new(&path));
    let profile = ModelProfile::probe(Path::new(&path));
    println!("path      : {path}");
    println!("measured  : {}", geometry.measured);
    println!("blocks    : {}", geometry.block_count);
    println!(
        "block MB  : {}",
        geometry.effective_expert_block_mb()
    );
    if profile.is_moe() {
        println!(
            "experts   : {} total, {} used/token",
            moe.expert_count, moe.expert_used_count
        );
    } else {
        println!("kind      : dense (no expert tensors; no -ot offload)");
    }

    // Real plan for *this* machine: free VRAM and available RAM are probed live.
    let plan = TierPlan::compute(Path::new(&path));
    println!();
    println!(
        "with {} MB VRAM free and {} MB RAM available (live):",
        plan.vram_free_mb, plan.ram_avail_mb
    );
    println!("  pin blocks : 0..{}", plan.l1_expert_blocks);
    println!("  l2 budget  : {} MB", plan.l2_budget_mb);
    let rule = plan.offload_regex();
    println!(
        "  -ot rule   : {}",
        if rule.is_empty() { "<none: all experts on GPU>" } else { &rule }
    );
    println!("  describe   : {}", plan.describe());
}

