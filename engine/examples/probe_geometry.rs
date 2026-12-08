//! Reads a real model's geometry and prints the tier decision it would produce.
//!
//! Run with a GGUF path: `cargo run --example probe_geometry <model.gguf>`

use std::path::Path;

use rationer::tiers::{ModelGeometry, TierPlan};

fn main() {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("usage: probe_geometry <model.gguf>");
        std::process::exit(2);
    };

    let geometry = ModelGeometry::probe(Path::new(&path));
    println!("path      : {path}");
    println!("measured  : {}", geometry.measured);
    println!("blocks    : {}", geometry.block_count);
    println!(
        "block MB  : {}",
        geometry.effective_expert_block_mb()
    );

    let plan = TierPlan::with_geometry(10_222, 15_000, geometry);
    println!();
    println!("with 10222 MB VRAM free and 15000 MB RAM available:");
    println!("  pin blocks : 0..{}", plan.l1_expert_blocks);
    println!("  l2 budget  : {} MB", plan.l2_budget_mb);
    println!("  -ot rule   : {}", plan.offload_regex());
    println!("  describe   : {}", plan.describe());
}
