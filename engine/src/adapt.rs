//! Automatic hardware/model adaptation.
//!
//! The tier planner in [`crate::tiers`] answers "how many expert blocks fit in
//! VRAM". That is only the *small-GPU, MoE* slice of a larger problem: the same
//! binary should do something sensible on a 24 GB desktop, a 6 GB laptop, and a
//! CPU-only box, for both Mixture-of-Experts and dense checkpoints.
//!
//! This module classifies a (hardware, model) pair into a [`Strategy`] and turns
//! it into the concrete `llama-server` flags. It is deliberately a *pure*
//! function over explicit [`HardwareProfile`] and [`ModelProfile`] inputs, so
//! every regime is unit-testable with synthetic hardware — no GPU required — in
//! the same style as [`crate::tiers::TierPlan::with_geometry`].

use crate::telemetry::HardwareProfile;
use crate::tiers::ModelProfile;

/// Fraction of free VRAM we are willing to fill before spilling to CPU. Leaving
/// headroom avoids hard OOM during activation/workspace spikes.
const VRAM_FILL_PCT: u64 = 90;
/// Fraction of a block's own size charged as VRAM overhead (scales, workspace).
const BLOCK_OVERHEAD_PCT: u64 = 5;
/// VRAM reserve for a *dense* model: just KV + workspaces, since the file size
/// already counts the model's own attention/FFN weights.
const DENSE_FOOTPRINT_MB: u64 = 1024;
/// Reserve charged before pinning routed experts when the model is MoE.
///
/// Calibrated against measurement, not guessed. On a 6 GB RTX 3060 with
/// Qwen4-35B-A3B (436 MB/block, 41 blocks) a sweep of `--n-cpu-moe` gave:
/// 33 -> 40.7 tok/s (best), 34 -> 39.9, 38 -> 37.8, and 30/32 -> CUDA OOM.
/// The old constant (3750 MB, shared with the dense path) pinned only 3 blocks
/// and emitted 38, ~7.7% off the optimum. llama.cpp needs far less headroom than
/// that when experts stream from RAM, so the MoE reserve is much smaller — but it
/// must stay clear of the OOM cliff, hence the explicit safety margin below.
const MOE_FOOTPRINT_MB: u64 = 1600;
/// Extra VRAM held back so the derived split never lands on the OOM cliff.
///
/// Measured: `--n-cpu-moe` 32 failed to allocate (needed 6175 MB of a 6144 MB
/// card) while 33 loaded. Keeping this many MB in reserve biases the planner
/// toward the safe side of that cliff at the cost of at most one block.
const MOE_OOM_GUARD_MB: u64 = 512;
/// Fraction of a dense model's on-disk size that actually lands in VRAM.
///
/// A Q8_0 GGUF is larger than the VRAM it occupies at run time: llama.cpp keeps
/// some tensors at lower effective precision and does not stage every byte on the
/// GPU. Measured on Gemma-4-E2B Q8_0 (4725 MB on disk) the loaded model used
/// ~2600 MB, so scaling the on-disk size down keeps the fit check honest instead
/// of rejecting models that comfortably fit.
const DENSE_VRAM_FACTOR_PCT: u64 = 70;
/// Context tokens to request when the model's own window is unknown.
const DEFAULT_CONTEXT: u32 = 8192;
/// On a large-VRAM box, the ceiling context is stretched toward.
const MAX_CONTEXT: u32 = 32768;
/// VRAM (MB) above which we consider the GPU "roomy" and stretch context.
const ROOMY_VRAM_MB: u64 = 16 * 1024;

/// The high-level placement decision for a model on a machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strategy {
    /// No usable GPU: everything on the CPU.
    CpuOnly,
    /// The model fits entirely in VRAM: all layers, no offload.
    FullGpu,
    /// MoE model that does not fit: keep experts of the first N layers on CPU
    /// and let llama.cpp cache the rest (`--n-cpu-moe`, `--moe-cache-mib`).
    MoECache,
    /// Dense model that does not fit: offload a prefix of layers to the CPU by
    /// lowering `-ngl`.
    PartialOffload,
}

impl Strategy {
    /// Short label for logs and banners.
    pub fn label(&self) -> &'static str {
        match self {
            Strategy::CpuOnly => "cpu-only",
            Strategy::FullGpu => "full-gpu",
            Strategy::MoECache => "moe-cache",
            Strategy::PartialOffload => "partial-offload",
        }
    }
}

/// A complete, ready-to-apply plan: the chosen strategy plus the exact knob
/// values `llama-server` should receive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdaptationPlan {
    /// Which placement regime was selected.
    pub strategy: Strategy,
    /// Value for `-ngl` (layers offloaded to GPU).
    pub ngl: u32,
    /// Value for `-c` (context tokens).
    pub context: u32,
    /// Value for `--n-cpu-moe`, when the strategy uses it.
    pub n_cpu_moe: Option<u32>,
    /// Value for `--moe-cache-mib`, when the strategy uses it.
    pub moe_cache_mib: Option<u64>,
    /// Static `-ot` rule retained for the non-adaptive paths (empty = none).
    pub ot_rule: String,
    /// Human-readable explanation of why this plan was chosen.
    pub notes: Vec<String>,
}

/// Approximate VRAM cost of one expert block including overhead, in MB.
fn block_cost_mb(expert_block_mb: u64) -> u64 {
    expert_block_mb + expert_block_mb * BLOCK_OVERHEAD_PCT / 100
}

/// Choose a strategy and derive its flags from live hardware + model shape.
///
/// This is the whole adaptation policy in one pure function. Order of
/// consideration matters: no-GPU first (nothing else is possible), then
/// full-fit (best case), then the MoE vs dense split for models that spill.
pub fn plan_for(hw: &HardwareProfile, model: &ModelProfile) -> AdaptationPlan {
    let mut notes = Vec::new();
    let ctx = choose_context(hw, model);

    // 1) No GPU -> CPU only. `-ngl 0` keeps every layer on the CPU.
    if !hw.has_cuda || hw.vram_total_mb == 0 {
        notes.push("no CUDA GPU detected; running fully on the CPU".to_string());
        return AdaptationPlan {
            strategy: Strategy::CpuOnly,
            ngl: 0,
            context: ctx,
            n_cpu_moe: None,
            moe_cache_mib: None,
            ot_rule: String::new(),
            notes,
        };
    }

    // Usable VRAM after the fixed footprint, and after the fill-margin.
    //
    // The footprint reserve differs by model kind: a MoE model needs only a modest
    // shared-attention/workspace allowance because its experts stream from RAM,
    // while a dense model's on-disk size already accounts for its own attention and
    // FFN weights. Both are calibrated against measurement; see the constants.
    let reserve = if model.is_moe() {
        // Guard against the OOM cliff measured just below the optimum split.
        MOE_FOOTPRINT_MB + MOE_OOM_GUARD_MB
    } else {
        DENSE_FOOTPRINT_MB
    };
    let usable = (hw.vram_free_mb * VRAM_FILL_PCT / 100).saturating_sub(reserve);
    // Per-layer and total costs are scaled to *resident* VRAM. For dense models the
    // on-disk Q8_0 size overstates the VRAM the weights occupy, so the dense factor
    // is applied; MoE costs are per routed block already and pass through.
    let per_block = block_cost_mb(model.resident_per_layer_mb(DENSE_VRAM_FACTOR_PCT));
    let blocks = model.geometry.block_count;

    // 2) Does the whole model fit in usable VRAM? For a dense model the on-disk
    //    file size (scaled to residence) is the honest total; for MoE it is the
    //    summed expert blocks.
    let weight_bytes_needed = model.resident_weight_mb(DENSE_VRAM_FACTOR_PCT);
    if weight_bytes_needed <= usable {
        notes.push(format!(
            "model weights (~{weight_bytes_needed} MB) fit in {usable} MB usable VRAM"
        ));
        return AdaptationPlan {
            strategy: Strategy::FullGpu,
            ngl: crate::tiers::OFFLOAD_BLOCK_CEILING.max(blocks),
            context: ctx,
            n_cpu_moe: None,
            moe_cache_mib: None,
            ot_rule: String::new(),
            notes,
        };
    }

    // 3) MoE that spills: keep whole expert weights on the CPU for `--n-cpu-moe N`
    //    layers and let llama.cpp place the remaining layers' experts itself.
    //
    //    We deliberately emit NEITHER a static `-ot ...=CPU` rule NOR a
    //    `--moe-cache-mib` reservation here. Benchmarks on this machine
    //    (gpt-oss-20b, 6 GB GPU, 128 tok) showed:
    //      * static `-ot` split + --n-cpu-moe   -> ~12 tok/s (slow: pins all
    //        offloaded experts to CPU and recomputes them every token);
    //      * `--moe-cache-mib` reserved on top   -> CUDA OOM (it tries to hold the
    //        whole cache in addition to the layers already on the GPU);
    //      * `--n-cpu-moe` alone                 -> ~26 tok/s (~2x) and only ~2.9 GB.
    //    So the fast, safe hybrid is plain `--n-cpu-moe N`: llama.cpp keeps the
    //    layers' experts it can on the GPU and streams the rest, which is exactly
    //    the "hybrid mode" it uses for big MoE models.
    if model.is_moe() {
        let pinned = if per_block == 0 {
            0
        } else {
            (usable / per_block).min(blocks as u64)
        };
        let offloaded = (blocks as u64).saturating_sub(pinned) as u32;
        notes.push(format!(
            "MoE hybrid: ~{per_block} MB/block, {pinned} of {blocks} blocks fit; \
             keeping the first {offloaded} layers' experts on the CPU (--n-cpu-moe) \
             and letting llama.cpp place the rest (no static -ot, no cache reservation)"
        ));
        return AdaptationPlan {
            strategy: Strategy::MoECache,
            ngl: crate::tiers::OFFLOAD_BLOCK_CEILING.max(blocks),
            context: ctx,
            n_cpu_moe: Some(offloaded),
            // Measured slower/OOM-prone on this hardware; see the note above.
            moe_cache_mib: None,
            // Empty: rely on llama.cpp's own expert placement, not a static split.
            ot_rule: String::new(),
            notes,
        };
    }

    // 4) Dense model that spills: offload a prefix of layers so the rest fit.
    let gpu_layers = if per_block == 0 {
        0
    } else {
        (usable / per_block).min(blocks as u64) as u32
    };
    notes.push(format!(
        "dense spill: offloading a prefix of layers, keeping {gpu_layers} of {blocks} on GPU"
    ));
    AdaptationPlan {
        strategy: Strategy::PartialOffload,
        ngl: gpu_layers,
        context: ctx,
        n_cpu_moe: None,
        moe_cache_mib: None,
        ot_rule: String::new(),
        notes,
    }
}

/// Pick a context length: the model's own window, clamped to what is useful,
/// and stretched on a roomy GPU. Never larger than the model can handle.
fn choose_context(hw: &HardwareProfile, model: &ModelProfile) -> u32 {
    let model_max = if model.context_length > 0 {
        model.context_length
    } else {
        DEFAULT_CONTEXT
    };
    if hw.vram_total_mb >= ROOMY_VRAM_MB {
        model_max.min(MAX_CONTEXT)
    } else {
        model_max.min(DEFAULT_CONTEXT)
    }
}

impl AdaptationPlan {
    /// Apply user overrides from the command line on top of the planner's choice.
    ///
    /// `--ctx` forces the context size and `--n-cpu-moe` forces the expert split;
    /// both are for tuning, since the planner's values are arithmetic rather than
    /// measured. A note is recorded so `--print-args` shows what was overridden.
    pub fn with_overrides(mut self, ctx: Option<u32>, n_cpu_moe: Option<u32>) -> Self {
        if let Some(c) = ctx {
            if c != self.context {
                self.notes
                    .push(format!("context overridden: {} -> {c}", self.context));
                self.context = c;
            }
        }
        if let Some(n) = n_cpu_moe {
            if self.n_cpu_moe != Some(n) {
                self.notes
                    .push(format!("--n-cpu-moe overridden: {:?} -> {n}", self.n_cpu_moe));
                self.n_cpu_moe = Some(n);
            }
        }
        self
    }

    /// Free VRAM for a speculative-decoding draft head.
    ///
    /// The draft model loads onto the GPU and needs its own buffer. On a card the
    /// main model already fills, that allocation fails with a CUDA OOM deep in
    /// llama-server's startup. Measured on a 6 GB RTX 3060 with Qwen4 IQ4_XS:
    /// the MTP head wanted ~980 MiB and OOM'd at `--n-cpu-moe 34`, but loaded at 40.
    ///
    /// Each extra CPU-offloaded layer frees roughly one expert block, so this raises
    /// the split just enough to cover `reserve_mb`, reporting the cost. If no further
    /// layers remain, it says so instead of pretending the config will work.
    pub fn reserve_for_draft(&mut self, reserve_mb: u64, block_mb: u64, blocks: u32) -> bool {
        let Some(current) = self.n_cpu_moe else {
            return true; // nothing offloaded to adjust; the strategy did not need it
        };
        if block_mb == 0 {
            return true;
        }
        let extra = reserve_mb.div_ceil(block_mb);
        let wanted = (u64::from(current) + extra).min(u64::from(blocks));
        if wanted == u64::from(current) {
            self.notes.push(
                "WARNING: a draft model needs ~{reserve_mb} MB of VRAM but no layers \
                 remain to offload; this will likely CUDA-OOM. Use a smaller draft \
                 quant, lower --ctx, or drop --spec-draft."
                    .replace("{reserve_mb}", &reserve_mb.to_string()),
            );
            return false;
        }
        self.notes.push(format!(
            "draft model reserve: --n-cpu-moe {current} -> {wanted} to free ~{reserve_mb} MB"
        ));
        self.n_cpu_moe = Some(wanted as u32);
        true
    }

    /// Render the plan as `llama-server` arguments (excluding `-m`, `--port`,
    /// `-t`, `-np`, KV type, which the caller supplies).
    pub fn server_args(&self) -> Vec<String> {
        let mut args = vec![
            "-ngl".to_string(),
            self.ngl.to_string(),
            "-c".to_string(),
            self.context.to_string(),
        ];
        if let Some(n) = self.n_cpu_moe {
            args.push("--n-cpu-moe".to_string());
            args.push(n.to_string());
        }
        if let Some(mib) = self.moe_cache_mib {
            args.push("--moe-cache-mib".to_string());
            args.push(mib.to_string());
        }
        if !self.ot_rule.is_empty() {
            args.push("-ot".to_string());
            args.push(self.ot_rule.clone());
        }
        args
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiers::ModelGeometry;

    fn hw(has_cuda: bool, free: u64, total: u64, ram: u64) -> HardwareProfile {
        HardwareProfile {
            has_cuda,
            vram_free_mb: free,
            vram_total_mb: total,
            ram_avail_mb: ram,
            threads: 8,
        }
    }

    fn model(blocks: u32, block_mb: u64, experts: u32, used: u32, ctx: u32) -> ModelProfile {
        ModelProfile {
            geometry: ModelGeometry {
                block_count: blocks,
                expert_block_mb: block_mb,
                measured: true,
            },
            expert_count: experts,
            expert_used_count: used,
            context_length: ctx,
            // 0 = unknown file size; the tests below set it via dense_model().
            file_size_mb: 0,
        }
    }

    /// A dense model with a real on-disk size (MB), which is what sizes it.
    fn dense_model(blocks: u32, file_mb: u64, ctx: u32) -> ModelProfile {
        ModelProfile {
            geometry: ModelGeometry {
                block_count: blocks,
                expert_block_mb: 0,
                measured: true,
            },
            expert_count: 1,
            expert_used_count: 1,
            context_length: ctx,
            file_size_mb: file_mb,
        }
    }

    #[test]
    fn no_gpu_is_cpu_only() {
        let plan = plan_for(&hw(false, 0, 0, 32000), &model(41, 416, 256, 8, 32768));
        assert_eq!(plan.strategy, Strategy::CpuOnly);
        assert_eq!(plan.ngl, 0);
    }

    #[test]
    fn small_model_on_big_gpu_is_full_gpu() {
        // 8 blocks * 50 MB = 400 MB, trivially fits in 24 GB.
        let plan = plan_for(&hw(true, 22000, 24576, 32000), &model(8, 50, 1, 1, 4096));
        assert_eq!(plan.strategy, Strategy::FullGpu);
        assert!(plan.ngl >= 8);
        assert!(plan.n_cpu_moe.is_none());
    }

    #[test]
    fn big_moe_on_small_gpu_uses_n_cpu_moe_hybrid() {
        // The real Qwen4 shape: 41 blocks * 416 MB = ~17 GB into 6 GB.
        let plan = plan_for(&hw(true, 5747, 6144, 16000), &model(41, 416, 256, 8, 32768));
        assert_eq!(plan.strategy, Strategy::MoECache);
        // Hybrid placement is --n-cpu-moe alone; no cache reservation, no static -ot.
        assert!(plan.n_cpu_moe.unwrap() > 0);
        assert_eq!(plan.moe_cache_mib, None);
        assert!(plan.ot_rule.is_empty());
    }

    #[test]
    fn big_dense_on_small_gpu_partial_offloads() {
        // Dense (expert_count == 1): 40 blocks * 200 MB = 8 GB into 6 GB.
        let plan = plan_for(&hw(true, 5747, 6144, 16000), &model(40, 200, 1, 1, 8192));
        assert_eq!(plan.strategy, Strategy::PartialOffload);
        assert!(plan.ngl < 40);
        assert!(plan.n_cpu_moe.is_none());
    }

    #[test]
    fn server_args_encode_the_moe_hybrid() {
        let plan = plan_for(&hw(true, 5747, 6144, 16000), &model(41, 416, 256, 8, 32768));
        let args = plan.server_args().join(" ");
        // The hybrid is plain --n-cpu-moe: no static -ot, no cache reservation.
        assert!(args.contains("--n-cpu-moe"), "{args}");
        assert!(!args.contains("--moe-cache-mib"), "{args}");
        assert!(!args.contains("-ot"), "{args}");
    }

    #[test]
    fn roomy_gpu_stretches_context_capped_to_model() {
        // Model trained to 32768, roomy GPU -> keep the full window.
        let plan = plan_for(&hw(true, 22000, 24576, 32000), &model(8, 50, 1, 1, 32768));
        assert_eq!(plan.context, 32768);
        // Small GPU -> clamp to the 8192 default.
        let plan = plan_for(&hw(true, 5747, 6144, 16000), &model(41, 416, 256, 8, 32768));
        assert_eq!(plan.context, 8192);
    }

    #[test]
    fn dense_model_that_fits_by_file_size_is_full_gpu() {
        // Regression: the Gemma-4-E2B shape. 35 blocks, 4725 MB on disk, 6 GB GPU.
        // Before the fix, the 145 MB expert fallback made this look like 5.3 GB of
        // "expert blocks" and it was wrongly partial-offloaded at -ngl 9 (~26 tok/s)
        // when it actually fits fully on GPU at -ngl 99 (~84 tok/s).
        let plan = plan_for(&hw(true, 5815, 6144, 12000), &dense_model(35, 4725, 131072));
        assert_eq!(plan.strategy, Strategy::FullGpu, "{:?}", plan.notes);
        assert!(plan.ngl >= 35);
        assert!(plan.n_cpu_moe.is_none());
    }

    #[test]
    fn empty_ot_rule_omits_flag() {
        // FullGpu emits no -ot, so server_args must not contain one.
        let plan = plan_for(&hw(true, 22000, 24576, 32000), &model(8, 50, 1, 1, 4096));
        assert!(!plan.server_args().iter().any(|a| a == "-ot"));
    }
}


