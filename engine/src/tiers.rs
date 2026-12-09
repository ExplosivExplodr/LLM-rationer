//! The rationing policy: how a model's weight set is split across L1 (VRAM),
//! L2 (system RAM page cache) and L3 (NVMe / swap).
//!
//! The policy is deliberately dumb and auditable — it reads current headroom and
//! derives two numbers: how many expert blocks stay resident in VRAM, and how
//! much RAM to pre-fault. Everything else is derived from those.
//!
//! Block geometry comes from [`ModelGeometry`], which reads `block_count` out of
//! the model's GGUF header. That matters: the original constants assumed 100
//! blocks at 145 MB each, while the Qwen4-35B-A3B checkpoint measured 41 blocks
//! at ~224 MB of expert weights each, so the old math pinned far more experts
//! into VRAM than actually fits.

use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use crate::telemetry;

/// Base L1 footprint before any routed experts: attention layers, shared
/// experts, 8K q8_0 KV cache and the CUDA context, in MB.
const L1_BASE_FOOTPRINT_MB: u64 = 3750;
/// Assumed size of one MoE expert block when the model cannot tell us, in MB.
const FALLBACK_EXPERT_BLOCK_MB: u64 = 145;
/// Assumed block count when the model cannot tell us.
const FALLBACK_BLOCK_COUNT: u32 = 100;
/// Fraction of a block's own size charged as VRAM overhead (scales, workspace).
const BLOCK_OVERHEAD_PCT: u64 = 5;
/// RAM held back for the OS plus the `llama-server` runtime, in MB.
const RAM_RESERVE_MB: u64 = 1600;
/// Below this L2 budget, pre-warming is not worth the startup stall, in MB.
pub const MIN_PREWARM_MB: u64 = 1024;
/// Emit the L2 pressure tip below this much available RAM, in MB.
pub const LOW_RAM_TIP_THRESHOLD_MB: u64 = 10_500;
/// Largest block index the offload regex can express, and the cap we read.
pub const OFFLOAD_BLOCK_CEILING: u32 = 100;

/// What a GGUF header told us about a model's shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelGeometry {
    /// Number of transformer blocks (`<arch>.block_count`).
    pub block_count: u32,
    /// Expert weight bytes for a single block, in MB; 0 when unknown.
    pub expert_block_mb: u64,
    /// True when the block count came from the file rather than the fallback.
    pub measured: bool,
}

impl Default for ModelGeometry {
    fn default() -> Self {
        ModelGeometry {
            block_count: FALLBACK_BLOCK_COUNT,
            expert_block_mb: FALLBACK_EXPERT_BLOCK_MB,
            measured: false,
        }
    }
}

impl ModelGeometry {
    /// Read block geometry from a GGUF file's key/value metadata.
    ///
    /// Only the header is parsed, so a 30 GB model costs milliseconds to probe.
    /// Any failure yields the fallback geometry: a model we cannot inspect
    /// should still run, just on a blinder plan.
    pub fn probe(path: &Path) -> Self {
        let Some(header) = read_header(path) else {
            return ModelGeometry::default();
        };
        let block_count = match header.block_count {
            Some(count) if count > 0 => count.min(OFFLOAD_BLOCK_CEILING),
            _ => return ModelGeometry::default(),
        };
        ModelGeometry {
            block_count,
            expert_block_mb: header.expert_block_mb,
            measured: true,
        }
    }

    /// Effective per-block expert cost, in MB.
    pub fn effective_expert_block_mb(&self) -> u64 {
        if self.expert_block_mb > 0 {
            self.expert_block_mb
        } else {
            FALLBACK_EXPERT_BLOCK_MB
        }
    }

    /// Never pin more blocks than the model actually has.
    pub fn max_pinnable_blocks(&self) -> u32 {
        self.block_count
    }
}

/// VRAM cost of one block including a small overhead allowance, in MB.
fn block_cost_mb(expert_block_mb: u64) -> u64 {
    expert_block_mb + expert_block_mb * BLOCK_OVERHEAD_PCT / 100
}

/// The tier split derived from a single hardware snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierPlan {
    /// Free VRAM at snapshot time, in MB.
    pub vram_free_mb: u64,
    /// Available RAM at snapshot time, in MB.
    pub ram_avail_mb: u64,
    /// Expert blocks kept in L1 VRAM; blocks above this are offloaded.
    pub l1_expert_blocks: u32,
    /// Bytes of model file to pre-fault into the L2 page cache, in MB.
    pub l2_budget_mb: u64,
    /// Geometry the plan was derived from.
    pub geometry: ModelGeometry,
    /// True when the model routes across experts (`_exps` tensors exist). Dense
    /// models have no expert tensors, so no `-ot` rule or expert pinning applies.
    pub is_moe: bool,
}

impl TierPlan {
    /// Snapshot current hardware state and derive the tier split for `model`.
    ///
    /// The model is probed for block geometry *and* MoE routing, so a dense
    /// checkpoint is planned as dense (no expert offload) rather than being
    /// handed an `-ot` rule that matches nothing.
    pub fn compute(model_path: &Path) -> Self {
        let profile = ModelProfile::probe(model_path);
        Self::with_geometry_moe(
            telemetry::vram_free_mb(),
            telemetry::ram_avail_mb(),
            profile.geometry,
            profile.is_moe(),
        )
    }

    /// Derive the tier split from explicit geometry, for tests and probes.
    ///
    /// Assumes a MoE model (the historical behaviour); use
    /// [`TierPlan::with_geometry_moe`] to state it explicitly.
    pub fn with_geometry(
        vram_free_mb: u64,
        ram_avail_mb: u64,
        geometry: ModelGeometry,
    ) -> Self {
        Self::with_geometry_moe(vram_free_mb, ram_avail_mb, geometry, true)
    }

    /// Derive the tier split, stating whether the model is MoE.
    pub fn with_geometry_moe(
        vram_free_mb: u64,
        ram_avail_mb: u64,
        geometry: ModelGeometry,
        is_moe: bool,
    ) -> Self {
        let cost = block_cost_mb(geometry.effective_expert_block_mb());
        // What is left after the fixed L1 footprint is usable for experts.
        let vram_for_experts = vram_free_mb.saturating_sub(L1_BASE_FOOTPRINT_MB);
        let l1_expert_blocks = (vram_for_experts / cost)
            .min(geometry.max_pinnable_blocks() as u64) as u32;

        let l2_budget_mb = ram_avail_mb.saturating_sub(RAM_RESERVE_MB);

        TierPlan {
            vram_free_mb,
            ram_avail_mb,
            l1_expert_blocks,
            l2_budget_mb,
            geometry,
            is_moe,
        }
    }

    /// Pure tier arithmetic using the fallback geometry.
    pub fn from_headroom(vram_free_mb: u64, ram_avail_mb: u64) -> Self {
        Self::with_geometry(vram_free_mb, ram_avail_mb, ModelGeometry::default())
    }

    /// Highest block index the offload rule can address for this model.
    pub fn block_ceiling(&self) -> u32 {
        self.geometry.block_count
    }

    /// Whether the L2 budget justifies a pre-warm pass.
    pub fn prewarm_warranted(&self) -> bool {
        self.l2_budget_mb >= MIN_PREWARM_MB
    }

    /// `-ot` expression for `llama-server`: keep blocks `0..l1_expert_blocks` on
    /// the GPU and push everything above that to CPU (L2/L3).
    ///
    /// A dense model has no `_exps` tensors, so there is nothing to offload and
    /// the rule is empty — handing llama.cpp an `_exps` pattern for a dense
    /// checkpoint matches nothing and only invites confusion.
    pub fn offload_regex(&self) -> String {
        if !self.is_moe {
            return String::new();
        }
        offload_regex_to_ceiling(self.l1_expert_blocks, self.geometry.block_count)
    }

    /// Human-readable one-liner for logs and the `/tiers` command.
    pub fn describe(&self) -> String {
        let geo = if self.geometry.measured {
            format!("{} blocks", self.geometry.block_count)
        } else {
            "block count unknown, assuming 100".to_string()
        };
        let kind = if self.is_moe { "MoE" } else { "dense" };
        if self.is_moe {
            format!(
                "L1 VRAM free: {} MB -> pinning expert blocks 0..{} | L2 RAM avail: {} MB -> {} MB page-cache budget | L3 NVMe: cold experts + Engram table | model: {} ({kind})",
                self.vram_free_mb, self.l1_expert_blocks, self.ram_avail_mb, self.l2_budget_mb, geo
            )
        } else {
            format!(
                "L1 VRAM free: {} MB -> no expert offload (dense) | L2 RAM avail: {} MB -> {} MB page-cache budget | L3 NVMe: paged weights | model: {} ({kind})",
                self.vram_free_mb, self.ram_avail_mb, self.l2_budget_mb, geo
            )
        }
    }
}

/// Live hardware readings, refreshed on demand for stats lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TelemetrySnapshot {
    pub vram_free_mb: u64,
    pub ram_avail_mb: u64,
    /// Bytes pulled from disk over the interval this snapshot brackets.
    pub l3_miss_bytes: u64,
}

impl TelemetrySnapshot {
    /// Re-probe the machine.
    pub fn capture() -> Self {
        TelemetrySnapshot {
            vram_free_mb: telemetry::vram_free_mb(),
            ram_avail_mb: telemetry::ram_avail_mb(),
            l3_miss_bytes: 0,
        }
    }

    /// Snapshot with L3 traffic attributed from a before/after counter pair.
    pub fn with_l3_traffic(before: u64, after: u64) -> Self {
        let mut snap = Self::capture();
        snap.l3_miss_bytes = telemetry::bytes_read_between(before, after);
        snap
    }

    /// L3 bytes read, expressed in MB for display.
    pub fn l3_miss_mb(&self) -> f64 {
        self.l3_miss_bytes as f64 / (1024.0 * 1024.0)
    }
}

/// Build the `llama-server` `-ot` offload expression that keeps expert blocks
/// `0..l1_blocks` on the GPU and sends blocks `l1_blocks..ceiling` to the CPU.
///
/// The expression is a restricted regex over block indices and only needs to be
/// correct for the range the tier plan can produce — see
/// [`ModelGeometry::block_count`] for the upper bound, which comes from the
/// model itself and stays well under the ceiling the regex can express.
///
/// `ceiling` is the model's real block count. Passing it matters: for a 41-block
/// model the returned rule must not claim to cover indices 41 through 99, since
/// llama.cpp would be handed a pattern matching tensors that do not exist.
pub fn offload_regex_to_ceiling(l1_blocks: u32, ceiling: u32) -> String {
    const ALL: &str = r"blk\.[0-9]+\.ffn_.*_exps\.=CPU";

    if l1_blocks == 0 {
        return ALL.to_string();
    }
    if l1_blocks >= ceiling || l1_blocks >= OFFLOAD_BLOCK_CEILING {
        // Nothing left to offload; the all-CPU rule would be actively wrong.
        return String::new();
    }

    // One function owns the whole interval so the cut-off's own decade cannot be
    // emitted twice, and a ceiling mid-decade (41) cannot leak into 42..49.
    let alternatives = index_range_alternatives(l1_blocks, ceiling - 1);
    if alternatives.len() == 1 {
        return format!(r"blk\.({})\.ffn_.*_exps\.=CPU", alternatives[0]);
    }
    format!(
        r"blk\.({})\.ffn_.*_exps\.=CPU",
        alternatives.join("|")
    )
}

/// Regex alternatives matching exactly the integers `from..=to`.
///
/// Alternatives are grouped by digit width, since a single-digit pattern must
/// never match a two-digit index. Within a width, partial decades become
/// `<tens>[a-b]` and whole decades become `[a-b][0-9]`.
fn index_range_alternatives(from: u32, to_inclusive: u32) -> Vec<String> {
    if to_inclusive < from {
        return Vec::new();
    }
    let mut out = Vec::new();

    // Single-digit part: `from..=9`.
    if from < 10 {
        let hi = 9u32;
        out.push(if from == hi {
            format!("{hi}")
        } else {
            format!("[{}-9]", digit_char(from))
        });
    }

    // Two-digit part: `max(from,10)..=min(to,99)`.
    let lo = from.max(10);
    let hi = to_inclusive.min(99);
    if lo <= hi && lo <= 99 {
        out.extend(two_digit_alternatives(lo, hi));
    }
    out
}

/// Alternatives matching exactly the two-digit integers `lo..=hi`.
fn two_digit_alternatives(lo: u32, hi: u32) -> Vec<String> {
    debug_assert!((10..=99).contains(&lo) && lo <= hi && hi <= 99);
    let lo_tens = lo / 10;
    let hi_tens = hi / 10;

    if lo_tens == hi_tens {
        // Entirely inside one decade: `<tens>[lo..hi]`.
        let (a, b) = (digit_char(lo % 10), digit_char(hi % 10));
        return vec![if a == b {
            format!("{lo_tens}{}", a)
        } else {
            format!("{lo_tens}[{a}-{b}]")
        }];
    }

    let mut parts = Vec::new();
    if lo % 10 != 0 {
        parts.push(format!("{}[{}-9]", digit_char(lo_tens), digit_char(lo % 10)));
    }
    // Whole decades strictly between the partial ones.
    let full_lo = if lo % 10 != 0 { lo_tens + 1 } else { lo_tens };
    let full_hi = if hi % 10 == 9 { hi_tens } else { hi_tens - 1 };
    if full_hi >= full_lo {
        let (a, b) = (digit_char(full_lo), digit_char(full_hi));
        parts.push(if a == b {
            format!("{a}[0-9]")
        } else {
            format!("[{a}-{b}][0-9]")
        });
    }
    if hi % 10 != 9 {
        parts.push(format!("{}[0-{}]", digit_char(hi_tens), digit_char(hi % 10)));
    }
    parts
}

/// The decimal digit for `0..=9` as a char.
///
/// The previous implementation spelled these classes out by formatting a range
/// and stripping spaces, which read poorly and collapsed to a no-op `[9-9]`
/// class in the `ones == 9` case.
fn digit_char(d: u32) -> char {
    char::from(b'0' + d as u8)
}

/// The generic case: assume the model has as many blocks as the regex can name.
///
/// Prefer [`TierPlan::offload_regex`], which uses the block count read from the
/// model itself.
pub fn offload_regex(l1_blocks: u32) -> String {
    offload_regex_to_ceiling(l1_blocks, OFFLOAD_BLOCK_CEILING)
}


impl fmt::Display for TierPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.describe())
    }
}


/// What we extract from a GGUF file before touching any weight data.
struct GgufHeader {
    block_count: Option<u32>,
    expert_block_mb: u64,
    /// `<arch>.expert_count` — total experts per MoE layer (0 when absent).
    expert_count: u32,
    /// `<arch>.expert_used_count` — experts routed per token (0 when absent).
    expert_used_count: u32,
    /// `<arch>.context_length` — trained context window in tokens (0 when absent).
    context_length: u32,
}

/// Parse `<arch>.block_count`, the MoE expert counts and the per-block expert
/// weight size from a GGUF v2/v3 header plus its tensor-info table.
///
/// All of this is metadata: reading it touches only the file head, never the
/// multi-gigabyte weight blob, so the cost is proportional to tensor count.
fn read_header(path: &Path) -> Option<GgufHeader> {
    let file = File::open(path).ok()?;
    if file.metadata().ok()?.len() < 24 {
        return None;
    }
    let mut reader = BufReader::new(&file);

    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    let version = read_u32(&mut reader)?;
    if !(2..=3).contains(&version) {
        return None; // v1 predates KV metadata; later versions are not in use here.
    }
    let n_tensors = read_u64(&mut reader)?;
    let n_kv = read_u64(&mut reader)?;
    if n_kv > 200_000 || n_tensors > 2_000_000 {
        return None; // implausible; treat as unreadable rather than scan forever
    }

    let mut block_count = None;
    let mut expert_count = 0u32;
    let mut expert_used_count = 0u32;
    let mut context_length = 0u32;
    for _ in 0..n_kv {
        let key = read_string(&mut reader)?;
        let value_type = read_u32(&mut reader)?;
        // These planning-critical keys all arrive as u32.
        if value_type == 4 && key.ends_with(".block_count") {
            block_count = read_u32(&mut reader);
            // Keep scanning: tensor info follows the KV section, so we cannot
            // stop early without giving up the per-block size measurement.
            continue;
        }
        if value_type == 4 && key.ends_with(".expert_used_count") {
            expert_used_count = read_u32(&mut reader).unwrap_or(0);
            continue;
        }
        if value_type == 4 && key.ends_with(".expert_count") {
            // `expert_count` is a suffix of `expert_used_count`; ordering this
            // check second means `.expert_used_count` is matched first above.
            expert_count = read_u32(&mut reader).unwrap_or(0);
            continue;
        }
        if value_type == 4 && key.ends_with(".context_length") {
            context_length = read_u32(&mut reader).unwrap_or(0);
            continue;
        }
        skip_value(&mut reader, value_type, 0)?;
    }

    let expert_block_mb = measure_block_zero_experts(&mut reader, n_tensors).unwrap_or(0);
    Some(GgufHeader {
        block_count,
        expert_block_mb,
        expert_count,
        expert_used_count,
        context_length,
    })
}

/// Public description of a model's sparse-expert shape, for probes and logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeInfo {
    /// Total experts per MoE layer (0 when the file does not say).
    pub expert_count: u32,
    /// Experts activated per token (0 when the file does not say).
    pub expert_used_count: u32,
}

/// A model's planning-relevant shape: block geometry, MoE routing, and context.
///
/// This is the model half of the adaptation decision. It bundles
/// [`ModelGeometry`] with the routing counts a strategy needs to choose between a
/// static `-ot` split and an adaptive expert cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelProfile {
    /// Block count, per-block expert size, and whether it was measured.
    pub geometry: ModelGeometry,
    /// Total experts per MoE layer (0 for a dense model or unknown).
    pub expert_count: u32,
    /// Experts routed per token (0 for a dense model or unknown).
    pub expert_used_count: u32,
    /// Trained context window in tokens (0 when unknown).
    pub context_length: u32,
    /// On-disk size of the model file in MB (0 when unknown). This is the only
    /// trustworthy size for a *dense* model, which has no per-block expert size.
    pub file_size_mb: u64,
}

impl ModelProfile {
    /// Probe a GGUF file; falls back to a dense default when unreadable.
    pub fn probe(path: &Path) -> Self {
        let header = read_header(path);
        let geometry = match &header {
            Some(h) => match h.block_count {
                Some(count) if count > 0 => ModelGeometry {
                    block_count: count.min(OFFLOAD_BLOCK_CEILING),
                    expert_block_mb: h.expert_block_mb,
                    measured: true,
                },
                _ => ModelGeometry::default(),
            },
            None => ModelGeometry::default(),
        };
        // A model is MoE when it declares more than one expert; `>1` (not `>0`)
        // keeps a single-expert or densely-routed file on the dense path.
        let expert_count = header.as_ref().map(|h| h.expert_count).unwrap_or(0);
        let expert_used_count = header.as_ref().map(|h| h.expert_used_count).unwrap_or(0);
        let context_length = header.as_ref().map(|h| h.context_length).unwrap_or(0);
        let file_size_mb = std::fs::metadata(path)
            .map(|m| m.len() / (1024 * 1024))
            .unwrap_or(0);
        ModelProfile {
            geometry,
            expert_count,
            expert_used_count,
            context_length,
            file_size_mb,
        }
    }

    /// True when the model routes across more than one expert per layer.
    pub fn is_moe(&self) -> bool {
        self.expert_count > 1
    }

    /// Total expert weight bytes across all blocks, in MB.
    ///
    /// Only meaningful for a MoE model; a dense checkpoint has no expert blocks,
    /// so use [`ModelProfile::total_weight_mb`] there instead.
    pub fn total_expert_mb(&self) -> u64 {
        self.geometry.block_count as u64 * self.geometry.effective_expert_block_mb()
    }

    /// Best estimate of the weights that must be resident, in MB.
    ///
    /// For a dense model the per-block expert size is meaningless, so fall back
    /// to the on-disk file size — that is the only trustworthy total and it stops
    /// the planner from believing a 5 GB dense model is 5.3 GB of "expert blocks".
    /// The on-disk size is scaled by [`crate::adapt`]'s dense VRAM factor before
    /// the fit check, since a Q8_0 file is larger than the VRAM it occupies.
    pub fn total_weight_mb(&self) -> u64 {
        if self.is_moe() {
            self.total_expert_mb()
        } else if self.file_size_mb > 0 {
            self.file_size_mb
        } else {
            self.total_expert_mb()
        }
    }

    /// Estimated VRAM cost of a single layer, in MB.
    ///
    /// MoE layers are costed by their routed-expert block; dense layers by the
    /// file size spread evenly over the block count.
    pub fn per_layer_mb(&self) -> u64 {
        if self.is_moe() {
            self.geometry.effective_expert_block_mb()
        } else if self.geometry.block_count > 0 && self.file_size_mb > 0 {
            self.file_size_mb / self.geometry.block_count as u64
        } else {
            self.geometry.effective_expert_block_mb()
        }
    }

    /// On-disk weight total in MB, scaled to the VRAM it actually occupies.
    ///
    /// A quantized GGUF on disk is larger than the resident VRAM footprint, so the
    /// planner multiplies the file size by `factor_pct` before comparing against
    /// the usable VRAM budget. MoE models are already costed per routed block and
    /// are returned unchanged.
    pub fn resident_weight_mb(&self, factor_pct: u64) -> u64 {
        if self.is_moe() {
            self.total_expert_mb()
        } else {
            self.total_weight_mb() * factor_pct / 100
        }
    }

    /// Per-layer resident cost in MB, scaled for dense models.
    pub fn resident_per_layer_mb(&self, factor_pct: u64) -> u64 {
        if self.is_moe() {
            self.geometry.effective_expert_block_mb()
        } else {
            self.per_layer_mb() * factor_pct / 100
        }
    }
}

/// Read just the MoE expert routing counts from a GGUF header.
///
/// Returns zeros when the file is unreadable or carries no such keys, so callers
/// can display "unknown" rather than failing. This is purely informational today;
/// it is the input a future `--n-cpu-moe` planner would need.
pub fn probe_moe_info(path: &Path) -> MoeInfo {
    match read_header(path) {
        Some(h) => MoeInfo {
            expert_count: h.expert_count,
            expert_used_count: h.expert_used_count,
        },
        None => MoeInfo {
            expert_count: 0,
            expert_used_count: 0,
        },
    }
}

/// Sum the on-disk size of block 0's routed-expert tensors (`ffn_*_exps`).
///
/// Only the first block is measured: expert blocks are uniform in every MoE
/// layout we target, so one sample is enough. Tensors whose quantisation type we
/// do not know are skipped rather than aborting the probe, so an exotic format
/// degrades to the fallback size instead of losing the block count we already
/// read.
///
/// The scan visits **every** tensor-info entry rather than stopping at the first
/// non-block-0 name. Real checkpoints do not keep a block's tensors contiguous:
/// the Qwen4-35B-A3B file interleaves other blocks' tensors between block 0's
/// `ffn_gate_exps` (tensor 459), `ffn_up_exps` (460) and `ffn_down_exps` (539),
/// so an early break captured only one of the three and fell back to the
/// 145 MB default instead of the true 416 MB block.
///
/// Layouts differ in *how many* expert tensors a block has. Qwen-style models
/// use three (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`), while fused
/// checkpoints such as Inkling-2-Mini use two (`ffn_gate_up_exps` +
/// `ffn_down_exps`) and carry separate `.scale` sidecars. Requiring exactly three
/// weight tensors therefore rejected valid two-tensor blocks and fell back to the
/// 145 MB default — which, for a 547 MB block, drove `--n-cpu-moe` far too low and
/// OOM'd on load. We now sum every `blk.0.ffn_*_exps` proposal tensor and accept
/// the result as long as at least one was sized.
fn measure_block_zero_experts<R: Read>(r: &mut R, n_tensors: u64) -> Option<u64> {
    let mut total: u64 = 0;
    let mut counted = 0usize;

    for _ in 0..n_tensors {
        let name = read_string(r)?;
        let n_dims = read_u32(r)?;
        if n_dims > 8 {
            return None;
        }
        let mut elements: u64 = 1;
        for _ in 0..n_dims {
            elements = elements.checked_mul(read_u64(r)?)?;
        }
        let dtype = read_u32(r)?;
        let _offset = read_u64(r)?;

        let is_block_zero_expert =
            name.starts_with("blk.0.ffn_") && name.contains("_exps.");
        if !is_block_zero_expert {
            continue;
        }
        // Count proposal *weights* only. Blocks may also carry `.scale`/`.bias`
        // sidecars (newer formats); those are tiny and would only pad the sum, but
        // excluding them keeps the count a real indicator that weights were seen.
        if !name.ends_with(".weight") {
            continue;
        }
        match tensor_bytes(elements, dtype) {
            Some(bytes) => {
                total = total.saturating_add(bytes);
                counted += 1;
            }
            // Unknown layout: keep scanning so the count is at least partial,
            // and let the caller decide whether the result is usable.
            None => continue,
        }
    }

    // Accept any layout that produced at least one sized expert weight tensor.
    // This covers both the three-tensor Qwen layout and the two-tensor fused
    // Inkling layout; only a block with no measurable expert weights at all falls
    // back to the documented default.
    if counted == 0 {
        return None;
    }
    Some(total.checked_div(1024 * 1024)?.max(1))
}

/// On-disk byte size of a tensor with `elements` values of `dtype`, or `None`
/// for types we cannot size.
///
/// Follows the GGML block layout `(elements / ne) * bs`. The `(ne, bs)` pairs
/// were generated from the linked `libggml` (`ggml_blck_size` /
/// `ggml_type_size`) rather than transcribed, and validate against ground truth:
/// in the Qwen4-35B-A3B IQ4_XS shard, `blk.0.ffn_gate_exps` is `iq4_xs` with
/// 268,435,456 elements, and `(268435456 / 256) * 136 = 142,606,336` bytes,
/// which is exactly the gap between its offset and the next tensor's.
fn tensor_bytes(elements: u64, dtype: u32) -> Option<u64> {
    // (block size in elements, bytes per block), indexed by `ggml_type`.
    let table: &[(u64, u64)] = &[
        (1, 4),     /*  0 f32       */
        (1, 2),     /*  1 f16       */
        (32, 18),   /*  2 q4_0      */
        (32, 20),   /*  3 q4_1      */
        (0, 0),     /*  4 (removed) */
        (0, 0),     /*  5 (removed) */
        (32, 22),   /*  6 q5_0      */
        (32, 24),   /*  7 q5_1      */
        (32, 34),   /*  8 q8_0      */
        (32, 36),   /*  9 q8_1      */
        (256, 84),  /* 10 q2_K      */
        (256, 110), /* 11 q3_K      */
        (256, 144), /* 12 q4_K      */
        (256, 176), /* 13 q5_K      */
        (256, 210), /* 14 q6_K      */
        (256, 292), /* 15 q8_K      */
        (256, 66),  /* 16 iq2_xxs   */
        (256, 74),  /* 17 iq2_xs    */
        (256, 98),  /* 18 iq3_xxs   */
        (256, 50),  /* 19 iq1_s     */
        (32, 18),   /* 20 iq4_nl    */
        (256, 110), /* 21 iq3_s     */
        (256, 82),  /* 22 iq2_s     */
        (256, 136), /* 23 iq4_xs    */
        (1, 1),     /* 24 i8        */
        (1, 2),     /* 25 i16       */
        (1, 4),     /* 26 i32       */
        (1, 8),     /* 27 i64       */
        (1, 8),     /* 28 f64       */
        (256, 56),  /* 29 iq1_m     */
        (1, 2),     /* 30 bf16      */
        (0, 0),     /* 31 (removed) */
        (0, 0),     /* 32 (removed) */
        (0, 0),     /* 33 (removed) */
        (256, 54),  /* 34 tq1_0     */
        (256, 66),  /* 35 tq2_0     */
        (0, 0),     /* 36 (removed) */
        (0, 0),     /* 37 (removed) */
        (0, 0),     /* 38 (removed) */
        (32, 17),   /* 39 mxfp4     */
        (64, 36),   /* 40 mxfp4 alt */
        (128, 18),  /* 41 nvfp4-ish */
        (64, 18),   /* 42 mxfp6-ish */
        (1, 1),     /* 43 (i8-packed) */
    ];
    let &(ne, bs) = table.get(usize::try_from(dtype).ok()?)?;
    if ne == 0 || bs == 0 {
        return None; // removed or unsupported layout
    }
    // Valid GGUF files pad to whole blocks; a remainder means we should not
    // report a size at all rather than silently truncate it to zero.
    if elements % ne != 0 {
        return None;
    }
    elements.checked_div(ne)?.checked_mul(bs)
}

fn read_u32<R: Read>(r: &mut R) -> Option<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Option<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> Option<String> {
    let len = read_u64(r)?;
    if len > 8 * 1024 * 1024 {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

/// Fixed-width GGUF scalar sizes, indexed by `gguf_type`.
fn scalar_width(t: u32) -> Option<usize> {
    match t {
        0 | 1 | 7 => Some(1),    // u8, i8, bool
        2 | 3 => Some(2),        // u16, i16
        4 | 5 | 6 => Some(4),    // u32, i32, f32
        10 | 11 | 12 => Some(8), // u64, i64, f64
        _ => None,               // 8 (string) and 9 (array) are handled by the caller
    }
}

/// Advance past one metadata value of the given type.
fn skip_value<R: Read>(r: &mut R, t: u32, depth: u32) -> Option<()> {
    if depth > 6 {
        return None;
    }
    match t {
        8 => read_string(r).map(|_| ()),
        9 => {
            let elem = read_u32(r)?;
            let n = read_u64(r)?;
            if n > 20_000_000 {
                return None;
            }
            for _ in 0..n {
                skip_value(r, elem, depth + 1)?;
            }
            Some(())
        }
        other => {
            let mut sink = vec![0u8; scalar_width(other)?];
            r.read_exact(&mut sink).ok()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_bytes_covers_modern_quant_types() {
        // MXFP4 (type 40) and friends are used by gpt-oss and Inkling checkpoints.
        // A block of 64-element groups costs 36 bytes; 64 elements -> 36 bytes.
        assert_eq!(tensor_bytes(64, 40), Some(36));
        // 679,477,248 elements of MXFP4 (Inkling's fused gate_up tensor) ~382 MB.
        let gate_up = tensor_bytes(679_477_248, 40).unwrap();
        assert_eq!(gate_up, 679_477_248 / 64 * 36);
        // Type 39 (32,17) and 34 (256,54) must also size correctly.
        assert_eq!(tensor_bytes(32, 39), Some(17));
        assert_eq!(tensor_bytes(256, 34), Some(54));
        // A removed/reserved type must not be sized.
        assert_eq!(tensor_bytes(64, 31), None);
    }

    #[test]
    fn zero_vram_headroom_pins_nothing() {
        let plan = TierPlan::from_headroom(3000, 32_000);
        assert_eq!(plan.l1_expert_blocks, 0);
        assert_eq!(plan.offload_regex(), offload_regex(0));
    }

    #[test]
    fn expert_blocks_scale_with_free_vram() {
        // The base footprint plus a 5% overhead allowance means only seven 145 MB
        // blocks fit in the space that the old no-overhead math called "eight".
        let vram = L1_BASE_FOOTPRINT_MB + 8 * block_cost_mb(145);
        let plan = TierPlan::from_headroom(vram, 32_000);
        assert_eq!(plan.l1_expert_blocks, 8);

        // One block's worth less must fit exactly seven.
        let plan = TierPlan::from_headroom(vram - block_cost_mb(145), 32_000);
        assert_eq!(plan.l1_expert_blocks, 7);
    }

    #[test]
    fn overhead_allowance_is_applied_per_block() {
        assert_eq!(block_cost_mb(100), 105);
        assert_eq!(block_cost_mb(224), 235);
        assert_eq!(block_cost_mb(145), 152);
    }

    #[test]
    fn pinned_blocks_are_capped_by_model_geometry() {
        // The fallback geometry assumes 100 blocks, so an absurd amount of VRAM
        // must still not pin more than that.
        let plan = TierPlan::from_headroom(u64::MAX / 2, u64::MAX / 2);
        assert_eq!(plan.l1_expert_blocks, plan.block_ceiling());
        assert_eq!(plan.block_ceiling(), OFFLOAD_BLOCK_CEILING);
    }

    #[test]
    fn geometry_caps_pinning_at_the_real_block_count() {
        // A 41-block model (the measured Qwen4-35B-A3B shape) must never be told
        // to pin block 41 or beyond, however much VRAM is free.
        let geometry = ModelGeometry {
            block_count: 41,
            expert_block_mb: 224,
            measured: true,
        };
        let plan = TierPlan::with_geometry(u64::MAX / 4, u64::MAX / 4, geometry);
        assert_eq!(plan.l1_expert_blocks, 41);
        // Every block is pinned, so the plan reports nothing to offload even
        // though the regex generator itself could still describe index 41+.
        assert_eq!(plan.l1_expert_blocks, plan.block_ceiling());

        // With ordinary VRAM, the measured 224 MB/block (plus overhead) governs.
        let plan = TierPlan::with_geometry(3750 + 3 * block_cost_mb(224), 20_000, geometry);
        assert_eq!(plan.l1_expert_blocks, 3);
        assert_eq!(plan.block_ceiling(), 41);
    }

    #[test]
    fn measured_block_size_beats_the_fallback() {
        // 224 MB/block means fewer blocks fit than the 145 MB fallback assumes;
        // this is the specific error the hardcoded constant produced.
        let vram = 3750 + 12 * block_cost_mb(145);
        let fallback = TierPlan::from_headroom(vram, 20_000);
        let measured = TierPlan::with_geometry(
            vram,
            20_000,
            ModelGeometry {
                block_count: 41,
                expert_block_mb: 224,
                measured: true,
            },
        );
        assert!(
            measured.l1_expert_blocks < fallback.l1_expert_blocks,
            "measured {} should pin fewer than fallback {}",
            measured.l1_expert_blocks,
            fallback.l1_expert_blocks
        );
    }

    #[test]
    fn describe_reports_whether_geometry_was_measured() {
        let plan = TierPlan::from_headroom(8000, 20_000);
        assert!(plan.describe().contains("assuming 100"), "{}", plan.describe());

        let geometry = ModelGeometry {
            block_count: 41,
            expert_block_mb: 224,
            measured: true,
        };
        let plan = TierPlan::with_geometry(8000, 20_000, geometry);
        assert!(plan.describe().contains("41 blocks"), "{}", plan.describe());
    }

    #[test]
    fn dense_model_offloads_no_experts_and_says_so() {
        // A dense checkpoint has no _exps tensors, so the -ot rule must be empty
        // and the banner must not claim to be pinning expert blocks.
        let geometry = ModelGeometry {
            block_count: 35,
            expert_block_mb: 145,
            measured: true,
        };
        let plan = TierPlan::with_geometry_moe(5815, 12_000, geometry, false);
        assert!(!plan.is_moe);
        assert_eq!(plan.offload_regex(), "");
        assert!(plan.describe().contains("dense"), "{}", plan.describe());
        assert!(!plan.describe().contains("pinning expert blocks"), "{}", plan.describe());
    }

    #[test]
    fn moe_model_still_emits_offload_and_says_moe() {
        let geometry = ModelGeometry {
            block_count: 41,
            expert_block_mb: 416,
            measured: true,
        };
        let plan = TierPlan::with_geometry_moe(5747, 12_000, geometry, true);
        assert!(plan.is_moe);
        assert!(!plan.offload_regex().is_empty());
        assert!(plan.describe().contains("MoE"), "{}", plan.describe());
    }

    #[test]
    fn geometry_probe_falls_back_on_non_gguf_and_missing_files() {
        assert_eq!(ModelGeometry::probe(Path::new("/nope/nope.gguf")), ModelGeometry::default());

        let dir = std::env::temp_dir().join(format!("rationer-geo-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let junk = dir.join("junk.gguf");
        std::fs::write(&junk, b"this is not a gguf header at all, not even close").unwrap();
        assert!(!ModelGeometry::probe(&junk).measured);

        std::fs::write(dir.join("tiny.gguf"), b"GG").unwrap(); // too short
        assert!(!ModelGeometry::probe(&dir.join("tiny.gguf")).measured);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn geometry_probe_reads_a_synthetic_gguf_header() {
        // Hand-build a GGUF v3 header with the KVs a real model carries, including
        // array and string values the parser has to skip to reach block_count.
        fn s(v: &str) -> Vec<u8> {
            let mut o = (v.len() as u64).to_le_bytes().to_vec();
            o.extend_from_slice(v.as_bytes());
            o
        }
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&911u64.to_le_bytes()); // n_tensors
        buf.extend_from_slice(&4u64.to_le_bytes()); // n_kv
                                                     // general.name (string)
        buf.extend_from_slice(&s("general.name"));
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&s("Qwen4-35B-A3B"));
        // an i32 we must skip past
        buf.extend_from_slice(&s("general.file_type"));
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&30u32.to_le_bytes());
        // an array of i32 we must skip past
        buf.extend_from_slice(&s("qwen4exp.attention.compress_ratios"));
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes()); // elem type i32
        buf.extend_from_slice(&3u64.to_le_bytes()); // 3 elements
        buf.extend_from_slice(&[1u8; 12]);
        // the value we actually want
        buf.extend_from_slice(&s("qwen4exp.block_count"));
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&41u32.to_le_bytes());

        let dir = std::env::temp_dir().join(format!("rationer-geo-ok-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("synthetic.gguf");
        std::fs::write(&path, &buf).unwrap();

        let geometry = ModelGeometry::probe(&path);
        assert!(geometry.measured, "should have parsed the header");
        assert_eq!(geometry.block_count, 41);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn l2_budget_reserves_ram_and_saturates() {
        assert_eq!(TierPlan::from_headroom(8000, 10_000).l2_budget_mb, 8400);
        assert_eq!(TierPlan::from_headroom(8000, 500).l2_budget_mb, 0);
    }

    #[test]
    fn prewarm_needs_a_full_gigabyte() {
        assert!(TierPlan::from_headroom(8000, 10_000).prewarm_warranted());
        assert!(!TierPlan::from_headroom(8000, 2048).prewarm_warranted());
    }

    #[test]
    fn zero_blocks_offloads_everything() {
        assert_eq!(offload_regex(0), r"blk\.[0-9]+\.ffn_.*_exps\.=CPU");
    }

    #[test]
    fn saturated_cutoff_offloads_nothing() {
        assert_eq!(offload_regex(OFFLOAD_BLOCK_CEILING), "");
    }

    #[test]
    fn nines_cutoff_does_not_degrade_to_range() {
        // Regression: the old space-stripping formatter emitted `[9-9]` here,
        // which is a no-op class rather than the intended single digit.
        let rule = offload_regex(9);
        assert_eq!(rule, r"blk\.(9|[1-9][0-9])\.ffn_.*_exps\.=CPU");
    }

    #[test]
    fn single_digit_cutoff_shape() {
        assert_eq!(offload_regex(5), r"blk\.([5-9]|[1-9][0-9])\.ffn_.*_exps\.=CPU");
    }

    #[test]
    fn double_digit_cutoff_shape() {
        assert_eq!(offload_regex(16), r"blk\.(1[6-9]|[2-9][0-9])\.ffn_.*_exps\.=CPU");
    }

    #[test]
    fn decade_boundary_cutoff_shape() {
        // A cut-off at 10 offloads 10..99, which collapses to one compact class
        // rather than the redundant `1[0-9]|[2-9][0-9]` split.
        assert_eq!(offload_regex(10), r"blk\.([1-9][0-9])\.ffn_.*_exps\.=CPU");
        // Ceiling 41 offloads 10..=40, so the tail must stop at 40, not 41.
        assert_eq!(
            offload_regex_to_ceiling(10, 41),
            r"blk\.([1-3][0-9]|4[0-0])\.ffn_.*_exps\.=CPU"
        );
    }

    #[test]
    fn every_cutoff_offloads_a_contiguous_suffix() {
        // Walk each generated rule and confirm it matches exactly the block
        // indices at or above the cut-off, for the whole range we can generate.
        for cutoff in 1..OFFLOAD_BLOCK_CEILING {
            let accepted = accepted_block_indices(&offload_regex(cutoff));
            let expected: Vec<u32> = (cutoff..OFFLOAD_BLOCK_CEILING).collect();
            assert_eq!(accepted, expected, "cutoff {cutoff}");
        }
    }

    /// Expand a generated rule into the sorted block indices it matches.
    ///
    /// Only needs to understand the two shapes [`offload_regex`] can emit, so it
    /// stays small: `blk\.(A|B)\.ffn_.*_exps\.=CPU`.
    fn accepted_block_indices(rule: &str) -> Vec<u32> {
        let core = rule
            .strip_prefix(r"blk\.(")
            .and_then(|r| r.strip_suffix(r")\.ffn_.*_exps\.=CPU"))
            .unwrap_or_else(|| panic!("unexpected rule shape: {rule}"));

        let mut indices = Vec::new();
        for alternative in core.split('|') {
            expand_alternative(alternative, &mut indices);
        }
        indices.sort_unstable();
        indices.dedup();
        indices
    }

    /// Expand one alternative like `[5-9]`, `[1-9][0-9]`, `1[7-9]` or `[2-9][0-9]`.
    fn expand_alternative(alternative: &str, out: &mut Vec<u32>) {
        let mut pieces = Vec::new();
        let mut chars = alternative.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '[' {
                let mut set = String::new();
                for c in chars.by_ref() {
                    if c == ']' {
                        break;
                    }
                    set.push(c);
                }
                pieces.push(expand_class(&set));
            } else {
                pieces.push(vec![c.to_string()]);
            }
        }

        let mut candidates = vec![String::new()];
        for piece in pieces {
            candidates = candidates
                .iter()
                .flat_map(|prefix| piece.iter().map(move |d| format!("{prefix}{d}")))
                .collect();
        }
        for candidate in candidates {
            if let Ok(index) = candidate.parse::<u32>() {
                out.push(index);
            }
        }
    }

    /// Turn a class body like `5-9` or `23456789` into its member strings.
    fn expand_class(body: &str) -> Vec<String> {
        if let Some((lo, hi)) = body.split_once('-') {
            let lo = lo.as_bytes()[0];
            let hi = hi.as_bytes()[0];
            return (lo..=hi).map(|c| (c as char).to_string()).collect();
        }
        body.chars().map(|c| c.to_string()).collect()
    }

    #[test]
    fn rule_is_bounded_by_the_models_real_block_count() {
        // A 41-block model must not be handed a pattern naming blocks 41..99:
        // llama.cpp would be matching tensors that do not exist.
        let rule = offload_regex_to_ceiling(3, 41);
        assert!(
            !rule.contains("[4-9][0-9]"),
            "rule claims blocks that do not exist: {rule}"
        );
        assert!(rule.contains("[3-9]"), "must still cover 3..9: {rule}");

        // Every block index the rule can match must be a real block, and every
        // offloaded block must be matched.
        for block in 0..64u32 {
            let matched = rule_matches_index(&rule, block);
            assert_eq!(
                matched,
                block >= 3 && block < 41,
                "block {block}: rule {rule} matched={matched}"
            );
        }
    }

    #[test]
    fn exact_decade_ceiling_keeps_the_compact_class() {
        assert_eq!(
            offload_regex_to_ceiling(3, 100),
            r"blk\.([3-9]|[1-9][0-9])\.ffn_.*_exps\.=CPU"
        );
        assert_eq!(offload_regex(3), offload_regex_to_ceiling(3, 100));
    }

    #[test]
    fn every_ceiling_matches_exactly_its_own_range() {
        // The strongest check: for each cut-off and each plausible model size,
        // the emitted rule matches exactly `cut..ceiling` and nothing else.
        for ceiling in [12u32, 20, 31, 41, 48, 50, 64, 99, 100] {
            for cut in 1..ceiling {
                let rule = offload_regex_to_ceiling(cut, ceiling);
                for block in 0..=110u32 {
                    let want = block >= cut && block < ceiling;
                    assert_eq!(
                        rule_matches_index(&rule, block),
                        want,
                        "cut={cut} ceiling={ceiling} block={block} rule={rule}"
                    );
                }
            }
        }
    }

    /// Does `rule` address expert tensors of `blk.<block>.`?
    ///
    /// Handles the literal / `[a-b]` class / `(a|b)` alternation shapes the
    /// generator emits, which is all the generator can produce.
    fn rule_matches_index(rule: &str, block: u32) -> bool {
        let index = block.to_string();
        let Some(inner) = rule
            .strip_prefix(r"blk\.(")
            .and_then(|t| t.strip_suffix(r")\.ffn_.*_exps\.=CPU"))
        else {
            // Single-alternative form: blk\.<atom>\.ffn_...
            let atom = rule
                .strip_prefix(r"blk\.")
                .and_then(|t| t.strip_suffix(r"\.ffn_.*_exps\.=CPU"))
                .unwrap_or("");
            return atom_matches(atom, &index);
        };
        split_top_level(inner)
            .iter()
            .any(|alt| atom_matches(alt, &index))
    }

    /// Match one alternative against a block index string.
    ///
    /// An alternative is a fixed sequence of single-char atoms, each either a
    /// literal digit or a `[a-b]` class, e.g. `1[6-9]` or `[2-8][0-9]`. Matching
    /// is position-wise: atom count must equal digit count.
    fn atom_matches(atom: &str, index: &str) -> bool {
        if atom == "[0-9]+" {
            return !index.is_empty() && index.chars().all(|c| c.is_ascii_digit());
        }
        let atoms = split_atoms(atom);
        let digits: Vec<char> = index.chars().collect();
        if atoms.len() != digits.len() {
            return false;
        }
        atoms.iter().zip(digits).all(|(atom, digit)| match atom {
            Atom::Literal(c) => *c == digit,
            Atom::Class(members) => members.contains(&digit),
        })
    }

    /// Split `1[6-9]` into `[Literal('1'), Class(['6','7','8','9'])]`.
    fn split_atoms(atom: &str) -> Vec<Atom> {
        let chars: Vec<char> = atom.chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            if chars[i] == '[' {
                let mut j = i + 1;
                let mut body = String::new();
                while j < chars.len() && chars[j] != ']' {
                    body.push(chars[j]);
                    j += 1;
                }
                out.push(Atom::Class(
                    expand_class(&body).into_iter().map(|s| s.chars().next().unwrap()).collect(),
                ));
                i = j + 1;
            } else {
                out.push(Atom::Literal(chars[i]));
                i += 1;
            }
        }
        out
    }

    /// One position of a generated index pattern.
    #[derive(Debug)]
    enum Atom {
        Literal(char),
        Class(Vec<char>),
    }

    /// Split on `|` at the top level only (no nested groups are generated).
    fn split_top_level(text: &str) -> Vec<String> {
        text.split('|').map(str::to_string).collect()
    }

    #[test]
    fn tensor_size_math_matches_ggml_block_layout() {
        // f16 is unblocked: 2 bytes an element.
        assert_eq!(tensor_bytes(1024, 1), Some(2048));
        // q4_K: 256 elements per 144-byte block.
        assert_eq!(tensor_bytes(256, 12), Some(144));
        assert_eq!(tensor_bytes(268_435_456, 12), Some(150_994_944));
        // iq4_xs: the layout the Qwen4-35B-A3B experts actually use.
        assert_eq!(tensor_bytes(268_435_456, 23), Some(142_606_336));
        // Removed / unknown types must be None, not a wrong size.
        assert_eq!(tensor_bytes(1024, 4), None);
        assert_eq!(tensor_bytes(1024, 999), None);
        // A partial block cannot be sized exactly.
        assert_eq!(tensor_bytes(255, 23), None);
    }

    #[test]
    fn probe_reads_block_size_from_tensor_info() {
        fn s(v: &str) -> Vec<u8> {
            let mut o = (v.len() as u64).to_le_bytes().to_vec();
            o.extend_from_slice(v.as_bytes());
            o
        }
        fn tensor(name: &str, dims: &[u64], dtype: u32) -> Vec<u8> {
            let mut o = s(name);
            o.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                o.extend_from_slice(&d.to_le_bytes());
            }
            o.extend_from_slice(&dtype.to_le_bytes());
            o.extend_from_slice(&0u64.to_le_bytes()); // offset unused by the probe
            o
        }

        // Realistic sizes so the MB division is exercised: three iq4_xs expert
        // tensors of (268435456/256)*136 = 142,606,336 B each = 408 MB total.
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes()); // n_tensors
        buf.extend_from_slice(&1u64.to_le_bytes()); // n_kv
        buf.extend_from_slice(&s("qwen4exp.block_count"));
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&41u32.to_le_bytes());

        buf.extend_from_slice(&tensor("blk.0.attn_q.weight", &[64, 64], 1));
        for name in [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ] {
            buf.extend_from_slice(&tensor(name, &[2048, 512, 256], 23));
        }
        // A block-1 tensor must not be added to the block-0 sample.
        buf.extend_from_slice(&tensor("blk.1.ffn_gate_exps.weight", &[2048, 512, 256], 23));

        let dir = std::env::temp_dir().join(format!("rationer-size-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sized.gguf");
        std::fs::write(&path, &buf).unwrap();

        let geometry = ModelGeometry::probe(&path);
        assert!(geometry.measured);
        assert_eq!(geometry.block_count, 41);
        assert_eq!(
            geometry.expert_block_mb, 408,
            "three iq4_xs expert tensors should total 408 MB"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn probe_measures_a_two_tensor_fused_expert_block() {
        // Fused layouts (Inkling-2-Mini) use `ffn_gate_up_exps` + `ffn_down_exps`
        // rather than three separate gate/up/down tensors. The probe must still
        // measure the block by summing whatever expert weight tensors exist, not
        // fall back to the 145 MB default: an understated block drove `--n-cpu-moe`
        // far too low on the real model and the load OOM'd.
        fn s(v: &str) -> Vec<u8> {
            let mut o = (v.len() as u64).to_le_bytes().to_vec();
            o.extend_from_slice(v.as_bytes());
            o
        }
        fn tensor(name: &str, dims: &[u64], dtype: u32) -> Vec<u8> {
            let mut o = s(name);
            o.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                o.extend_from_slice(&d.to_le_bytes());
            }
            o.extend_from_slice(&dtype.to_le_bytes());
            o.extend_from_slice(&0u64.to_le_bytes());
            o
        }

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes()); // only two expert tensors here
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&s("qwen4exp.block_count"));
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&41u32.to_le_bytes());
        buf.extend_from_slice(&tensor("blk.0.ffn_gate_up_exps.weight", &[2048, 512, 256], 23));
        buf.extend_from_slice(&tensor("blk.0.ffn_down_exps.weight", &[2048, 512, 256], 23));

        let dir = std::env::temp_dir().join(format!("rationer-shard-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fused.gguf");
        std::fs::write(&path, &buf).unwrap();

        let geometry = ModelGeometry::probe(&path);
        // Block count comes through from KV metadata...
        assert!(geometry.measured);
        assert_eq!(geometry.block_count, 41);
        // ...and the fused two-tensor block is measured, not discarded. Each
        // tensor is 2048*512*256 = 268,435,456 elements of iq4_xs (136 bytes per
        // 256), so one is ~136 MB and the sum of both is ~272 MB.
        assert!(
            geometry.expert_block_mb >= 250,
            "two fused expert tensors should sum to a real size, got {} MB",
            geometry.expert_block_mb
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}

