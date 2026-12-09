//! # rationer
//!
//! Three-tier weight rationing for Mixture-of-Experts models, plus an
//! OpenAI-compatible surface in front of `llama-server`.
//!
//! ## The idea
//!
//! Like a CPU cache hierarchy, the model's weights are spread over three tiers
//! of decreasing speed and increasing capacity:
//!
//! | Tier | Medium | Contents |
//! |------|--------|----------|
//! | L1 | VRAM | Attention, shared experts, KV cache, hottest routed experts |
//! | L2 | System RAM | Frequently routed expert weights, KV overflow |
//! | L3 | NVMe | Cold experts and the Engram table, paged on demand |
//!
//! [`tiers::TierPlan`] reads current headroom and decides how many expert blocks
//! stay pinned in L1; [`server`] encodes that decision into the `-ot` offload
//! expression that `llama-server` understands, and [`prewarm`] front-loads the
//! L2 region so a cold NVMe does not stall the first tokens.
//!
//! ## Modules
//!
//! * [`config`] — argv parsing; every URL derives from [`config::EngineConfig::endpoint`]
//! * [`telemetry`] — `/proc` and `nvidia-smi` probes
//! * [`tiers`] — the rationing policy and the offload expression
//! * [`prewarm`] — L2 page-cache warm-up
//! * [`server`] — child-process ownership and readiness
//! * [`api`] — OpenAI wire types and the SSE decoder
//! * [`render`] — output sinks, so run modes do not write to stdout directly
//! * [`chat`] — the interactive REPL
//! * [`proxy`] — the OpenAI-compatible HTTP front end
//!
//! ## Run modes
//!
//! `engine <llama-server> <model.gguf> high` starts the terminal chat.
//! `engine --proxy <llama-server> <model.gguf>` exposes
//! `POST /v1/chat/completions` for any OpenAI-compatible client, streaming and
//! non-streaming.

pub mod adapt;
pub mod api;
pub mod chat;
pub mod config;
pub mod error;
pub mod prewarm;
pub mod proxy;
pub mod render;
pub mod server;
pub mod telemetry;
pub mod tiers;

pub use adapt::{plan_for, AdaptationPlan, Strategy};
pub use api::{ChatRequest, ChatResponse, Message, StreamEvent};
pub use config::{EngineConfig, Mode};
pub use error::EngineError;
pub use server::Server;
pub use tiers::{TelemetrySnapshot, TierPlan};
