# AI model rationer

__A llama.cpp wrapper that fits bigger models onto a small GPU.__

This project is a thin Rust wrapper around
[`llama.cpp`](https://github.com/ggml-org/llama.cpp). It does **not** implement its
own inference or memory engine — it reads a `.gguf` model's geometry and the
machine's available VRAM/RAM, derives a sensible split of the model across GPU and
CPU, then launches `llama-server` with the matching flags. Around that launch it
adds a terminal chat client, an OpenAI-compatible proxy, page-cache pre-warming,
and a benchmark helper.

The mental model is a three-tier cache, but the tiers are provided by llama.cpp and
the operating system, not reimplemented here:

- **L1 — VRAM:** attention/shared weights, the KV cache, and as many routed-expert
  blocks as free VRAM allows.
- **L2 — system RAM:** the remaining expert weights, kept hot in the page cache.
- **L3 — NVMe:** cold weights the kernel still has to page in on demand.

## What it actually drives

`engine` is a supervisor and a planner. Its job is to produce the right
`llama-server` command line for your model + hardware, then run it:

```
llama-server -m model.gguf --port <p> -ngl 99 -t <threads> -np 1 -c 8192 \
             --cache-type-k q8_0 --cache-type-v q8_0 -ot <offload-rule>
```

The `-ot` (override-tensor) rule is the planner's main output: it keeps expert
blocks `0..N` on the GPU and pushes the rest to the CPU. The number `N` is derived
from the model's real per-block expert size and the current free VRAM.

> **Note on the offload mechanism.** llama.cpp also has a native, adaptive
> alternative — `--n-cpu-moe N` together with `--moe-cache-mib` /
> `--moe-cache-cpu-share` — which keeps a live cache of the *hottest* experts on
> the GPU instead of a static per-block split. For large Mixture-of-Experts models
> this is usually the better lever, because which experts fire changes every
> token. The planner here currently emits the static `-ot` form; using it to
> compute `--n-cpu-moe`/`--moe-cache-mib` is the natural next step (see
> *Roadmap*).

## Usage

```
engine [--proxy] [--port N] [--listen N] [--no-prewarm] [--external] [--print-args] \
       <path/to/llama-server> <path/to/model.gguf> [low|medium|high|xhigh]
```

Without `--proxy` the engine spawns `llama-server`, warms the L2 page cache and
drops you into a terminal chat. With `--proxy` it exposes an OpenAI-compatible
endpoint on `--listen` (defaulting to `--port`) that forwards
`/v1/chat/completions`, plus `/v1/models` and `/health`.

`--external` skips spawning and uses a server already listening on `--port`.

`--print-args` prints the exact `llama-server` command the planner would run and
exits, without starting anything — handy for checking the derived flags.

## Layout

The engine is a library plus a thin binary, so every subsystem is unit-testable
and reusable:

| module | responsibility |
| --- | --- |
| `config` | argument parsing, ports, effort level, endpoint URLs |
| `telemetry` | free VRAM (`nvidia-smi`) and RAM (`MemAvailable`), disk throughput |
| `tiers` | the planning policy: how many expert blocks to pin, L2 budget, `-ot` rule |
| `prewarm` | pre-faulting model bytes into the page cache before launch |
| `server` | spawning and supervising `llama-server`, readiness polling |
| `api` | OpenAI request/response types, SSE decoding, stream aggregation |
| `proxy` | the HTTP front end that makes the server OpenAI-compatible |
| `chat` | the terminal REPL |
| `render` | terminal styling and the tier banner |
| `error` | one `EngineError` with status-classification helpers |

Run the tests with `cargo test`, and inspect what the planner would decide for a
given checkpoint (using live VRAM/RAM) with:

```
cargo run --example probe_geometry -- /path/to/model.gguf
```

## Planning notes

Model geometry is read from the GGUF header rather than assumed. The
`<arch>.block_count` key gives the real layer count, the per-block expert size is
summed from the tensor-info table of block 0 using the GGML block layout, and
`<arch>.expert_count` / `<arch>.expert_used_count` describe how sparse the MoE
routing is. Anything unparseable falls back to documented defaults so an unusual
checkpoint still launches on a conservative plan instead of failing to start.

## Roadmap

- Drive llama.cpp's adaptive `--n-cpu-moe` / `--moe-cache-mib` from the measured
  geometry instead of (or alongside) the static `-ot` rule.
- A measure-and-tune loop: launch a few candidate splits, benchmark each with
  `bench_api.py`, and keep the fastest.
- Read free VRAM more robustly and fail loudly (rather than guessing) when
  `nvidia-smi` is unavailable.


