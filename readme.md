# AI model rationer

__A llama.cpp wrapper that fits bigger models onto a small GPU.__

This project is a thin Rust wrapper around
[`llama.cpp`](https://github.com/ggml-org/llama.cpp). It does **not** implement its
own inference or memory engine --- it reads a `.gguf` model's geometry and the
machine's available VRAM/RAM, derives a sensible split of the model across GPU and
CPU, then launches `llama-server` with the matching flags. Around that launch it
adds a terminal chat client, an OpenAI-compatible proxy, page-cache pre-warming,
and a benchmark helper.

The mental model is a three-tier cache, but the tiers are provided by llama.cpp and
the operating system, not reimplemented here:

- **L1 --- VRAM:** attention/shared weights, the KV cache, and as many routed-expert
  blocks as free VRAM allows.
- **L2 --- system RAM:** the remaining expert weights, kept hot in the page cache.
- **L3 --- NVMe:** cold weights the kernel still has to page in on demand.

## What it actually drives

`engine` is a supervisor and a planner. Its job is to produce the right
`llama-server` command line for your model + hardware, then run it:

```
llama-server -m model.gguf --port <p> --cache-type-k q8_0 --cache-type-v q8_0 \
             <strategy flags>
```

The strategy decides the placement flags. For a Mixture-of-Experts model that does
not fit in VRAM, they are `-ngl 100 -c <ctx> --n-cpu-moe N`: llama.cpp keeps the
first `N` layers' experts on the CPU and places the rest itself. For a model that
fits entirely, it is simply `-ngl 99` with no offload. `--print-args` shows the
exact command for your model and machine.

> **Why `--n-cpu-moe` and not `-ot` or `--moe-cache-mib`.** An earlier version
> emitted a static `-ot ...=CPU` override (plus a `--moe-cache-mib` reservation).
> Measured on a 6 GB GPU, the static split ran ~2× slower — it pins *all* experts
> of the offloaded layers to the CPU and recomputes them every token — and the
> cache reservation OOM'd by holding its full budget on top of the GPU layers.
> Plain `--n-cpu-moe` was both faster and safer: qwen4-35B went 21 → 34 tok/s and
> gpt-oss-20b 12 → 26 tok/s.

## Usage

```
engine [--proxy] [--port N] [--listen N] [--no-prewarm] [--external] [--print-args] \
       [--lora PATH] [--system S] [--ctx N] [--n-cpu-moe N] \
       [--spec-type T] [--spec-draft F] [--spec-draft-n-max N] \
       <path/to/llama-server> <path/to/model.gguf> [low|medium|high|xhigh]
```

Without `--proxy` the engine spawns `llama-server`, warms the L2 page cache and
drops you into a terminal chat. With `--proxy` it exposes an OpenAI-compatible
endpoint on `--listen`, which defaults to **one port above `--port`** (8000 → 8001)
because llama-server already owns `--port` and binding both fails with
`EADDRINUSE`. It forwards `/v1/chat/completions`, plus `/v1/models` and `/health`.

llama-server's own stderr is written to `$RATIONER_SERVER_LOG` (default
`<tmp>/rationer-server-<pid>.log`) and the path is printed, so a failed launch can
be diagnosed instead of surfacing only as "exited with status 1".

`--external` skips spawning and uses a server already listening on `--port`.

`--print-args` prints the exact `llama-server` command the planner would run and
exits, without starting anything — handy for checking the derived flags.

`--lora PATH` applies a LoRA adapter (a `.gguf` in llama.cpp's adapter format).
It is repeatable, and `PATH:SCALE` tunes the adapter strength (emitted as
`--lora-scaled`). The adapter must target the same architecture as the model;
`--print-args` shows exactly what will be loaded.

`--system "text"` (or `--system @file.txt`) sets a **server-side** system prompt.
It is applied through the model's chat template, so *every* client — the built-in
chat and anything hitting the proxy — sees it. Use it to prime the model for a
task (e.g. a coding primer), which is often a bigger quality win than any sampler
tweak.

`--ctx N` overrides the planner's context size, and `--n-cpu-moe N` overrides the
layer split. Both exist because the planner's numbers are arithmetic; these are
for tuning against your own measurements, and the override shows up as a note in
`--print-args`.

The default split is calibrated rather than guessed. Sweeping `--n-cpu-moe` on a
6 GB RTX 3060 with Qwen4-35B-A3B UD-IQ4_XS (436 MB/block, 41 blocks):

| `--n-cpu-moe` | result |
| --- | --- |
| 30, 32 | **CUDA OOM** (needed 6175 MB of 6144 MB) |
| 33 | 40.7 tok/s (best measured) |
| 34 | 39.6 tok/s warm — **the planner's default** |
| 38 | 38.2 tok/s warm — the previous, too-conservative default |
| 40 | 36.7 tok/s |

Fewer experts on the CPU is monotonically faster until the VRAM cliff just below
34, so the planner targets the fast side while keeping a 512 MB guard against that
cliff. The optimum shifts with VRAM and block size, which is why `--n-cpu-moe` is
exposed.

### Speculative decoding

`--spec-type T` enables speculative decoding, `--spec-draft F` supplies the draft
model, and `--spec-draft-n-max N` sets how many tokens to draft ahead.

Measured on a 6 GB RTX 3060 Max-Q with Qwen4-35B-A3B UD-IQ4_XS (natural prose /
repetitive counting):

| Configuration | natural | repetitive | VRAM |
| --- | ---: | ---: | ---: |
| baseline (no spec) | **37.6 tok/s** | 16.3 tok/s | 3.4 GB |
| `--spec-type ngram-simple` | 37.7 | **19.9** | 3.4 GB |
| `--spec-draft mtp-Q4_K --spec-type draft-mtp --spec-draft-n-max 2` | 16.7 | 23.4 | 5.1 GB |

`ngram-simple` needs no draft file and costs no VRAM: it is a free ~20% on
repetitive/structured output and neutral on prose. The MTP draft head is the same
mechanism Strata uses, but it **loads onto the GPU and needs its own buffer**
(~980 MiB for the 1.5 GB Q4_K head). When `--spec-draft` is given the planner
raises `--n-cpu-moe` to free that much room and says so in `--print-args`
(for Qwen4 on a 6 GB card: 34 → 37). If nothing is left to offload it warns that
the run will likely CUDA-OOM instead of failing halfway through startup.

Even when it fits it was a net loss on this card — freeing VRAM for the draft
costs more GPU-resident experts than the draft earns back:

| configuration | warm decode |
| --- | ---: |
| `--n-cpu-moe 34`, no draft | **39.6 tok/s** |
| `--n-cpu-moe 40` + MTP draft (51% acceptance) | 35.3 tok/s |

On a card with VRAM to spare, or once the machine has the RAM to keep the expert
set hot, the MTP route should win — measure before relying on it.

## Interactive chat

Without `--proxy` the engine drops you into a terminal chat that needs no external
harness. A `--system` prompt given on the command line is applied here too: it is
shown in the banner, becomes the starting value for `/system`, and is sent with
every request by the chat itself (not via the server's chat template, because not
every template honours a `system` kwarg — LFM2's ignores it). Everything is
live-editable and persisted to `~/.config/rationer/chat.conf` (respects
`$XDG_CONFIG_HOME`):

| command | effect |
| --- | --- |
| `/set <key> <value>` | change `temp`, `top_p`, `top_k`, `min_p`, `penalty`, `max`, `effort`, `model`, `system`, `show_stats` |
| `/settings` (`/get`) | show every current setting |
| `/system <prompt>` | set the system prompt (no arg clears it) — context is reset |
| `/reset` | settings back to defaults |
| `/save-settings` | persist settings to the config file |
| `/tiers` | live VRAM/RAM telemetry |
| `/clear` | clear the conversation |
| `/save [file]` / `/load <file>` | save / restore a conversation as JSON |
| `/help`, `/quit` | reference, exit |

The config file is plain `key = value` lines, so a tuned setup reads like:

```
temperature = 0.3
top_k = 40
system = You are a terse coding assistant.
show_stats = off
```

## Layout

The engine is a library plus a thin binary, so every subsystem is unit-testable
and reusable:

| module | responsibility |
| --- | --- |
| `config` | argument parsing, ports, effort level, endpoint URLs |
| `telemetry` | free VRAM (`nvidia-smi`) and RAM (`MemAvailable`), disk throughput |
| `adapt` | the strategy planner: hardware + model profile → placement flags |
| `tiers` | model geometry probing and the L2 pre-warm budget |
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

## Automatic hardware & model adaptation

The engine adapts its launch flags to the machine and the model it is given.
A live `HardwareProfile` (free/total VRAM via `nvidia-smi`, available RAM, thread
count) and a `ModelProfile` (block count, per-block expert size, expert routing,
context window) feed one pure function, `adapt::plan_for`, which selects a
strategy:

| Strategy | When | Flags it emits |
| --- | --- | --- |
| `cpu-only` | no usable CUDA GPU | `-ngl 0` |
| `full-gpu` | model weights fit in (90% of) free VRAM | `-ngl 99`, no offload |
| `moe-cache` | MoE model that spills | `--n-cpu-moe N` (hybrid) |
| `partial-offload` | dense model that spills | reduced `-ngl` |

Context is chosen from the model's own window: clamped to 8192 on a small GPU,
stretched toward the model maximum (capped at 32768) when the GPU is roomy
(≥ 16 GB). The chosen strategy and the reason for it are printed in the banner
and visible in `--print-args`, so the decision is never a black box.

## Planning notes

Model geometry is read from the GGUF header. The
`<arch>.block_count` key gives the real layer count, the per-block expert size is
summed from the tensor-info table of block 0 using the GGML block layout, and
`<arch>.expert_count` / `<arch>.expert_used_count` / `<arch>.context_length`
describe how sparse the routing is and how much context the model supports.
Anything unparseable falls back to documented defaults so an unusual checkpoint
still launches on a conservative plan instead of failing to start.

## Roadmap

- Multi-GPU awareness: plan per device instead of assuming the first GPU.
- Fail loudly (rather than guessing) when `nvidia-smi` is present but misbehaves.
- `install.sh` exists but is not yet documented here; fold it into the Usage section.
- Auto-calibration: the MoE reserve is now a measured constant for one 6 GB card.
  A short built-in sweep on first run would fit it to any machine instead.
