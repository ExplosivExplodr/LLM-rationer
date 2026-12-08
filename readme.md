# AI model rationer

__Rationing resources to run bigger models__

Kind of like the caches on the CPU, This puts the model in 3 places:
- L1, high priority active parameters on a MoE model, context/KV etc. (in Vram)
- L2, frequently used expert weights, context/KV overflow (in system ram)
- L3, Less used model weights - pagefiled. (Advised to use high speed nvme drives)

## Usage

```
engine [--proxy] [--port N] [--listen N] [--no-prewarm] [--external] \
       <path/to/llama-server> <path/to/model.gguf> [low|medium|high|xhigh]
```

Without `--proxy` the engine spawns `llama-server`, warms the L2 page cache and
drops you into a terminal chat. With `--proxy` it exposes an OpenAI-compatible
endpoint on `--listen` (defaulting to `--port`) that forwards
`/v1/chat/completions`, plus `/v1/models` and `/health`.

`--external` skips spawning and uses a server already listening on `--port`.

## Engine layout

The engine is a library plus a thin binary, so every subsystem is unit-testable
and reusable:

| module | responsibility |
| --- | --- |
| `config` | argument parsing, ports, effort level, endpoint URLs |
| `telemetry` | free VRAM (`nvidia-smi`) and RAM (`MemAvailable`), disk throughput |
| `tiers` | the rationing policy: how many expert blocks to pin, L2 budget, `-ot` rule |
| `prewarm` | pre-faulting model bytes into the page cache |
| `server` | spawning and supervising `llama-server`, readiness polling |
| `api` | OpenAI request/response types, SSE decoding, stream aggregation |
| `proxy` | the HTTP front end that makes the server OpenAI-compatible |
| `chat` | the terminal REPL |
| `render` | terminal styling and the tier banner |
| `error` | one `EngineError` with status-classification helpers |

Run the tests with `cargo test`, and inspect what the tiering policy would decide
for a given checkpoint with:

```
cargo run --example probe_geometry -- /path/to/model.gguf
```

## Tiering notes

Block geometry is read from the model's GGUF header rather than assumed. The
`block_count` key gives the real layer count, and per-block expert size is summed
from the tensor-info table using the GGML block layout. Both fall back to
documented defaults when a file cannot be parsed, so an unusual checkpoint still
runs on a blinder plan instead of failing to start.

