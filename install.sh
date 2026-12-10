#!/usr/bin/env bash
#
# rationer install --- build llama.cpp + the rationer engine, and optionally fetch a
# model that fits this machine. Plain bash, no build system of its own.
#
#   ./install.sh            interactive (asks before each step)
#   ./install.sh --yes      accept every default (no prompts)
#   ./install.sh --help     show this text
#
# It is safe to re-run: finished steps are detected and skipped.

set -euo pipefail

# ---------------------------------------------------------------- configuration
LLAMA_REPO="${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp.git}"
# Resolve the repo root from this script's real location. `readlink -f` handles
# being invoked through a symlink; fall back to the plain source path when the
# script is being sourced in an unusual way.
_self="${BASH_SOURCE[0]}"
_self_real="$(readlink -f "$_self" 2>/dev/null || true)"
# A real file on disk wins; a pipe (`/dev/fd/…`, `/proc/…/fd/…`) falls back to cwd.
case "$_self_real" in
    /dev/fd/*|/proc/*/fd/*|"") _self="" ;;
    *) [ -e "$_self_real" ] && _self="$_self_real" ;;
esac
if [ -n "$_self" ]; then
    ROOT="$(cd "$(dirname "$_self")" 2>/dev/null && pwd || pwd)"
else
    ROOT="$(pwd)"
fi
LLAMA_DIR="$ROOT/llama.cpp"
MODEL_DIR="$ROOT/models"
ENGINE_DIR="$ROOT/engine"
ASSUME_YES=0

# ---------------------------------------------------------------- pretty output
if [ -t 1 ] && command -v tput >/dev/null 2>&1 && [ "$(tput colors 2>/dev/null || echo 0)" -ge 8 ]; then
    BOLD=$(tput bold); DIM=$(tput dim); RED=$(tput setaf 1)
    GREEN=$(tput setaf 2); YELLOW=$(tput setaf 3); BLUE=$(tput setaf 4)
    RESET=$(tput sgr0)
else
    BOLD=""; DIM=""; RED=""; GREEN=""; YELLOW=""; BLUE=""; RESET=""
fi

say()  { printf '%s\n' "$*"; }
info() { printf '%s==>%s %s\n' "$BLUE" "$RESET" "$*"; }
ok()   { printf '%s  ok%s %s\n' "$GREEN" "$RESET" "$*"; }
warn() { printf '%s warn%s %s\n' "$YELLOW" "$RESET" "$*"; }
die()  { printf '%s error%s %s\n' "$RED" "$RESET" "$*" >&2; exit 1; }

# ask "question" -> 0 for yes. Honours --yes and non-interactive stdin.
ask() {
    local q="$1" reply
    if [ "$ASSUME_YES" = 1 ]; then
        printf '%s [auto-yes]\n' "$q"
        return 0
    fi
    if [ ! -t 0 ]; then
        printf '%s [no tty, assuming no]\n' "$q"
        return 1
    fi
    printf '%s [y/N]%s ' "$q" "$RESET"
    read -r reply
    case "$reply" in [yY]|[yY][eE][sS]) return 0 ;; *) return 1 ;; esac
}

have() { command -v "$1" >/dev/null 2>&1; }

usage() {
    # Print the leading comment block, minus the shebang and comment markers.
    awk 'NR>1 && /^#/ { sub(/^# ?/, ""); print; next } NR>1 { exit }' "${BASH_SOURCE[0]}"
}

# ----------------------------------------------------------------- detection
NPROC=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
CPU_MODEL=$( (grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2-) || echo "unknown")
CPU_MODEL=$(printf '%s' "$CPU_MODEL" | sed 's/^ *//')
RAM_MB=$(awk '/MemTotal/ {printf "%d", $2/1024}' /proc/meminfo 2>/dev/null || echo 0)

HAS_GPU=0
GPU_NAME=""
GPU_VRAM_MB=0
GPU_CC=""          # compute capability, e.g. 8.6
HAS_NVCC=0
have nvcc && HAS_NVCC=1

if have nvidia-smi && nvidia-smi >/dev/null 2>&1; then
    HAS_GPU=1
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    GPU_VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9')
    GPU_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
    GPU_VRAM_MB=${GPU_VRAM_MB:-0}
fi

# Turn "8.6" into the CMake form "86"; empty when unknown.
cuda_arch() {
    case "$GPU_CC" in
        ""|*[!0-9.]*) echo "" ;;
        *) echo "${GPU_CC//./}" ;;
    esac
}

# Recommend a model tier from VRAM then RAM. These are conservative: a model is
# only "recommended" if its file comfortably fits RAM (experts stream from there).
recommend_model() {
    # tier | approx file GB | repo/file | why
    if [ "$HAS_GPU" = 1 ] && [ "$GPU_VRAM_MB" -ge 16000 ]; then
        echo "large|tall|24B-35B MoE (Q4) fits mostly in VRAM"
    elif [ "$RAM_MB" -ge 28000 ]; then
        echo "large|tall|30B-class MoE; experts stream from 32GB RAM"
    elif [ "$HAS_GPU" = 1 ] && [ "$GPU_VRAM_MB" -ge 7000 ]; then
        echo "medium|balanced|8B-class MoE; good GPU/RAM split"
    elif [ "$RAM_MB" -ge 14000 ]; then
        echo "medium|balanced|8B MoE or ~4B dense; comfortable on 16GB RAM"
    else
        echo "small|light|2B-4B dense or small MoE; keeps within 8GB RAM"
    fi
}

show_environment() {
    info "Environment"
    say  "  os        : $(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME" || uname -s)"
    say  "  cpu       : ${CPU_MODEL:-unknown} (${NPROC} threads)"
    say  "  system ram: $((RAM_MB / 1024)) GiB"
    if [ "$HAS_GPU" = 1 ]; then
        say "  gpu       : $GPU_NAME (${GPU_VRAM_MB} MiB, compute ${GPU_CC:-?})"
    else
        say "  gpu       : none detected. CPU-only build (Not reccomended, the tool pretty much loses its meaning)"
    fi
    say  "  nvcc      : $([ "$HAS_NVCC" = 1 ] && nvcc --version | tail -1 || echo 'not found')"
    say  "  builder   : $(have cmake && cmake --version | head -1 || echo 'cmake missing')"
}

# ---------------------------------------------------------------- steps

# Check the tools needed for the requested build kind. Missing ones are reported
# with the exact package hint for common distros; we never auto-install.
check_deps() {
    local want_cuda="$1" missing=()
    for t in git cmake make; do have "$t" || missing+=("$t"); done
    # A C/C++ compiler: gcc or clang.
    if ! have gcc && ! have cc && ! have clang; then missing+=("gcc"); fi
    if [ "$want_cuda" = 1 ]; then
        have nvcc || missing+=("nvcc (CUDA toolkit)")
    fi
    if ! have cargo; then missing+=("cargo (Rust toolchain)"); fi

    if [ "${#missing[@]}" -ne 0 ]; then
        warn "Missing tools: ${missing[*]}"
        say  ""
        say  "  Arch : sudo pacman -S base-devel cmake git cuda rust"
        say  "  Debian: sudo apt install build-essential cmake git nvidia-cuda-toolkit"
        say  "          (Rust: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh)"
        say  "  Fedora: sudo dnf install gcc-c++ cmake git cuda-toolkit rust cargo"
        say  ""
        die "Install the missing tools and re-run."
    fi
    ok "build tools present"
}

step_clone_llama() {
    if [ -d "$LLAMA_DIR/.git" ]; then
        ok "llama.cpp already cloned at $LLAMA_DIR"
        ask "Update it (git pull)?" && git -C "$LLAMA_DIR" pull --ff-only || true
        return 0
    fi
    if [ -e "$LLAMA_DIR" ]; then
        warn "$LLAMA_DIR exists but is not a git checkout; using it as-is (no update)."
        return 0
    fi
    info "Cloning llama.cpp into $LLAMA_DIR"
    ask "Clone $LLAMA_REPO ?" || { warn "skipped clone"; return 1; }
    git clone --depth 1 "$LLAMA_REPO" "$LLAMA_DIR"
    ok "cloned"
}

build_llama() {
    local enable_cuda="$1" arch cmake_args=()
    if [ -x "$LLAMA_DIR/build/bin/llama-server" ]; then
        if ! ask "llama-server already built. Rebuild it?"; then
            ok "llama-server already built at $LLAMA_DIR/build/bin/llama-server"
            return 0
        fi
    else
        if [ "$enable_cuda" = 1 ]; then
            arch=$(cuda_arch)
            cmake_args+=(-DGGML_CUDA=ON)
            [ -n "$arch" ] && cmake_args+=("-DCMAKE_CUDA_ARCHITECTURES=$arch")
            info "Will build llama.cpp with CUDA (arch=${arch:-auto})"
        else
            info "Will build llama.cpp for CPU only"
        fi
        ask "Build llama.cpp now? (this can take several minutes)" || {
            warn "skipped llama.cpp build"; return 1; }
    fi

    # Recompute CUDA flags when rebuilding an existing tree.
    if [ "$enable_cuda" = 1 ] && [ "${#cmake_args[@]}" -eq 0 ]; then
        arch=$(cuda_arch)
        cmake_args+=(-DGGML_CUDA=ON)
        [ -n "$arch" ] && cmake_args+=("-DCMAKE_CUDA_ARCHITECTURES=$arch")
    fi

    cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
        -DCMAKE_BUILD_TYPE=Release "${cmake_args[@]+"${cmake_args[@]}"}"
    cmake --build "$LLAMA_DIR/build" --config Release -j "$NPROC" --target llama-server
    [ -x "$LLAMA_DIR/build/bin/llama-server" ] || die "build finished but llama-server is missing"
    ok "llama-server built"
}

build_engine() {
    if [ -x "$ENGINE_DIR/target/release/engine" ]; then
        if ! ask "Engine already built. Rebuild it?"; then
            ok "engine already built at $ENGINE_DIR/target/release/engine"
            return 0
        fi
    else
        ask "Build the engine now?" || { warn "skipped engine build"; return 1; }
    fi
    info "Building the rationer engine (cargo --release)"
    ( cd "$ENGINE_DIR" && cargo build --release )
    ok "engine built at $ENGINE_DIR/target/release/engine"
}

# Offer to fetch a model that suits the detected hardware. The catalogue is
# small on purpose; a user can always point the engine at their own .gguf.
step_model() {
    local rec tier label why repo file size_gb target
    rec=$(recommend_model)
    tier=${rec%%|*};  rec=${rec#*|}
    label=${rec%%|*}; why=${rec#*|}

    info "Recommended model tier: ${BOLD}${tier}${RESET} (${label})"
    say  "  ${DIM}${why}${RESET}"

    # tier -> concrete suggestion
    case "$tier" in
        large)  repo="unsloth/gpt-oss-20b-GGUF";   file="gpt-oss-20b-UD-Q4_K_XL.gguf"; size_gb=12 ;;
        medium) repo="LiquidAI/LFM2-8B-A1B-GGUF";  file="LFM2-8B-A1B-Q5_K_M.gguf";     size_gb=6  ;;
        *)      repo="ggml-org/gemma-3-4b-it-GGUF"; file="gemma-3-4b-it-Q4_K_M.gguf";  size_gb=3  ;;
    esac

    say  ""
    say  "  Suggested: ${BOLD}${repo} / ${file}${RESET} (~${size_gb} GB)"
    say  "  You can use any .gguf instead --- this is only a starting point. note: If your system handles gpt-oss well, try Qwen4 35B"

    if ! have curl && ! have wget; then
        warn "neither curl nor wget found; cannot download a model automatically."
        return 0
    fi

    ask "Download this model into $MODEL_DIR ?" || { warn "skipped model download"; return 0; }
    mkdir -p "$MODEL_DIR"
    target="$MODEL_DIR/$file"
    if [ -s "$target" ]; then
        ok "model already present: $target"
        return 0
    fi
    local url="https://huggingface.co/$repo/resolve/main/$file"
    info "Downloading $file (~${size_gb} GB) -- resumable"
    if have curl; then
        curl -L -C - --retry 5 --retry-delay 3 -o "$target" "$url"
    else
        wget -c -O "$target" "$url"
    fi
    [ -s "$target" ] && ok "model saved to $target" || warn "download did not complete (re-run to resume)"
}

# ---------------------------------------------------------------- summary
print_summary() {
    local srv="$LLAMA_DIR/build/bin/llama-server"
    local eng="$ENGINE_DIR/target/release/engine"
    say ""
    info "Done. What you have:"
    [ -x "$srv" ] && ok "llama-server : $srv" || warn "llama-server : not built"
    [ -x "$eng" ] && ok "engine       : $eng"       || warn "engine       : not built"
    if [ -d "$MODEL_DIR" ] && [ -n "$(ls -A "$MODEL_DIR" 2>/dev/null)" ]; then
        ok "models       : $MODEL_DIR"
    fi

    say ""
    info "Run it (interactive chat; the planner picks the flags for this machine):"
    say  "  ${BOLD}$eng --proxy --port 8080 \\"
    say  "      $srv models/<your-model>.gguf high${RESET}"
    say  "  ${DIM}(drop --proxy for the terminal chat; add --print-args to see the chosen flags)${RESET}"
    say ""
    say  "  ${DIM}Tip: for maximum speed run from a TTY and put the CPU in performance mode.${RESET}"
}

main() {
    for arg in "$@"; do
        case "$arg" in
            --yes|-y) ASSUME_YES=1 ;;
            --help|-h) usage; exit 0 ;;
            *) die "unknown argument: $arg (try --help)" ;;
        esac
    done

    info "rationer installer"
    show_environment

    # Decide the build kind.
    local enable_cuda=0
    if [ "$HAS_GPU" = 1 ]; then
        if [ "$HAS_NVCC" = 1 ]; then
            if ask "NVIDIA GPU found --- build llama.cpp with CUDA?"; then
                enable_cuda=1
            else
                warn "building CPU-only (the GPU will not be used)"
            fi
        else
            warn "NVIDIA GPU present but nvcc is missing; cannot build CUDA."
            warn "Install the CUDA toolkit for GPU acceleration, or continue CPU-only."
        fi
    else
        info "No NVIDIA GPU --- building CPU-only. (non CUDA GPUs are not wired up here.)"
    fi

    check_deps "$enable_cuda"
    step_clone_llama || die "llama.cpp is required; cannot continue without it."
    build_llama "$enable_cuda"
    build_engine
    step_model
    print_summary
}

main "$@"



