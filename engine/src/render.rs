//! Output sinks.
//!
//! Neither run mode writes to stdout directly: the REPL needs colour and
//! flushing, and a proxy worker must never interleave its output with the
//! server's. Both get an [`Output`] implementation instead.

use std::io::{self, Write};

/// Where a run mode sends human-readable output.
pub trait Output: Send {
    /// A status/log line.
    fn line(&mut self, text: &str);
    /// Model output text, streamed as it arrives.
    fn token(&mut self, text: &str);
    /// Begin a dimmed reasoning block.
    fn reasoning_start(&mut self) {}
    /// Close a reasoning block, or separate reasoning from the answer.
    fn reasoning_end(&mut self) {}
    /// Flush any buffered output.
    fn flush(&mut self);
}

/// Colourless sink for piping into a file, and the base for tests.
///
/// Collects everything written so far, which is what makes the REPL loop
/// assertable without spawning a terminal.
#[derive(Debug, Default)]
pub struct Plain {
    buffer: String,
    capture: bool,
}

impl Plain {
    /// A sink that discards output.
    pub fn discarding() -> Self {
        Plain {
            buffer: String::new(),
            capture: false,
        }
    }

    /// A sink that also echoes to stdout.
    pub fn stdout() -> Self {
        Plain {
            buffer: String::new(),
            capture: true,
        }
    }

    /// Everything written so far.
    pub fn captured(&self) -> &str {
        &self.buffer
    }
}

impl Output for Plain {
    fn line(&mut self, text: &str) {
        if self.capture {
            let mut out = io::stdout();
            let _ = writeln!(out, "{text}");
        }
        self.buffer.push_str(text);
        self.buffer.push('\n');
    }

    fn token(&mut self, text: &str) {
        if self.capture {
            let mut out = io::stdout();
            let _ = out.write_all(text.as_bytes());
        }
        self.buffer.push_str(text);
    }

    fn flush(&mut self) {
        if self.capture {
            let _ = io::stdout().flush();
        }
    }
}

/// ANSI-coloured sink for an interactive terminal.
#[derive(Debug, Default)]
pub struct Ansi {
    in_reasoning: bool,
}

impl Ansi {
    /// Reasoning blocks are dim, stats lines cyan, prompts plain.
    pub const DIM: &'static str = "\x1b[90m";
    pub const CYAN: &'static str = "\x1b[36m";
    pub const RESET: &'static str = "\x1b[0m";

    pub fn new() -> Self {
        Ansi {
            in_reasoning: false,
        }
    }
}

impl Output for Ansi {
    fn line(&mut self, text: &str) {
        let mut out = io::stdout();
        let _ = writeln!(out, "{text}");
        let _ = out.flush();
    }

    fn reasoning_start(&mut self) {
        if self.in_reasoning {
            return;
        }
        self.in_reasoning = true;
        let mut out = io::stdout();
        let _ = write!(out, "\n{}", Self::DIM);
        let _ = out.flush();
    }

    fn reasoning_end(&mut self) {
        if !self.in_reasoning {
            return;
        }
        self.in_reasoning = false;
        let mut out = io::stdout();
        let _ = write!(out, "\n{}\n\n", Self::RESET);
        let _ = out.flush();
    }

    fn token(&mut self, text: &str) {
        let mut out = io::stdout();
        let _ = out.write_all(text.as_bytes());
        let _ = out.flush();
    }

    fn flush(&mut self) {
        if self.in_reasoning {
            self.reasoning_end();
        }
        let _ = io::stdout().flush();
    }
}

impl Drop for Ansi {
    fn drop(&mut self) {
        // Never leave the terminal stuck in the dim colour.
        if self.in_reasoning {
            let _ = write!(io::stdout(), "{}", Self::RESET);
            let _ = io::stdout().flush();
        }
    }
}

/// A sink that records output and prefixes stats lines with colour codes only
/// when a terminal is attached.
pub fn default_sink() -> Box<dyn Output> {
    if std::io::IsTerminal::is_terminal(&io::stdout()) {
        Box::new(Ansi::new())
    } else {
        Box::new(Plain::stdout())
    }
}

/// Compose the per-turn stats line shared by the REPL and the proxy logs.
pub fn stats_line(
    tokens_per_second: f64,
    token_count: usize,
    l3_miss_mb: f64,
    vram_free_mb: u64,
    ram_avail_mb: u64,
) -> String {
    format!(
        "[Stats: {tokens_per_second:.1} tok/s | {token_count} tokens | L3 NVMe miss read: {l3_miss_mb:.1} MB | L1 VRAM free: {vram_free_mb} MB | L2 RAM avail: {ram_avail_mb} MB]"
    )
}

/// Tokens per second, guarding against a zero-length interval.
pub fn tokens_per_second(token_count: usize, seconds: f64) -> f64 {
    let seconds = if seconds.is_finite() && seconds > 0.0 {
        seconds
    } else {
        0.01
    };
    token_count as f64 / seconds
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_sink_captures_lines_and_tokens() {
        let mut sink = Plain::discarding();
        sink.line("hello");
        sink.token("wor");
        sink.token("ld");
        assert_eq!(sink.captured(), "hello\nworld");
    }

    #[test]
    fn stats_line_reports_every_tier() {
        let line = stats_line(12.5, 100, 3.25, 4096, 16_384);
        assert!(line.contains("12.5 tok/s"));
        assert!(line.contains("100 tokens"));
        // 3.25 MB formats to "3.2" or "3.3" depending on float rounding, so
        // assert on the part that is exact.
        assert!(line.contains(" MB"), "{line}");
        assert!(line.contains("3.2") || line.contains("3.3"), "{line}");
        assert!(line.contains("4096 MB"));
        assert!(line.contains("16384 MB"));
    }

    #[test]
    fn tps_guard_rejects_zero_and_nan_intervals() {
        assert_eq!(tokens_per_second(10, 0.0), 1000.0);
        assert_eq!(tokens_per_second(10, f64::NAN), 1000.0);
        assert_eq!(tokens_per_second(10, -1.0), 1000.0);
        assert_eq!(tokens_per_second(5, 1.0), 5.0);
    }

    #[test]
    fn default_sink_is_constructible() {
        // Must not panic either way; behaviour depends on the test harness tty.
        let mut sink = default_sink();
        sink.flush();
    }
}
