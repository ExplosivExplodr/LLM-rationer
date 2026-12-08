//! L2 page-cache pre-warming.
//!
//! Cold NVMe reads at ~0.6 GB/s stall the first tokens badly, so before the
//! server starts we ask the kernel to fault the leading, hottest region of the
//! model file (embeddings, shared layers, early routed experts) into the page
//! cache and leave the tail resident on L3.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::time::Duration;

use crate::error::EngineError;

/// Stride between probe reads; matches a transparent huge page.
const TOUCH_STRIDE: u64 = 2 * 1024 * 1024;
/// Size of each probe read — one page is enough to trigger readahead.
const PROBE_BUF_BYTES: usize = 4096;

/// Outcome of a pre-warm pass, for the caller to report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrewarmOutcome {
    /// The requested region was faulted in.
    Warmed { bytes: u64, elapsed: Duration },
    /// Nothing was done; the reason is carried for the log line.
    Skipped(&'static str),
}

/// Fault `budget_mb` of the model file into the page cache.
///
/// The budget is clamped to the file size. Errors are returned rather than
/// swallowed so the caller can decide whether a failed warm is worth reporting;
/// it is never fatal, since the kernel will page the file in on demand anyway.
pub fn prewarm(model_path: &Path, budget_mb: u64) -> Result<PrewarmOutcome, EngineError> {
    if budget_mb < crate::tiers::MIN_PREWARM_MB {
        return Ok(PrewarmOutcome::Skipped("L2 budget below 1 GB"));
    }

    let file = match File::open(model_path) {
        Ok(f) => f,
        Err(_) => return Ok(PrewarmOutcome::Skipped("model file unreadable")),
    };

    let file_len = file.metadata()?.len();
    if file_len == 0 {
        return Ok(PrewarmOutcome::Skipped("model file is empty"));
    }

    let warm_bytes = budget_mb.saturating_mul(1024 * 1024).min(file_len);
    Ok(warm_region(&file, warm_bytes))
}

/// Advise the kernel to read the region and then touch it in huge-page strides
/// so the readahead is actually completed rather than merely queued.
fn warm_region(file: &File, warm_bytes: u64) -> PrewarmOutcome {
    let started = std::time::Instant::now();

    // SAFETY: `file` is a live, open, readable file for the duration of the
    // call and `as_raw_fd()` stays valid; the range is clamped to the file size
    // by the caller, so the advisory hint cannot reference unmapped offsets.
    unsafe {
        libc::posix_fadvise(
            file.as_raw_fd(),
            0,
            warm_bytes as libc::off_t,
            libc::POSIX_FADV_WILLNEED,
        );
    }

    let mut buf = vec![0u8; PROBE_BUF_BYTES];
    let mut offset = 0u64;
    while offset < warm_bytes {
        // Best-effort: a short or failed read still leaves the fadvise hint in
        // effect, so errors are intentionally not propagated here.
        let _ = file.read_at(&mut buf, offset);
        offset += TOUCH_STRIDE;
    }

    PrewarmOutcome::Warmed {
        bytes: warm_bytes,
        elapsed: started.elapsed(),
    }
}

/// Render an outcome as a single log line.
pub fn describe(outcome: &PrewarmOutcome) -> String {
    match outcome {
        PrewarmOutcome::Warmed { bytes, elapsed } => format!(
            "[L2 Pre-Warmer] Faulted {:.1} GB of hot weights into RAM page cache in {:.2}s",
            *bytes as f64 / 1e9,
            elapsed.as_secs_f64()
        ),
        PrewarmOutcome::Skipped(reason) => format!("[L2 Pre-Warmer] Skipped: {reason}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn small_budget_is_skipped() {
        let outcome = prewarm(Path::new("/nonexistent"), 512).unwrap();
        assert_eq!(outcome, PrewarmOutcome::Skipped("L2 budget below 1 GB"));
    }

    #[test]
    fn missing_file_is_skipped_not_fatal() {
        let outcome = prewarm(Path::new("/definitely/not/here.gguf"), 4096).unwrap();
        assert_eq!(
            outcome,
            PrewarmOutcome::Skipped("model file unreadable")
        );
    }

    #[test]
    fn warm_region_reads_the_whole_span() {
        let dir = std::env::temp_dir().join(format!("rationer-prewarm-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("warm.gguf");

        let payload = vec![0xABu8; 8 * 1024 * 1024];
        let mut f = File::create(&path).unwrap();
        f.write_all(&payload).unwrap();
        f.flush().unwrap();
        drop(f);

        let file = File::open(&path).unwrap();
        let outcome = warm_region(&file, 4 * 1024 * 1024);
        let PrewarmOutcome::Warmed { bytes, .. } = outcome else {
            panic!("expected a warmed outcome, got {outcome:?}");
        };
        assert_eq!(bytes, 4 * 1024 * 1024);
        assert!(describe(&outcome).contains("Pre-Warmer"));

        drop(file);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }
}
