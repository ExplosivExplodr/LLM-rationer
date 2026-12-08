//! Error type shared by every module in the crate.
//!
//! Kept hand-rolled (no `thiserror`) so the dependency footprint stays exactly
//! what is already vendored in `Cargo.lock`.

use std::error;
use std::fmt;
use std::io;

/// All the ways the rationing engine can fail.
#[derive(Debug)]
pub enum EngineError {
    /// Command line arguments were missing or malformed.
    Usage(String),
    /// Reading a `/proc` file, the model file, or a socket failed.
    Io(String),
    /// Talking to (or starting) `llama-server` failed.
    Server(String),
    /// The HTTP round-trip to the inference endpoint failed.
    Http(String),
    /// A response body could not be decoded.
    Malformed(String),
    /// The client sent something we cannot use — a body that fails to parse, an
    /// oversized request, a malformed request line. Distinct from
    /// [`EngineError::Malformed`] so the proxy can answer 400 rather than 500.
    Client(String),
}

impl EngineError {
    /// Convenience wrapper for IO-flavoured failures.
    pub fn io<E: fmt::Display>(e: E) -> Self {
        EngineError::Io(e.to_string())
    }

    /// Convenience wrapper for HTTP-flavoured failures.
    pub fn http<E: fmt::Display>(e: E) -> Self {
        EngineError::Http(e.to_string())
    }

    /// True when the failure is worth retrying once before giving up.
    pub fn is_retryable(&self) -> bool {
        matches!(self, EngineError::Http(_))
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (label, detail) = match self {
            EngineError::Usage(d) => ("usage", d.as_str()),
            EngineError::Io(d) => ("io", d.as_str()),
            EngineError::Server(d) => ("server", d.as_str()),
            EngineError::Http(d) => ("http", d.as_str()),
            EngineError::Malformed(d) => ("malformed response", d.as_str()),
            EngineError::Client(d) => ("bad request", d.as_str()),
        };
        write!(f, "{label} error: {detail}")
    }
}

impl error::Error for EngineError {}

impl From<io::Error> for EngineError {
    fn from(e: io::Error) -> Self {
        EngineError::Io(e.to_string())
    }
}

impl From<reqwest::Error> for EngineError {
    fn from(e: reqwest::Error) -> Self {
        EngineError::Http(e.to_string())
    }
}

impl From<serde_json::Error> for EngineError {
    fn from(e: serde_json::Error) -> Self {
        EngineError::Malformed(e.to_string())
    }
}
