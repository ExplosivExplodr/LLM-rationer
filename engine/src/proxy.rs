//! A minimal OpenAI-compatible HTTP front end.
//!
//! Deliberately built on `std::net` plus the already-vendored blocking reqwest
//! client rather than adding a web framework: the surface we must serve is tiny
//! (one route, one method, JSON in, JSON or SSE out) and a hand-rolled reader
//! keeps the dependency tree exactly as it was.
//!
//! Routes:
//! * `GET  /v1/models`             — static catalogue entry for the loaded model
//! * `GET  /health`                — readiness, proxied to the upstream
//! * `POST /v1/chat/completions`   — streaming (`text/event-stream`) or JSON

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use crate::api::{
    ChatRequest, ChatResponse, StreamAccumulator, StreamEvent, SseDecoder,
};
use crate::config::EngineConfig;
use crate::error::EngineError;

/// Largest request body we accept, so a stray client cannot OOM us.
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
/// Largest header block we accept.
const MAX_HEADER_BYTES: usize = 64 * 1024;

/// A parsed inbound request.
#[derive(Debug)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub content_length: usize,
    pub body: Vec<u8>,
}

impl HttpRequest {
    /// True for a chat completion request.
    pub fn is_chat_completions(&self) -> bool {
        self.method == "POST" && self.path == "/v1/chat/completions"
    }
}

/// Read a request head and exactly `Content-Length` body bytes.
///
/// Only `Content-Length` framing is supported; chunked request bodies are not
/// something OpenAI clients send, and rejecting them beats mis-parsing silently.
pub fn read_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>, EngineError> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut headers = String::new();
    let mut line = String::new();

    loop {
        line.clear();
        let read = reader.read_line(&mut line)?;
        if read == 0 {
            // Clean close before any bytes: nothing to answer.
            return Ok(None);
        }
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            break;
        }
        headers.push_str(trimmed);
        headers.push('\n');
        if headers.len() > MAX_HEADER_BYTES {
            return Err(EngineError::Client("header block too large".into()));
        }
    }

    if headers.is_empty() {
        return Ok(None);
    }

    let mut lines = headers.lines();
    let request_line = lines
        .next()
        .ok_or_else(|| EngineError::Client("missing request line".into()))?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("GET").to_ascii_uppercase();
    let path = parts.next().unwrap_or("/").to_string();

    let content_length = lines
        .find_map(|l| {
            let (name, value) = l.split_once(':')?;
            if name.trim().eq_ignore_ascii_case("content-length") {
                value.trim().parse::<usize>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);

    if content_length > MAX_BODY_BYTES {
        return Err(EngineError::Client(format!(
            "body of {content_length} bytes exceeds the {MAX_BODY_BYTES} byte limit"
        )));
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    Ok(Some(HttpRequest {
        method,
        path,
        content_length,
        body,
    }))
}

/// Render a response head. `None` length means chunked.
pub fn response_head(status: &str, content_type: Option<&str>, length: Option<usize>) -> String {
    let mut head = format!("HTTP/1.1 {status}\r\n");
    if let Some(ct) = content_type {
        head.push_str(&format!("Content-Type: {ct}\r\n"));
    }
    match length {
        Some(len) => head.push_str(&format!("Content-Length: {len}\r\n")),
        None => head.push_str("Transfer-Encoding: chunked\r\n"),
    }
    head.push_str("Connection: close\r\n\r\n");
    head
}

/// Bodyless JSON error, in the shape OpenAI SDKs expect.
pub fn error_body(message: &str, kind: &str) -> String {
    format!(
        "{{\"error\":{{\"message\":\"{}\",\"type\":\"{}\",\"code\":null}}}}",
        escape_json(message),
        escape_json(kind)
    )
}

/// Send a complete small response with a known length.
pub fn write_json(stream: &mut TcpStream, status: &str, body: &str) -> std::io::Result<()> {
    let head = response_head(status, Some("application/json"), Some(body.len()));
    stream.write_all(head.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

/// Escape a string for embedding in JSON.
pub fn escape_json(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// One chunk of an HTTP/1.1 chunked body.
fn chunked(data: &[u8]) -> Vec<u8> {
    let mut out = format!("{:x}\r\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
    out
}

const CHUNKED_TERMINATOR: &[u8] = b"0\r\n\r\n";

/// Encode one SSE frame.
pub fn sse_frame(payload: &str) -> String {
    format!("data: {payload}\n\n")
}

/// A minimal `GET /v1/models` payload for the loaded model.
pub fn models_body(model: &str) -> String {
    format!(
        "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"ai-model-rationer\"}}]}}",
        escape_json(model)
    )
}

/// Handle one request on `stream`, writing the whole response.
pub fn handle(
    stream: &mut TcpStream,
    request: &HttpRequest,
    client: &reqwest::blocking::Client,
    config: &EngineConfig,
) -> Result<(), EngineError> {
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/health") | ("GET", "/v1/health") => {
            let body = match client.get(config.health_url()).send() {
                Ok(resp) if resp.status().is_success() => "{\"status\":\"ok\"}".to_string(),
                Ok(resp) => format!("{{\"status\":{}}}", resp.status().as_u16()),
                Err(e) => format!(
                    "{{\"status\":\"unreachable\",\"detail\":\"{}\"}}",
                    escape_json(&e.to_string())
                ),
            };
            write_json(stream, "200 OK", &body).map_err(EngineError::from)
        }
        ("GET", "/v1/models") => write_json(stream, "200 OK", &models_body("qwen4")).map_err(EngineError::from),
        ("OPTIONS", _) => {
            // Permissive CORS so browser-based clients can reach the endpoint.
            let head = "HTTP/1.1 204 No Content\r\n\
                        Access-Control-Allow-Origin: *\r\n\
                        Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
                        Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
                        Content-Length: 0\r\n\r\n";
            stream.write_all(head.as_bytes())?;
            stream.flush()?;
            Ok(())
        }
        ("POST", "/v1/chat/completions") => handle_chat_completions(stream, request, client, config),
        _ => {
            let body = error_body(&format!("no route for {}", request.path), "not_found_error");
            write_json(stream, "404 Not Found", &body).map_err(EngineError::from)
        }
    }
}

/// Serve a chat completion, streaming or aggregated, depending on the client.
fn handle_chat_completions(
    stream: &mut TcpStream,
    request: &HttpRequest,
    client: &reqwest::blocking::Client,
    config: &EngineConfig,
) -> Result<(), EngineError> {
    let mut chat: ChatRequest = match serde_json::from_slice(&request.body) {
        Ok(chat) => chat,
        Err(e) => {
            // A body we cannot parse is a client fault; answer 400 and stop.
            let body = error_body(
                &format!("invalid chat request: {e}"),
                "invalid_request_error",
            );
            return write_json(stream, "400 Bad Request", &body).map_err(EngineError::from);
        }
    };

    if chat.messages.is_empty() {
        let body = error_body("`messages` must not be empty", "invalid_request_error");
        return write_json(stream, "400 Bad Request", &body).map_err(EngineError::from);
    }

    // The effort knob is ours, not the client's; only fill it when unset so a
    // caller can still override per request.
    if chat.reasoning_effort.is_none() {
        chat.reasoning_effort = Some(config.effort.clone());
    }
    let wants_stream = chat.stream;
    // We always stream from upstream, then shape the reply for the client.
    chat.stream = true;

    let upstream = match client.post(config.chat_completions_url()).json(&chat).send() {
        Ok(resp) => resp,
        Err(e) => {
            let body = error_body(&e.to_string(), "upstream_error");
            return write_json(stream, "502 Bad Gateway", &body).map_err(EngineError::from);
        }
    };

    if !upstream.status().is_success() {
        let status = upstream.status();
        let text = upstream
            .text()
            .unwrap_or_else(|_| format!("upstream returned {status}"));
        let body = error_body(&text, "upstream_error");
        let status_line = format!(
            "{} {}",
            status.as_u16(),
            status.canonical_reason().unwrap_or("Error")
        );
        let head = response_head(&status_line, Some("application/json"), Some(body.len()));
        stream.write_all(head.as_bytes())?;
        stream.write_all(body.as_bytes())?;
        stream.flush()?;
        return Ok(());
    }

    if wants_stream {
        pump_stream(stream, upstream)
    } else {
        aggregate(stream, upstream)
    }
}


/// Forward upstream SSE frames to the client as a chunked body.
fn pump_stream(
    stream: &mut TcpStream,
    mut upstream: reqwest::blocking::Response,
) -> Result<(), EngineError> {
    let head = response_head("200 OK", Some("text/event-stream"), None);
    stream.write_all(head.as_bytes())?;
    stream.flush()?;

    let mut buffer = [0u8; 8192];
    loop {
        let read = upstream.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        // Re-frame as chunked so the client sees each read promptly.
        let frame = chunked(&buffer[..read]);
        if stream.write_all(&frame).is_err() {
            // Client hung up mid-generation; nothing further to do.
            return Ok(());
        }
        stream.flush()?;
    }
    let _ = stream.write_all(CHUNKED_TERMINATOR);
    let _ = stream.flush();
    Ok(())
}

/// Buffer the whole upstream stream and reply with a single JSON object.
fn aggregate(
    stream: &mut TcpStream,
    mut upstream: reqwest::blocking::Response,
) -> Result<(), EngineError> {
    let mut decoder = SseDecoder::new();
    let mut acc = StreamAccumulator::new();
    let mut buffer = [0u8; 8192];

    loop {
        let read = upstream.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        // Identity fields (id/model/created) live in the raw JSON, which the
        // event enum discards, so peek at them before decoding.
        if let Ok(text) = std::str::from_utf8(&buffer[..read]) {
            for line in text.lines() {
                if let Some(payload) = line.strip_prefix("data:").map(str::trim) {
                    if payload != "[DONE]" {
                        if let Ok(value) = serde_json::from_str::<serde_json::Value>(payload) {
                            acc.absorb_meta(&value);
                        }
                    }
                }
            }
        }
        for event in decoder.push(&buffer[..read])? {
            if event == StreamEvent::Done {
                break;
            }
            acc.push(&event);
        }
    }
    for event in decoder.finish()? {
        acc.push(&event);
    }

    let response: ChatResponse = acc.into_response();
    let body = serde_json::to_string(&response)?;
    write_json(stream, "200 OK", &body).map_err(EngineError::from)
}


/// Shared proxy state.
pub struct Proxy {
    config: EngineConfig,
    listener: TcpListener,
    in_flight: Arc<AtomicUsize>,
    stopping: Arc<AtomicBool>,
}

impl Proxy {
    /// Bind the listen socket.
    ///
    /// Binding fails loudly if the port is taken, which is why `--listen` is
    /// separate from `--port`: the spawned server owns `--port`.
    pub fn bind(config: &EngineConfig) -> Result<Self, EngineError> {
        let addr = config.proxy_listen_addr();
        let listener = TcpListener::bind(&addr)
            .map_err(|e| EngineError::Server(format!("cannot bind {addr}: {e}")))?;
        Ok(Proxy {
            config: config.clone(),
            listener,
            in_flight: Arc::new(AtomicUsize::new(0)),
            stopping: Arc::new(AtomicBool::new(false)),
        })
    }

    /// The bound address, useful when port 0 was requested.
    pub fn local_addr(&self) -> String {
        self.listener
            .local_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|_| self.config.proxy_listen_addr())
    }

    /// Connections currently being served.
    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::Relaxed)
    }

    /// Ask the accept loop to stop.
    pub fn stop(&self) {
        self.stopping.store(true, Ordering::SeqCst);
    }

    /// Accept and serve connections on this thread until [`Proxy::stop`].
    ///
    /// The listener is non-blocking so shutdown needs no second socket to wake a
    /// blocked `accept`; an idle poll interval stands in for that wake-up.
    pub fn serve(&self, client: &reqwest::blocking::Client) -> Result<(), EngineError> {
        self.listener.set_nonblocking(true)?;
        let mut backoff = Duration::from_millis(5);

        while !self.stopping.load(Ordering::Relaxed) {
            match self.listener.accept() {
                Ok((mut stream, peer)) => {
                    backoff = Duration::from_millis(5);
                    let config = self.config.clone();
                    let in_flight = Arc::clone(&self.in_flight);
                    let client = client.clone();
                    in_flight.fetch_add(1, Ordering::Relaxed);
                    thread::spawn(move || {
                        // A stalled client must not pin a worker forever.
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(900)));
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));
                        if let Err(e) = serve_connection(&mut stream, &client, &config) {
                            eprintln!("[proxy] {peer} failed: {e}");
                        }
                        in_flight.fetch_sub(1, Ordering::Relaxed);
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(backoff);
                    backoff = (backoff * 2).min(Duration::from_millis(20));
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(EngineError::from(e)),
            }
        }
        Ok(())
    }

    /// Parse, dispatch, and respond on one connection using this proxy's config.
    pub fn serve_connection(
        &self,
        stream: &mut TcpStream,
        client: &reqwest::blocking::Client,
    ) -> Result<(), EngineError> {
        serve_connection(stream, client, &self.config)
    }
}

/// Parse, dispatch, and respond on one connection.
pub fn serve_connection(
    stream: &mut TcpStream,
    client: &reqwest::blocking::Client,
    config: &EngineConfig,
) -> Result<(), EngineError> {
    let Some(request) = read_request(stream)? else {
        return Ok(());
    };

    if let Err(e) = handle(stream, &request, client, config) {
        // A client fault must not be reported as a server fault; SDK clients
        // branch on 4xx vs 5xx and will retry 5xx forever.
        let (status, kind) = match e {
            EngineError::Client(_) => ("400 Bad Request", "invalid_request_error"),
            EngineError::Malformed(_) => ("502 Bad Gateway", "upstream_error"),
            _ => ("500 Internal Server Error", "internal_error"),
        };
        let body = error_body(&e.to_string(), kind);
        // Best-effort: the socket may already be gone.
        let _ = write_json(stream, status, &body);
        return Err(e);
    }
    let _ = stream.flush();
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    /// Bind an ephemeral port, drive `read_request` against a real socket pair.
    fn round_trip(raw: &[u8]) -> Option<HttpRequest> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let payload = raw.to_vec();

        let writer = thread::spawn(move || {
            let mut client = TcpStream::connect(addr).unwrap();
            client.write_all(&payload).unwrap();
            client.flush().unwrap();
        });
        let (mut server, _) = listener.accept().unwrap();
        let parsed = read_request(&mut server).ok().flatten();
        let _ = writer.join();
        parsed
    }

    #[test]
    fn parses_a_post_with_body() {
        let raw =
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n\r\nhello";
        let req = round_trip(raw).expect("should parse");
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/chat/completions");
        assert_eq!(req.body, b"hello");
        assert!(req.is_chat_completions());
    }

    #[test]
    fn header_names_are_case_insensitive() {
        let raw = b"POST /v1/chat/completions HTTP/1.1\r\nCONTENT-LENGTH: 2\r\n\r\nhi";
        let req = round_trip(raw).unwrap();
        assert_eq!(req.content_length, 2);
        assert_eq!(req.body, b"hi");
    }

    #[test]
    fn get_without_body_has_empty_body() {
        let req = round_trip(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
        assert_eq!(req.method, "GET");
        assert_eq!(req.path, "/health");
        assert!(req.body.is_empty());
        assert!(!req.is_chat_completions());
    }

    #[test]
    fn closed_connection_before_bytes_is_not_an_error() {
        // An empty preface must yield Ok(None) so the accept loop keeps going.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        drop(client);
        let (mut server, _) = listener.accept().unwrap();
        assert!(matches!(read_request(&mut server), Ok(None)));
    }

    #[test]
    fn oversized_body_is_refused() {
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            MAX_BODY_BYTES + 1
        );
        let payload = raw.into_bytes();
        let err = match round_trip_err(&payload) {
            Ok(req) => panic!("expected refusal, parsed {:?}", req.map(|r| r.content_length)),
            Err(e) => e,
        };
        assert!(err.to_string().contains("exceeds"), "{err}");
    }

    /// Like `round_trip` but keeps the error channel.
    fn round_trip_err(raw: &[u8]) -> Result<Option<HttpRequest>, EngineError> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let payload = raw.to_vec();
        let writer = thread::spawn(move || {
            let mut c = TcpStream::connect(addr).unwrap();
            let _ = c.write_all(&payload);
        });
        let (mut server, _) = listener.accept().unwrap();
        let out = read_request(&mut server);
        let _ = writer.join();
        out
    }

    #[test]
    fn response_head_shapes() {
        let json = response_head("200 OK", Some("application/json"), Some(3));
        assert!(json.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(json.contains("Content-Type: application/json\r\n"));
        assert!(json.contains("Content-Length: 3\r\n"));
        assert!(json.ends_with("\r\n\r\n"));

        let sse = response_head("200 OK", Some("text/event-stream"), None);
        assert!(sse.contains("Transfer-Encoding: chunked\r\n"));
        assert!(!sse.contains("Content-Length"));
    }

    #[test]
    fn json_escaping_covers_control_characters() {
        assert_eq!(escape_json("a\"b"), "a\\\"b");
        assert_eq!(escape_json("a\\b"), "a\\\\b");
        assert_eq!(escape_json("a\nb"), "a\\nb");
        assert_eq!(escape_json("a\u{1}b"), "a\\u0001b");
        assert_eq!(escape_json("héllo"), "héllo");
    }

    #[test]
    fn error_body_is_valid_json() {
        let body = error_body("bad \"input\"", "invalid_request_error");
        let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(parsed["error"]["type"], "invalid_request_error");
    }

    #[test]
    fn models_body_lists_the_loaded_model() {
        let parsed: serde_json::Value = serde_json::from_str(&models_body("qwen4")).unwrap();
        assert_eq!(parsed["object"], "list");
        assert_eq!(parsed["data"][0]["id"], "qwen4");
    }

    #[test]
    fn chunked_framing_follows_http_grammar() {
        let framed = chunked(b"abc");
        assert_eq!(&framed[..6], b"3\r\nabc");
        assert!(framed.ends_with(b"\r\n"));
    }

    /// A stand-in for `llama-server`: answers every request with `sse_body` and
    /// then closes the connection, so the proxy observes a clean EOF instead of
    /// blocking forever waiting for the rest of the stream.
    ///
    /// Returns the bound port and a handle that finishes once `answers` requests
    /// have been served.
    fn spawn_stub_upstream(sse_body: &'static str, answers: usize) -> (u16, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = thread::spawn(move || {
            for _ in 0..answers {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 8192];
                // Best-effort read of the request preface; the stub ignores it.
                let _ = stream.read(&mut buf);
                let head = response_head("200 OK", Some("text/event-stream"), None);
                let _ = stream.write_all(head.as_bytes());
                // The head declares chunked, so the body must actually be framed
                // that way or the client cannot decode it.
                let _ = stream.write_all(&chunked(sse_body.as_bytes()));
                let _ = stream.write_all(CHUNKED_TERMINATOR);
                let _ = stream.flush();
                // Dropping `stream` closes the socket and ends the SSE stream.
            }
        });
        (port, handle)
    }

    /// Point a proxy config at `upstream_port`, listening on an ephemeral port.
    fn proxy_config_for(upstream_port: u16) -> EngineConfig {
        let mut config =
            EngineConfig::from_args(["engine".into(), "--proxy".into(), "/s".into(), "/m".into()])
                .unwrap();
        config.port = upstream_port;
        config.effort = "high".into();
        config.proxy_listen_port = 0;
        config
    }

    /// Run `serve_connection` on an in-process socket pair and return the raw
    /// response. Drives the exact code path that `Proxy::serve` dispatches to.
    fn drive(config: &EngineConfig, request: &[u8]) -> String {
        let client = crate::server::build_client_with_timeout(Duration::from_secs(10)).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let payload = request.to_vec();
        let client_thread = thread::spawn(move || {
            let mut conn = TcpStream::connect(addr).unwrap();
            // Bound the read so a missing EOF fails fast instead of hanging.
            let _ = conn.set_read_timeout(Some(Duration::from_secs(10)));
            conn.write_all(&payload).unwrap();
            conn.flush().unwrap();
            let mut buf = Vec::new();
            let _ = conn.read_to_end(&mut buf);
            buf
        });

        let (mut server_side, _) = listener.accept().unwrap();
        let outcome = serve_connection(&mut server_side, &client, config);
        drop(server_side);
        if let Err(e) = outcome {
            // Errors that already produced a response are fine; only unexpected
            // internal failures should fail a test.
            assert!(
                matches!(e, EngineError::Client(_) | EngineError::Malformed(_)),
                "unexpected error: {e}"
            );
        }

        let bytes = client_thread
            .join()
            .unwrap_or_else(|_| panic!("client thread panicked"));
        String::from_utf8_lossy(&bytes).into_owned()
    }

    const SSE_HELLO: &str = concat!(
        "data: {\"id\":\"chatcmpl-9\",\"model\":\"qwen4\",\"created\":123,",
        "\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n",
        "data: [DONE]\n\n"
    );

    fn post_chat(body: &str) -> Vec<u8> {
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        )
        .into_bytes()
    }

    fn chat_body(stream: bool) -> String {
        format!(
            "{{\"model\":\"qwen4\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"stream\":{}}}",
            stream
        )
    }

    #[test]
    fn streaming_mode_forwards_sse_frames_verbatim() {
        let (port, upstream) = spawn_stub_upstream(SSE_HELLO, 1);
        let config = proxy_config_for(port);

        let response = drive(&config, &post_chat(&chat_body(true)));

        assert!(response.contains("200 OK"), "{response}");
        assert!(response.contains("text/event-stream"), "{response}");
        // Streaming is a byte pump, so the frames arrive untouched.
        assert!(response.contains("data: [DONE]"), "{response}");
        assert!(response.contains("Hel") && response.contains("lo"), "{response}");
        let _ = upstream.join();
    }

    #[test]
    fn non_streaming_mode_aggregates_into_one_json_object() {
        let (port, upstream) = spawn_stub_upstream(SSE_HELLO, 1);
        let config = proxy_config_for(port);

        let response = drive(&config, &post_chat(&chat_body(false)));

        assert!(response.contains("200 OK"), "{response}");
        assert!(response.contains("application/json"), "{response}");
        assert!(response.contains("Content-Length"), "{response}");

        let (_, payload) = response.split_once("\r\n\r\n").expect("head then body");
        let parsed: serde_json::Value = serde_json::from_str(payload.trim())
            .unwrap_or_else(|e| panic!("body was not JSON ({e}): {payload:?}"));

        assert_eq!(parsed["object"], "chat.completion");
        assert_eq!(parsed["id"], "chatcmpl-9");
        assert_eq!(parsed["model"], "qwen4");
        assert_eq!(parsed["created"], 123);
        assert_eq!(parsed["choices"][0]["message"]["content"], "Hello");
        assert_eq!(parsed["choices"][0]["message"]["role"], "assistant");
        let _ = upstream.join();
    }

    #[test]
    fn empty_messages_is_a_400_without_touching_upstream() {
        // Zero answers configured: if the proxy forwarded this request the stub
        // would block on accept and the test would time out instead of 400ing.
        let (port, upstream) = spawn_stub_upstream(SSE_HELLO, 0);
        let config = proxy_config_for(port);

        let body = r#"{"model":"qwen4","messages":[],"stream":false}"#;
        let response = drive(&config, &post_chat(body));

        assert!(response.contains("400 Bad Request"), "{response}");
        assert!(response.contains("invalid_request_error"), "{response}");
        let _ = upstream.join();
    }

    #[test]
    fn unknown_route_is_a_json_404() {
        let (port, upstream) = spawn_stub_upstream(SSE_HELLO, 0);
        let config = proxy_config_for(port);

        let response = drive(&config, b"GET /nope HTTP/1.1\r\nHost: x\r\n\r\n");

        assert!(response.contains("404 Not Found"), "{response}");
        assert!(response.contains("not_found_error"), "{response}");
        let _ = upstream.join();
    }

    #[test]
    fn unparseable_body_is_a_400_not_a_500() {
        // Regression: a client body that fails to deserialize used to surface as
        // 500 internal_error, which makes OpenAI SDKs retry indefinitely.
        let (port, upstream) = spawn_stub_upstream(SSE_HELLO, 0);
        let config = proxy_config_for(port);

        let response = drive(&config, &post_chat("{ this is not json "));

        assert!(response.contains("400 Bad Request"), "{response}");
        assert!(response.contains("invalid_request_error"), "{response}");
        assert!(!response.contains("500"), "must not be a server fault: {response}");
        let _ = upstream.join();
    }

    #[test]
    fn models_route_lists_the_loaded_model() {
        let (port, upstream) = spawn_stub_upstream(SSE_HELLO, 0);
        let config = proxy_config_for(port);

        let response = drive(&config, b"GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n");

        assert!(response.contains("200 OK"), "{response}");
        assert!(response.contains("qwen4"), "{response}");
        let _ = upstream.join();
    }
}
