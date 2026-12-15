//! Just enough HTTP/1.1 for the job host and its engine: one request per
//! connection, bodies sized by `Content-Length` (or chunked, or to the end).

use serde_json::Value;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

/// The largest body taken: pictures arrive as base64 inside the JSON.
pub const MAX_BODY: usize = 512 * 1024 * 1024;
const MAX_HEAD: usize = 64 * 1024;

pub struct Request {
    pub method: String,
    /// The path without its query.
    pub path: String,
    /// The path with its query, as sent.
    pub target: String,
    pub content_type: Option<String>,
    pub body: Vec<u8>,
}

/// An answer: status, content type and body.
#[derive(Debug, PartialEq)]
pub struct Reply {
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
}

pub const JSON: &str = "application/json";

#[derive(Debug, PartialEq)]
pub enum ReadError {
    /// The other side closed before sending a whole message.
    Closed,
    TooLarge,
    Bad(String),
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadError::Closed => write!(f, "the connection closed early"),
            ReadError::TooLarge => write!(f, "the message is too large"),
            ReadError::Bad(why) => write!(f, "{why}"),
        }
    }
}

/// The head (up to the blank line) and whatever body bytes came with it.
fn read_head(stream: &mut impl Read) -> Result<(String, Vec<u8>), ReadError> {
    let mut seen = Vec::new();
    let mut chunk = [0u8; 16 * 1024];
    loop {
        if let Some(end) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&seen[..end]).to_string();
            return Ok((head, seen[end + 4..].to_vec()));
        }
        if seen.len() > MAX_HEAD {
            return Err(ReadError::TooLarge);
        }
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => return Err(ReadError::Closed),
            Ok(n) => seen.extend_from_slice(&chunk[..n]),
        }
    }
}

fn header<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().skip(1).find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.trim().eq_ignore_ascii_case(name).then_some(value.trim())
    })
}

/// Read until `have` holds at least `want` bytes.
fn fill(stream: &mut impl Read, have: &mut Vec<u8>, want: usize) -> Result<(), ReadError> {
    let mut chunk = [0u8; 64 * 1024];
    while have.len() < want {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => return Err(ReadError::Closed),
            Ok(n) => have.extend_from_slice(&chunk[..n]),
        }
    }
    Ok(())
}

/// Decode a chunked body; `data` already holds what arrived with the head.
fn read_chunked(stream: &mut impl Read, mut data: Vec<u8>) -> Result<Vec<u8>, ReadError> {
    let mut body = Vec::new();
    let mut at = 0;
    loop {
        let line_end = loop {
            if let Some(end) = data[at..].windows(2).position(|w| w == b"\r\n") {
                break at + end;
            }
            let len = data.len();
            fill(stream, &mut data, len + 1)?;
        };
        let line = String::from_utf8_lossy(&data[at..line_end]).to_string();
        let size_text = line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_text, 16).map_err(|_| ReadError::Bad("bad chunk size".into()))?;
        if body.len() + size > MAX_BODY {
            return Err(ReadError::TooLarge);
        }
        if size == 0 {
            return Ok(body);
        }
        let start = line_end + 2;
        fill(stream, &mut data, start + size + 2)?;
        body.extend_from_slice(&data[start..start + size]);
        at = start + size + 2;
    }
}

/// The body after a head: by length, chunked, or (when `to_end`) to the end of the stream.
fn read_body(stream: &mut impl Read, head: &str, mut rest: Vec<u8>, to_end: bool) -> Result<Vec<u8>, ReadError> {
    if header(head, "transfer-encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked")) {
        return read_chunked(stream, rest);
    }
    match header(head, "content-length") {
        Some(text) => {
            let length: usize = text.parse().map_err(|_| ReadError::Bad("bad Content-Length".into()))?;
            if length > MAX_BODY {
                return Err(ReadError::TooLarge);
            }
            fill(stream, &mut rest, length)?;
            rest.truncate(length);
            Ok(rest)
        }
        None if to_end => {
            let mut chunk = [0u8; 64 * 1024];
            loop {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => return Ok(rest),
                    Ok(n) if rest.len() + n > MAX_BODY => return Err(ReadError::TooLarge),
                    Ok(n) => rest.extend_from_slice(&chunk[..n]),
                }
            }
        }
        None => Ok(Vec::new()),
    }
}

pub fn read_request(stream: &mut impl Read) -> Result<Request, ReadError> {
    let (head, rest) = read_head(stream)?;
    let mut parts = head.lines().next().unwrap_or("").split_whitespace();
    let (Some(method), Some(target)) = (parts.next(), parts.next()) else {
        return Err(ReadError::Bad("bad request line".into()));
    };
    let path = target.split('?').next().unwrap_or(target).to_string();
    let body = read_body(stream, &head, rest, false)?;
    let content_type = header(&head, "content-type").map(str::to_string);
    Ok(Request { method: method.to_ascii_uppercase(), path, target: target.to_string(), content_type, body })
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Status",
    }
}

#[cfg(test)]
pub fn write_response(stream: &mut impl Write, status: u16, body: &[u8]) -> std::io::Result<()> {
    write_typed(stream, status, JSON, body)
}

pub fn write_typed(stream: &mut impl Write, status: u16, content_type: &str, body: &[u8]) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        reason(status),
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

/// `HTTP/1.1 200 OK` -> 200.
pub fn parse_status(line: &str) -> Option<u16> {
    let mut parts = line.split_whitespace();
    parts.next().filter(|version| version.starts_with("HTTP/"))?;
    parts.next()?.parse().ok()
}

/// One request to `address` (`host:port`); the status and body of the answer.
pub fn call(
    address: &str,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    timeout: Duration,
) -> Result<(u16, Vec<u8>), String> {
    send(address, method, path, body.map(|body| (JSON, body)), timeout).map(|reply| (reply.status, reply.body))
}

/// One request with a body of the given content type; the whole answer.
pub fn send(
    address: &str,
    method: &str,
    path: &str,
    body: Option<(&str, &[u8])>,
    timeout: Duration,
) -> Result<Reply, String> {
    let socket = address
        .to_socket_addrs()
        .map_err(|e| format!("{address}: {e}"))?
        .next()
        .ok_or_else(|| format!("{address}: no address"))?;
    let mut stream =
        TcpStream::connect_timeout(&socket, Duration::from_secs(2)).map_err(|e| format!("{address}: {e}"))?;
    stream.set_read_timeout(Some(timeout)).map_err(|e| e.to_string())?;
    stream.set_write_timeout(Some(timeout)).map_err(|e| e.to_string())?;
    let (content_type, body) = body.unwrap_or((JSON, &[]));
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: {address}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).and_then(|_| stream.write_all(body)).map_err(|e| format!("{address}: {e}"))?;
    let (head, rest) = read_head(&mut stream).map_err(|e| format!("{address}{path}: {e}"))?;
    let status = parse_status(head.lines().next().unwrap_or("")).ok_or_else(|| format!("{address}{path}: not HTTP"))?;
    let content_type = header(&head, "content-type").unwrap_or(JSON).to_string();
    let body = read_body(&mut stream, &head, rest, true).map_err(|e| format!("{address}{path}: {e}"))?;
    Ok(Reply { status, content_type, body })
}

/// [`call`] with JSON both ways; a body that is not JSON comes back as a string.
pub fn call_json(
    address: &str,
    method: &str,
    path: &str,
    body: Option<&Value>,
    timeout: Duration,
) -> Result<(u16, Value), String> {
    let bytes = body.map(|value| value.to_string().into_bytes());
    let (status, reply) = call(address, method, path, bytes.as_deref(), timeout)?;
    let value = serde_json::from_slice(&reply)
        .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&reply).trim().to_string()));
    Ok((status, value))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_lines_parse() {
        assert_eq!(parse_status("HTTP/1.1 200 OK"), Some(200));
        assert_eq!(parse_status("HTTP/1.1 503 Service Unavailable"), Some(503));
        assert_eq!(parse_status("garbage 200"), None);
        assert_eq!(parse_status(""), None);
    }

    #[test]
    fn a_request_is_read_to_the_end_of_its_body() {
        let text = b"POST /rupokar/v1/jobs?x=1 HTTP/1.1\r\nHost: h\r\ncontent-length: 7\r\n\r\n{\"a\":1}extra";
        let request = read_request(&mut &text[..]).unwrap();
        assert_eq!((request.method.as_str(), request.path.as_str()), ("POST", "/rupokar/v1/jobs"));
        assert_eq!(request.body, b"{\"a\":1}");
    }

    #[test]
    fn a_chunked_body_is_joined() {
        let text = b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2;x\r\nde\r\n0\r\n\r\n";
        assert_eq!(read_request(&mut &text[..]).unwrap().body, b"abcde");
    }

    #[test]
    fn broken_requests_are_errors_not_panics() {
        assert_eq!(read_request(&mut &b"GET / HTTP/1.1\r\n"[..]).err(), Some(ReadError::Closed));
        assert!(matches!(read_request(&mut &b"\r\n\r\n"[..]), Err(ReadError::Bad(_))));
        let short = b"POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc";
        assert_eq!(read_request(&mut &short[..]).err(), Some(ReadError::Closed));
        let huge = format!("POST / HTTP/1.1\r\nContent-Length: {}\r\n\r\n", MAX_BODY + 1);
        assert_eq!(read_request(&mut huge.as_bytes()).err(), Some(ReadError::TooLarge));
        let bad = b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n";
        assert!(matches!(read_request(&mut &bad[..]), Err(ReadError::Bad(_))));
    }

    #[test]
    fn nothing_answers_on_a_closed_port() {
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        assert!(call(&format!("127.0.0.1:{port}"), "GET", "/v1/models", None, Duration::from_secs(1)).is_err());
    }

    #[test]
    fn a_call_reads_the_answer() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let answer = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let request = read_request(&mut stream).unwrap();
            assert_eq!(request.body, b"{\"q\":1}");
            write_response(&mut stream, 202, b"{\"id\":\"j\"}").unwrap();
        });
        let body = serde_json::json!({"q": 1});
        let (status, reply) = call_json(&address, "POST", "/x", Some(&body), Duration::from_secs(5)).unwrap();
        assert_eq!((status, reply["id"].as_str()), (202, Some("j")));
        answer.join().unwrap();
    }
}
