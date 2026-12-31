//! In-process HTTP test harness helpers shared by server test modules.
use super::*;
use std::io::{Read, Write};
use std::net::TcpStream;
use tokio::net::TcpListener;

/// Consume the full request body before routing so early rejections (401/415/413)
/// cannot close the test connection with unread bytes and trigger a Windows RST.
pub(crate) async fn drain_request_body(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let (parts, body) = req.into_parts();
    let bytes = axum::body::to_bytes(body, usize::MAX)
        .await
        .expect("reading test request body");
    next.run(axum::extract::Request::from_parts(
        parts,
        axum::body::Body::from(bytes),
    ))
    .await
}

pub(crate) async fn spawn_server(
    state: Arc<AppState>,
    opts: ServerOptions,
) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    let app = build_router_with_options(state, opts)
        .layer(axum::middleware::from_fn(drain_request_body));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (addr, handle)
}

pub(crate) async fn http_req(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> (u16, String, String) {
    let body_bytes = body.unwrap_or("").as_bytes().to_vec();
    let has_body = body.is_some();
    let mut raw = format!(
        "{} {} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n",
        method, path
    );
    for (k, v) in headers {
        raw.push_str(&format!("{k}: {v}\r\n"));
    }
    if has_body {
        raw.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
    }
    raw.push_str("\r\n");

    let resp = tokio::task::spawn_blocking(move || {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.write_all(raw.as_bytes()).unwrap();
        if !body_bytes.is_empty() {
            stream.write_all(&body_bytes).unwrap();
        }
        stream.flush().unwrap();
        let mut buf = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::ConnectionAborted
                            | std::io::ErrorKind::ConnectionReset
                    ) && !buf.is_empty() =>
                {
                    break;
                }
                Err(e) => panic!("reading test HTTP response: {e}"),
            }
        }
        buf
    })
    .await
    .unwrap();

    let text = String::from_utf8_lossy(&resp).into_owned();
    let (head, body_part) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let mut lines = head.lines();
    let status_line = lines.next().unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let content_type = lines
        .find(|l| l.to_ascii_lowercase().starts_with("content-type:"))
        .map(|l| l.split_once(':').unwrap().1.trim().to_string())
        .unwrap_or_default();
    (status, content_type, body_part.to_string())
}
