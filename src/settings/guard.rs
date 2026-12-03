use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;

use axum::extract::rejection::ExtensionRejection;
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{Method, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use super::Settings;
use crate::api::ApiError;

/// Middleware: settings routes only answer this computer, and only the page's own
/// JSON requests (guards against other hosts, DNS rebinding and cross-site forms).
pub(super) async fn local_only(
    State(settings): State<Arc<Settings>>,
    peer: Result<ConnectInfo<SocketAddr>, ExtensionRejection>,
    request: Request,
    next: Next,
) -> Response {
    let peer = peer.ok().map(|ConnectInfo(addr)| addr.ip());
    match check_request(&settings, peer, &request) {
        Ok(()) => next.run(request).await,
        Err(e) => e.into_response(),
    }
}

fn check_request(
    settings: &Settings,
    peer: Option<IpAddr>,
    request: &Request,
) -> Result<(), ApiError> {
    if !peer.is_some_and(|ip| settings.is_local(ip)) {
        return Err(ApiError::NotLocal);
    }
    let host = match request.headers().get(header::HOST) {
        Some(v) => Some(v.to_str().map_err(|_| ApiError::NotLocal)?),
        None => request.uri().authority().map(|a| a.as_str()),
    };
    if let Some(host) = host
        && !host_is_local(host, settings.bound_ip())
    {
        return Err(ApiError::NotLocal);
    }
    if matches!(*request.method(), Method::GET | Method::HEAD) {
        return Ok(());
    }
    let json = request
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.to_ascii_lowercase().starts_with("application/json"));
    if !json {
        return Err(ApiError::BadRequest("expected application/json".into()));
    }
    if let Some(origin) = request.headers().get(header::ORIGIN) {
        let same = host.is_some_and(|h| origin.to_str().ok() == Some(&format!("http://{h}")));
        if !same {
            return Err(ApiError::NotLocal);
        }
    }
    Ok(())
}

/// `localhost`, a loopback literal or the bound IP, with or without a port.
fn host_is_local(host: &str, bound: Option<IpAddr>) -> bool {
    let name = if let Some(rest) = host.strip_prefix('[') {
        rest.split(']').next().unwrap_or(rest)
    } else if host.matches(':').count() == 1 {
        host.split(':').next().unwrap_or(host)
    } else {
        host
    };
    if name.eq_ignore_ascii_case("localhost") {
        return true;
    }
    name.parse::<IpAddr>().is_ok_and(|ip| {
        let ip = ip.to_canonical();
        ip.is_loopback() || Some(ip) == bound
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_check() {
        for host in [
            "localhost:8790",
            "127.0.0.1:8790",
            "[::1]:8790",
            "LOCALHOST",
        ] {
            assert!(host_is_local(host, None), "{host}");
        }
        for host in ["evil.example:8790", "192.168.1.2:8790"] {
            assert!(!host_is_local(host, None), "{host}");
        }
        let bound = Some(IpAddr::from([192, 168, 1, 2]));
        assert!(host_is_local("192.168.1.2:8790", bound));
    }
}
