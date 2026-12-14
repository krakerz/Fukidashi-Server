use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;

use axum::extract::rejection::ExtensionRejection;
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{Html, IntoResponse, Response};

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
    let wants_html = matches!(*request.method(), Method::GET | Method::HEAD)
        && request
            .headers()
            .get(header::ACCEPT)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.contains("text/html"));
    match check_request(&settings, peer, &request) {
        Ok(()) => next.run(request).await,
        Err(ApiError::NotLocal) if wants_html => (
            StatusCode::FORBIDDEN,
            Html(
                "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">\
                 <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\
                 <meta name=\"color-scheme\" content=\"dark light\">\
                 <title>Fukidashi Server — Settings Restricted</title>\
                 <style>body{font-family:system-ui,sans-serif;max-width:34rem;margin:4rem auto;padding:0 1.25rem;line-height:1.5}\
                 code{padding:.15em .35em;border-radius:4px;background:rgba(127,127,127,.15)}</style></head>\
                 <body><h1>Settings are local-only</h1>\
                 <p>Remote access to the settings page is disabled on this server.</p>\
                 <p>To open settings from another device on your network, enable \
                 <code>settings_allow_remote = true</code> in <code>config.toml</code> \
                 (or toggle it in the local settings UI), and optionally restrict access with \
                 <code>settings_allowed_ips</code>.</p></body></html>",
            ),
        )
            .into_response(),
        Err(e) => e.into_response(),
    }
}

fn check_request(
    settings: &Settings,
    peer: Option<IpAddr>,
    request: &Request,
) -> Result<(), ApiError> {
    if !peer.is_some_and(|ip| settings.settings_ip_allowed(ip)) {
        return Err(ApiError::NotLocal);
    }
    let host = match request.headers().get(header::HOST) {
        Some(v) => Some(v.to_str().map_err(|_| ApiError::NotLocal)?),
        None => request.uri().authority().map(|a| a.as_str()),
    };
    if let Some(host) = host
        && !host_allowed(host, settings)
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
    let name = strip_host_port(host);
    if name.eq_ignore_ascii_case("localhost") {
        return true;
    }
    name.parse::<IpAddr>().is_ok_and(|ip| {
        let ip = ip.to_canonical();
        ip.is_loopback() || Some(ip) == bound
    })
}

fn host_allowed(host: &str, settings: &Settings) -> bool {
    if host_is_local(host, settings.bound_ip()) {
        return true;
    }
    if !settings.settings_allow_remote() {
        return false;
    }
    let name = strip_host_port(host);
    if let Ok(ip) = name.parse::<IpAddr>() {
        return crate::lan::is_lan(ip) || settings.allow_public();
    }
    name.to_ascii_lowercase().ends_with(".local")
}

fn strip_host_port(host: &str) -> &str {
    if let Some(rest) = host.strip_prefix('[') {
        rest.split(']').next().unwrap_or(rest)
    } else if host.matches(':').count() == 1 {
        host.split(':').next().unwrap_or(host)
    } else {
        host
    }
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
