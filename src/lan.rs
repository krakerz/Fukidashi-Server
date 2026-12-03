//! LAN-only guard: refuses peers outside private address ranges.

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;

use axum::extract::rejection::ExtensionRejection;
use axum::extract::{ConnectInfo, Request, State};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use crate::api::ApiError;
use crate::settings::Settings;

/// Loopback, RFC 1918, link-local, CGNAT (100.64.0.0/10) and IPv6 ULA / link-local.
pub fn is_lan(ip: IpAddr) -> bool {
    match ip.to_canonical() {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || (o[0] == 100 && o[1] & 0xC0 == 0x40)
        }
        IpAddr::V6(v6) => {
            let s0 = v6.segments()[0];
            v6.is_loopback() || s0 & 0xfe00 == 0xfc00 || s0 & 0xffc0 == 0xfe80
        }
    }
}

/// Middleware: 403 for peers that are not on the LAN unless `allow_public` is set (live).
pub async fn guard(
    State(settings): State<Arc<Settings>>,
    peer: Result<ConnectInfo<SocketAddr>, ExtensionRejection>,
    request: Request,
    next: Next,
) -> Response {
    let allowed = settings.allow_public() || peer.is_ok_and(|ConnectInfo(addr)| is_lan(addr.ip()));
    if allowed {
        next.run(request).await
    } else {
        ApiError::Forbidden.into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    #[test]
    fn lan_ranges_pass() {
        for ok in [
            "127.0.0.1",
            "10.1.2.3",
            "172.16.0.9",
            "192.168.1.11",
            "169.254.3.4",
            "100.64.0.1",
            "100.127.255.255",
            "::1",
            "fd12::1",
            "fe80::1",
            "::ffff:192.168.1.2",
        ] {
            assert!(is_lan(ip(ok)), "{ok}");
        }
    }

    #[test]
    fn public_addresses_are_refused() {
        for bad in [
            "8.8.8.8",
            "100.128.0.1",
            "172.32.0.1",
            "2001:4860:4860::8888",
            "::ffff:8.8.8.8",
        ] {
            assert!(!is_lan(ip(bad)), "{bad}");
        }
    }
}
