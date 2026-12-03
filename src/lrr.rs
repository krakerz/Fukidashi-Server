//! Client for the LANraragi API: page list and page images.

use std::fmt;
use std::time::Duration;

use anyhow::{Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use reqwest::{Client, StatusCode};
use url::Url;

/// Maximum response body size read from LANraragi (32 MiB).
const MAX_LRR_BODY: usize = 32 * 1024 * 1024;

/// LANraragi API key. Its `Debug` output never shows the key.
#[derive(Clone, PartialEq, Eq)]
pub struct ApiKey(String);

impl ApiKey {
    /// Wraps a key; blank keys count as no key.
    pub fn new(key: &str) -> Option<Self> {
        let key = key.trim();
        (!key.is_empty()).then(|| Self(key.to_owned()))
    }

    /// Value of the `Authorization` header (`Bearer base64(key)`).
    fn header(&self) -> String {
        format!("Bearer {}", STANDARD.encode(&self.0))
    }
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiKey(<redacted>)")
    }
}

/// Why LANraragi could not serve a request.
#[derive(Debug, thiserror::Error)]
pub enum LrrError {
    #[error("archive not found")]
    ArchiveNotFound,
    #[error("LANraragi rejected the API key")]
    Unauthorized,
    #[error("LANraragi unreachable: {0}")]
    Unreachable(String),
}

/// HTTP client with the timeouts used for LANraragi (15 s connect, 60 s read).
///
/// # Errors
/// The TLS backend fails to initialise.
pub fn http_client() -> Result<Client> {
    Ok(Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(60))
        .build()?)
}

/// Normalises a LANraragi base URL: http(s) only, no trailing slash.
///
/// # Errors
/// The text is not an http(s) URL.
pub fn normalize_base(raw: &str) -> Result<String> {
    let url = Url::parse(raw.trim())?;
    if !matches!(url.scheme(), "http" | "https") || url.host().is_none() {
        bail!("not an http(s) URL");
    }
    Ok(url.as_str().trim_end_matches('/').to_owned())
}

/// One LANraragi server, optionally with an API key.
#[derive(Debug, Clone)]
pub struct LrrSource {
    base: String,
    api_key: Option<ApiKey>,
    client: Client,
}

impl LrrSource {
    /// `base` must already be normalised (see [`normalize_base`]).
    pub fn new(base: String, api_key: Option<ApiKey>, client: Client) -> Self {
        Self {
            base,
            api_key,
            client,
        }
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    pub fn set_api_key(&mut self, key: ApiKey) {
        self.api_key = Some(key);
    }

    fn get(&self, url: &str) -> reqwest::RequestBuilder {
        let request = self.client.get(url);
        // The key only goes to the LANraragi server itself, never to other hosts.
        match (&self.api_key, same_origin(&self.base, url)) {
            (Some(key), true) => request.header("Authorization", key.header()),
            _ => request,
        }
    }

    async fn checked(&self, url: &str) -> Result<reqwest::Response, LrrError> {
        let response = self
            .get(url)
            .send()
            .await
            .map_err(|e| LrrError::Unreachable(e.without_url().to_string()))?;
        match response.status() {
            s if s.is_success() => Ok(response),
            StatusCode::NOT_FOUND | StatusCode::BAD_REQUEST => Err(LrrError::ArchiveNotFound),
            StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => Err(LrrError::Unauthorized),
            s => Err(LrrError::Unreachable(format!("HTTP {s}"))),
        }
    }

    /// Page URLs of an archive in reader order (index = app page number).
    ///
    /// # Errors
    /// [`LrrError`] when the list cannot be fetched or parsed.
    pub async fn page_urls(&self, arcid: &str) -> Result<Vec<String>, LrrError> {
        let url = format!("{}/api/archives/{arcid}/files", self.base);
        let response = self.checked(&url).await?;
        let bytes = read_body_capped(response, MAX_LRR_BODY).await?;
        let body: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|e| LrrError::Unreachable(format!("bad file list: {e}")))?;
        let pages = body.get("pages").unwrap_or(&body);
        let list = pages
            .as_array()
            .ok_or_else(|| LrrError::Unreachable("bad file list".into()))?;
        Ok(list
            .iter()
            .map(|raw| {
                let text = raw.as_str().map_or_else(|| raw.to_string(), str::to_owned);
                resolve_page(&self.base, &text)
            })
            .collect())
    }

    /// Downloads one page image.
    ///
    /// # Errors
    /// [`LrrError`] on any failure.
    pub async fn fetch(&self, url: &str) -> Result<Vec<u8>, LrrError> {
        let response = self.checked(url).await?;
        read_body_capped(response, MAX_LRR_BODY).await
    }
}

fn same_origin(base: &str, url: &str) -> bool {
    let (Ok(base), Ok(target)) = (Url::parse(base), Url::parse(url)) else {
        return false;
    };
    base.origin() == target.origin()
}

async fn read_body_capped(
    mut response: reqwest::Response,
    max_bytes: usize,
) -> Result<Vec<u8>, LrrError> {
    if let Some(len) = response.content_length()
        && len > max_bytes as u64
    {
        return Err(LrrError::Unreachable(format!(
            "response too large ({len} bytes)"
        )));
    }
    let mut buf = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| LrrError::Unreachable(e.without_url().to_string()))?
    {
        if buf.len().saturating_add(chunk.len()) > max_bytes {
            return Err(LrrError::Unreachable(format!(
                "response exceeded {max_bytes} byte limit"
            )));
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

/// Resolves a page path like `LrrClient.getArchiveFiles`: absolute URLs stay,
/// `./x` and `x` and `/x` hang off the base.
fn resolve_page(base: &str, raw: &str) -> String {
    let path = raw.trim();
    if path.starts_with("http://") || path.starts_with("https://") {
        return path.to_owned();
    }
    let rel = if let Some(rest) = path.strip_prefix("./") {
        format!("/{rest}")
    } else if path.starts_with('/') {
        path.to_owned()
    } else {
        format!("/{path}")
    };
    format!("{base}{rel}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_like_the_app() {
        let base = "http://lrr:3000";
        assert_eq!(
            resolve_page(base, "./api/a/p?path=x"),
            "http://lrr:3000/api/a/p?path=x"
        );
        assert_eq!(resolve_page(base, "/api/a"), "http://lrr:3000/api/a");
        assert_eq!(resolve_page(base, "api/a"), "http://lrr:3000/api/a");
        assert_eq!(
            resolve_page(base, " https://cdn/x.jpg "),
            "https://cdn/x.jpg"
        );
    }

    #[test]
    fn base_is_normalised() {
        assert_eq!(
            normalize_base(" http://Host:3000/ ").unwrap(),
            "http://host:3000"
        );
        assert!(normalize_base("ftp://x").is_err());
        assert!(normalize_base("nonsense").is_err());
    }

    #[test]
    fn key_is_redacted_and_blank_is_none() {
        let key = ApiKey::new(" secret ").unwrap();
        assert!(!format!("{key:?}").contains("secret"));
        assert_eq!(key.header(), "Bearer c2VjcmV0");
        assert!(ApiKey::new("  ").is_none());
    }

    #[test]
    fn same_origin_checks_scheme_host_and_port() {
        let base = "http://lrr:3000";
        assert!(same_origin(base, "http://lrr:3000/api/archives/1/files"));
        assert!(!same_origin(base, "http://lrr:3000.evil.com/api/a"));
        assert!(!same_origin(base, "https://lrr:3000/api/a"));
        assert!(!same_origin(base, "http://lrr:3001/api/a"));
        assert!(!same_origin(base, "not a url"));
    }
}
