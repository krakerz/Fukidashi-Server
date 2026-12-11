//! Fonts: bundled OFL faces (embedded in the binary) and sha256-pinned downloads for scripts
//! the bundled faces lack (CJK, Thai).
//!
//! The font database is filled from embedded bytes and downloaded files only: no system font
//! scan, so output is the same on every machine.
//!
//! Provenance of the embedded files (SIL OFL 1.1, licences in `assets/fonts/OFL-*.txt`):
//! - `ComicNeue-Bold.ttf` sha256 `3e7e5fcc...bd61e`, `ComicNeue-Regular.ttf` sha256
//!   `a0ee5a37...79360`: google/fonts `ofl/comicneue` (Comic Neue 2.51, github.com/crozynski/comicneue).
//! - `NotoSans-Regular.ttf` sha256 `f5f552c8...ece5`, `NotoSans-Bold.ttf` sha256 `3a08a47d...cc05`:
//!   notofonts/notofonts.github.io at commit `e454dbec6cefaa8ecabfbab59881a68a1af43cb9`,
//!   `fonts/NotoSans/full/ttf/` (built from notofonts/latin-greek-cyrillic, `NotoSans-v2.015`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use cosmic_text::{FontSystem, fontdb};
use futures_util::StreamExt;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use tracing::{info, warn};

/// Where a font's bytes come from.
#[derive(Debug, Clone, Copy)]
pub enum FontSource {
    /// Compiled into the binary.
    Embedded(&'static [u8]),
    /// Downloaded on first use, pinned by checksum.
    Download {
        url: &'static str,
        sha256: &'static str,
        size_bytes: u64,
        /// File name below `<models_dir>/fonts/`.
        file: &'static str,
    },
}

/// One font the API can name.
#[derive(Debug, Clone, Copy)]
pub struct FontInfo {
    /// Name used in `style.font` and `GET /v1/fonts`.
    pub name: &'static str,
    /// Family name inside the font file.
    pub family: &'static str,
    pub scripts: &'static [&'static str],
    /// CSS-style weight (400 regular, 700 bold).
    pub weight: u16,
    pub source: FontSource,
}

impl FontInfo {
    pub fn is_bundled(&self) -> bool {
        matches!(self.source, FontSource::Embedded(_))
    }

    /// Size of the font file in bytes.
    pub fn size_bytes(&self) -> u64 {
        match self.source {
            FontSource::Embedded(b) => b.len() as u64,
            FontSource::Download { size_bytes, .. } => size_bytes,
        }
    }
}

const COMIC_NEUE_BOLD: &[u8] = include_bytes!("../../assets/fonts/ComicNeue-Bold.ttf");
const COMIC_NEUE: &[u8] = include_bytes!("../../assets/fonts/ComicNeue-Regular.ttf");
const NOTO_SANS: &[u8] = include_bytes!("../../assets/fonts/NotoSans-Regular.ttf");
const NOTO_SANS_BOLD: &[u8] = include_bytes!("../../assets/fonts/NotoSans-Bold.ttf");

/// Every font the API accepts. The first four are embedded; the rest download on first use
/// (CJK: raw files of notofonts/noto-cjk at tag `Sans2.004`, `Sans/SubsetOTF/<LANG>/`, OFL 1.1;
/// Thai: notofonts.github.io at the commit above).
pub const FONTS: &[FontInfo] = &[
    FontInfo {
        name: "comic-neue-bold",
        family: "Comic Neue",
        scripts: &["latin"],
        weight: 700,
        source: FontSource::Embedded(COMIC_NEUE_BOLD),
    },
    FontInfo {
        name: "comic-neue",
        family: "Comic Neue",
        scripts: &["latin"],
        weight: 400,
        source: FontSource::Embedded(COMIC_NEUE),
    },
    FontInfo {
        name: "noto-sans",
        family: "Noto Sans",
        scripts: &["latin", "cyrillic", "greek"],
        weight: 400,
        source: FontSource::Embedded(NOTO_SANS),
    },
    FontInfo {
        name: "noto-sans-bold",
        family: "Noto Sans",
        scripts: &["latin", "cyrillic", "greek"],
        weight: 700,
        source: FontSource::Embedded(NOTO_SANS_BOLD),
    },
    FontInfo {
        name: "noto-sans-cjk-sc",
        family: "Noto Sans CJK SC",
        scripts: &["han-simplified"],
        weight: 400,
        source: FontSource::Download {
            url: "https://raw.githubusercontent.com/notofonts/noto-cjk/Sans2.004/Sans/SubsetOTF/SC/NotoSansSC-Regular.otf",
            sha256: "faa6c9df652116dde789d351359f3d7e5d2285a2b2a1f04a2d7244df706d5ea9",
            size_bytes: 8_331_336,
            file: "NotoSansSC-Regular.otf",
        },
    },
    FontInfo {
        name: "noto-sans-cjk-tc",
        family: "Noto Sans CJK TC",
        scripts: &["han-traditional"],
        weight: 400,
        source: FontSource::Download {
            url: "https://raw.githubusercontent.com/notofonts/noto-cjk/Sans2.004/Sans/SubsetOTF/TC/NotoSansTC-Regular.otf",
            sha256: "5bab0cb3c1cf89dde07c4a95a4054b195afbcfe784d69d75c340780712237537",
            size_bytes: 5_683_368,
            file: "NotoSansTC-Regular.otf",
        },
    },
    FontInfo {
        name: "noto-sans-cjk-kr",
        family: "Noto Sans CJK KR",
        scripts: &["hangul"],
        weight: 400,
        source: FontSource::Download {
            url: "https://raw.githubusercontent.com/notofonts/noto-cjk/Sans2.004/Sans/SubsetOTF/KR/NotoSansKR-Regular.otf",
            sha256: "69975a0ac8472717870aefeab0a4d52739308d90856b9955313b2ad5e0148d68",
            size_bytes: 4_644_748,
            file: "NotoSansKR-Regular.otf",
        },
    },
    FontInfo {
        name: "noto-sans-cjk-jp",
        family: "Noto Sans CJK JP",
        scripts: &["kana", "han-japanese"],
        weight: 400,
        source: FontSource::Download {
            url: "https://raw.githubusercontent.com/notofonts/noto-cjk/Sans2.004/Sans/SubsetOTF/JP/NotoSansJP-Regular.otf",
            sha256: "dff723ba59d57d136764a04b9b2d03205544f7cd785a711442d6d2d085ac5073",
            size_bytes: 4_533_028,
            file: "NotoSansJP-Regular.otf",
        },
    },
    FontInfo {
        name: "noto-sans-thai",
        family: "Noto Sans Thai",
        scripts: &["thai"],
        weight: 400,
        source: FontSource::Download {
            url: "https://raw.githubusercontent.com/notofonts/notofonts.github.io/e454dbec6cefaa8ecabfbab59881a68a1af43cb9/fonts/NotoSansThai/full/ttf/NotoSansThai-Regular.ttf",
            sha256: "2101faa471942570d506a394df7da555d15246c7814c7522c63d4fa85b0d8d88",
            size_bytes: 72_812,
            file: "NotoSansThai-Regular.ttf",
        },
    },
];

/// The font the style names, `None` for an unknown name.
pub fn info(name: &str) -> Option<&'static FontInfo> {
    FONTS.iter().find(|f| f.name == name)
}

/// Family name of a font, `None` for an unknown name.
pub fn family_for(name: &str) -> Option<&'static str> {
    info(name).map(|f| f.family)
}

/// The downloadable font a target language needs, `None` when the bundled fonts cover it.
pub fn script_font_for(lang: &str) -> Option<&'static str> {
    match lang {
        "zh" | "zh-CN" | "zh-Hans" | "zh-SG" => Some("noto-sans-cjk-sc"),
        "zh-TW" | "zh-HK" | "zh-Hant" => Some("noto-sans-cjk-tc"),
        "ko" => Some("noto-sans-cjk-kr"),
        "ja" => Some("noto-sans-cjk-jp"),
        "th" => Some("noto-sans-thai"),
        _ => None,
    }
}

/// A [`FontSystem`] holding only the embedded fonts, with Noto Sans as the sans-serif default
/// (the glyph fallback for what Comic Neue lacks, such as Cyrillic and Vietnamese).
pub fn font_system() -> FontSystem {
    let mut db = fontdb::Database::new();
    for font in FONTS {
        if let FontSource::Embedded(bytes) = font.source {
            db.load_font_source(fontdb::Source::Binary(Arc::new(bytes)));
        }
    }
    db.set_sans_serif_family("Noto Sans");
    FontSystem::new_with_locale_and_db("en-US".to_owned(), db)
}

/// Download state of one font.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FontStatus {
    Ready,
    Downloading,
    Failed(String),
    /// Not on disk and no download running.
    Missing,
}

/// Downloaded fonts below `<models_dir>/fonts/`, one deduplicated download per font.
#[derive(Debug)]
pub struct FontStore {
    dir: PathBuf,
    client: reqwest::Client,
    state: Mutex<HashMap<&'static str, FontStatus>>,
}

impl FontStore {
    pub fn new(models_dir: &Path, client: reqwest::Client) -> Arc<Self> {
        Arc::new(Self {
            dir: models_dir.join("fonts"),
            client,
            state: Mutex::new(HashMap::new()),
        })
    }

    /// Path of a downloadable font's file.
    pub fn path(&self, font: &FontInfo) -> Option<PathBuf> {
        match font.source {
            FontSource::Download { file, .. } => Some(self.dir.join(file)),
            FontSource::Embedded(_) => None,
        }
    }

    /// Current state. Bundled fonts are always [`FontStatus::Ready`]; a file on disk is
    /// verified against its checksum once.
    pub fn status(&self, name: &str) -> FontStatus {
        let Some(font) = info(name) else {
            return FontStatus::Missing;
        };
        let FontSource::Download { sha256, file, .. } = font.source else {
            return FontStatus::Ready;
        };
        let mut state = self.state.lock().expect("font state lock poisoned");
        if let Some(s) = state.get(font.name) {
            return s.clone();
        }
        let path = self.dir.join(file);
        let status = if file_sha256(&path).is_ok_and(|h| h == sha256) {
            FontStatus::Ready
        } else {
            FontStatus::Missing
        };
        if status == FontStatus::Ready {
            state.insert(font.name, FontStatus::Ready);
        }
        status
    }

    /// Start the download unless the font is ready or already downloading. A failed font is
    /// retried by the next call.
    pub fn ensure(self: &Arc<Self>, name: &str) {
        let Some(font) = info(name) else { return };
        if !matches!(font.source, FontSource::Download { .. }) {
            return;
        }
        if matches!(
            self.status(name),
            FontStatus::Ready | FontStatus::Downloading
        ) {
            return;
        }
        self.state
            .lock()
            .expect("font state lock poisoned")
            .insert(font.name, FontStatus::Downloading);
        let store = Arc::clone(self);
        tokio::spawn(async move {
            let result = store.download(font).await;
            let status = match result {
                Ok(()) => FontStatus::Ready,
                Err(e) => {
                    warn!(font = font.name, error = %format!("{e:#}"), "font download failed");
                    FontStatus::Failed(format!("{e:#}"))
                }
            };
            store
                .state
                .lock()
                .expect("font state lock poisoned")
                .insert(font.name, status);
        });
    }

    /// Bytes of a ready downloaded font.
    ///
    /// # Errors
    /// The font is not downloadable or the file cannot be read.
    pub fn read(&self, name: &str) -> Result<Vec<u8>> {
        let font = info(name).with_context(|| format!("unknown font {name}"))?;
        let path = self
            .path(font)
            .with_context(|| format!("{name} is bundled"))?;
        std::fs::read(&path).with_context(|| format!("reading {}", path.display()))
    }

    // Same temp file + sha256 + atomic rename as `models::download`.
    async fn download(&self, font: &FontInfo) -> Result<()> {
        let FontSource::Download {
            url, sha256, file, ..
        } = font.source
        else {
            bail!("{} is bundled", font.name);
        };
        tokio::fs::create_dir_all(&self.dir).await?;
        let dest = self.dir.join(file);
        let tmp = dest.with_extension("part");
        info!(font = font.name, "downloading font");
        let response = self
            .client
            .get(url)
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .with_context(|| format!("downloading {url}"))?;
        let mut out = tokio::fs::File::create(&tmp).await?;
        let mut hasher = Sha256::new();
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.with_context(|| format!("downloading {url}"))?;
            hasher.update(&chunk);
            out.write_all(&chunk).await?;
        }
        out.flush().await?;
        drop(out);
        let digest = hex::encode(hasher.finalize());
        if digest != sha256 {
            let _ = tokio::fs::remove_file(&tmp).await;
            bail!("{}: sha256 mismatch (got {digest})", font.name);
        }
        tokio::fs::rename(&tmp, &dest).await?;
        info!(font = font.name, "font ready");
        Ok(())
    }
}

fn file_sha256(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_and_resolve() {
        for f in FONTS {
            assert_eq!(info(f.name).map(|i| i.name), Some(f.name));
        }
        let mut names: Vec<_> = FONTS.iter().map(|f| f.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), FONTS.len());
        assert_eq!(family_for("comic-neue-bold"), Some("Comic Neue"));
        assert_eq!(family_for("nope"), None);
    }

    #[test]
    fn download_entries_are_pinned() {
        for f in FONTS {
            if let FontSource::Download {
                url,
                sha256,
                size_bytes,
                file,
            } = f.source
            {
                assert!(url.starts_with("https://"), "{}", f.name);
                assert!(url.ends_with(file), "{}", f.name);
                assert_eq!(sha256.len(), 64, "{}", f.name);
                assert!(sha256.bytes().all(|b| b.is_ascii_hexdigit()), "{}", f.name);
                assert!(size_bytes > 1000, "{}", f.name);
            }
        }
    }

    #[test]
    fn script_fonts() {
        assert_eq!(script_font_for("ja"), Some("noto-sans-cjk-jp"));
        assert_eq!(script_font_for("zh-Hant"), Some("noto-sans-cjk-tc"));
        assert_eq!(script_font_for("th"), Some("noto-sans-thai"));
        assert_eq!(script_font_for("en"), None);
        for lang in ["zh", "zh-Hant", "ko", "ja", "th"] {
            assert!(info(script_font_for(lang).unwrap()).is_some());
        }
    }

    #[test]
    fn embedded_families_load() {
        let fs = font_system();
        let families: Vec<String> = fs
            .db()
            .faces()
            .flat_map(|f| f.families.iter().map(|(n, _)| n.clone()))
            .collect();
        assert!(families.iter().any(|n| n == "Comic Neue"), "{families:?}");
        assert!(families.iter().any(|n| n == "Noto Sans"), "{families:?}");
    }

    #[test]
    fn status_of_bundled_and_missing() {
        let dir = tempfile::tempdir().unwrap();
        let store = FontStore::new(dir.path(), reqwest::Client::new());
        assert_eq!(store.status("comic-neue-bold"), FontStatus::Ready);
        assert_eq!(store.status("noto-sans-thai"), FontStatus::Missing);
        // a file with the wrong content is not ready
        std::fs::create_dir_all(dir.path().join("fonts")).unwrap();
        std::fs::write(dir.path().join("fonts/NotoSansThai-Regular.ttf"), b"x").unwrap();
        assert_eq!(store.status("noto-sans-thai"), FontStatus::Missing);
    }
}
