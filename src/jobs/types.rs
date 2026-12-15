//! Public types for the job scheduler.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::{Arc, RwLock};

use serde::Serialize;

use crate::engine::PageResult;
use crate::engine::inpaint::{DEFAULT_EXTRA_DILATE, Patch};
use crate::lrr::LrrError;
use crate::render::fonts::FontStore;
use crate::render::{
    LayoutTypesetter, Part, RegionBehavior, RenderProfile, TranslatorSource, Typesetter,
};
use crate::translate::{BackendKind, TranslateError};

/// Default for [`JobsConfig::render_ahead`].
pub const DEFAULT_RENDER_AHEAD: usize = 3;
/// Largest accepted `render_ahead`.
pub const MAX_RENDER_AHEAD: usize = 10;

/// Tunables of the job scheduler.
#[derive(Debug, Clone)]
pub struct JobsConfig {
    /// Pages downloaded ahead of the one being read.
    pub fetch_concurrency: usize,
    /// Pages translated at the same time.
    pub translate_concurrency: usize,
    /// A job nobody touched for this long is dropped.
    pub idle: std::time::Duration,
    /// Live jobs; the least recently touched one is evicted beyond this.
    pub max_jobs: usize,
    /// Extra dilation around detected text masks when inpainting, in page pixels.
    pub inpaint_dilate: Arc<AtomicUsize>,
    /// Whether `Sfx` regions are kept untouched during inpainting (live setting).
    pub skip_sfx_inpaint: Arc<AtomicBool>,
    /// Whether uniform light speech bubbles are filled directly instead of LaMa (live setting).
    pub flat_bubble_cleanup: Arc<AtomicBool>,
    /// Whether rendered page images are stored on disk (live setting).
    pub render_cache: Arc<AtomicBool>,
    /// Pages rendered ahead of the one being read, 0 = off (live setting).
    pub render_ahead: Arc<AtomicUsize>,
    /// Per-role pipeline toggles and per-style typesetting overrides.
    pub region_behavior: Arc<RwLock<RegionBehavior>>,
}

impl Default for JobsConfig {
    fn default() -> Self {
        Self {
            fetch_concurrency: 3,
            translate_concurrency: 2,
            idle: std::time::Duration::from_secs(30 * 60),
            max_jobs: 4,
            inpaint_dilate: Arc::new(AtomicUsize::new(DEFAULT_EXTRA_DILATE)),
            skip_sfx_inpaint: Arc::new(AtomicBool::new(true)),
            flat_bubble_cleanup: Arc::new(AtomicBool::new(true)),
            render_cache: Arc::new(AtomicBool::new(true)),
            render_ahead: Arc::new(AtomicUsize::new(DEFAULT_RENDER_AHEAD)),
            region_behavior: Arc::new(RwLock::new(RegionBehavior::default())),
        }
    }
}

/// What the render pipeline needs besides the OCR engine.
#[derive(Clone)]
pub struct RenderSetup {
    pub typesetter: Arc<dyn Typesetter>,
    /// Downloadable script fonts; `None`: only the bundled fonts exist.
    pub fonts: Option<Arc<FontStore>>,
    /// Client of the translators.
    pub client: reqwest::Client,
}

impl Default for RenderSetup {
    fn default() -> Self {
        Self {
            typesetter: Arc::new(LayoutTypesetter::new()),
            fonts: None,
            client: reqwest::Client::new(),
        }
    }
}

/// What `open_book` does with the render profile of the job.
#[derive(Debug, Clone, Default)]
pub enum ProfileChange {
    /// The request had no `render` field: the job keeps the profile it has.
    #[default]
    Keep,
    /// `"render": null`.
    Clear,
    Set(Arc<RenderProfile>),
}

/// The part of a render profile that is echoed to clients (never secrets).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RenderSummary {
    pub target_lang: String,
    pub translator_kind: BackendKind,
    pub translator_source: TranslatorSource,
    pub font: String,
}

impl RenderSummary {
    pub(super) fn of(profile: &RenderProfile) -> Self {
        Self {
            target_lang: profile.target_lang.clone(),
            translator_kind: profile.translator.kind(),
            translator_source: profile.translator_source,
            font: profile.style.font.clone(),
        }
    }
}

/// Why a job lookup failed.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum JobsError {
    #[error("job not found")]
    JobNotFound,
    #[error("page index out of range")]
    BadIndex,
}

/// Why an uploaded image could not be read.
#[derive(Debug, thiserror::Error)]
pub enum ImageError {
    #[error("unsupported image")]
    Unsupported,
    #[error("inference failed")]
    Inference,
}

/// Summary returned when a book is opened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BookInfo {
    pub job_id: String,
    pub pages: usize,
    pub done: usize,
    /// The render profile of the job after this call.
    pub render: Option<RenderSummary>,
}

/// Outcome of asking for one page.
#[derive(Debug, Clone)]
pub enum PageWait {
    Ready(Arc<PageResult>),
    /// Not finished yet; `position` pages are scheduled before it.
    Pending {
        position: usize,
    },
}

/// Outcome of asking for the inpainted patches of one page.
#[derive(Debug, Clone)]
pub enum CleanWait {
    Ready(Vec<Patch>),
    /// The page's OCR is not finished yet; `position` pages are scheduled before it.
    Pending {
        position: usize,
    },
}

/// Why the patches of a page could not be produced.
#[derive(Debug, thiserror::Error)]
pub enum CleanError {
    #[error("inpainting is not enabled")]
    Disabled,
    #[error(transparent)]
    Jobs(#[from] JobsError),
    #[error("page download failed: {0}")]
    Download(#[from] LrrError),
    #[error("unsupported image")]
    Unsupported,
    #[error("inpainting failed")]
    Inference,
}

/// Why a page is asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageIntent {
    /// The reader wants this page now: it becomes the explicit focus.
    Focus,
    /// Speculative (next page): never takes the focus or demotes the focused
    /// page, the page just keeps its read-ahead priority.
    Prefetch,
    /// The server's own render-ahead: like `Prefetch`, but the job is not kept alive by it.
    Background,
}

/// Pages finished after a sequence number.
#[derive(Debug, Clone)]
pub struct Batch {
    pub seq: u64,
    pub done: usize,
    pub total: usize,
    pub pages: Vec<Arc<PageResult>>,
}

/// Outcome of asking for a rendered page.
#[derive(Debug, Clone)]
pub enum RenderWait {
    Ready(Rendered),
    /// Not finished yet (OCR queue or font download); `position` pages are scheduled before it.
    Pending {
        position: usize,
    },
}

/// An encoded rendered page.
#[derive(Debug, Clone)]
pub struct Rendered {
    pub bytes: Arc<Vec<u8>>,
    pub content_type: &'static str,
    /// Cache key of the image, also its `ETag`.
    pub key: String,
}

/// Outcome of asking for the translated texts of a page.
#[derive(Debug, Clone)]
pub enum TranslatedWait {
    Ready(Translated),
    Pending { position: usize },
}

/// Translated texts of one page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Translated {
    /// Region id to translated text (no part markers).
    pub texts: BTreeMap<usize, String>,
    /// Region id to the pieces of a joined bubble, one per lobe.
    pub parts: BTreeMap<usize, Vec<Part>>,
    /// Some regions that have text are missing.
    pub partial: bool,
    pub lang: String,
    pub engine: &'static str,
}

/// Why a page could not be translated or rendered.
#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    #[error("rendering needs inpainting, which is not enabled")]
    Unavailable,
    #[error("the book was opened without a render profile")]
    NoProfile,
    #[error("unsupported language {0:?}")]
    BadLang(String),
    #[error("font download failed: {0}")]
    FontUnavailable(String),
    #[error(transparent)]
    Clean(#[from] CleanError),
    #[error(transparent)]
    Jobs(#[from] JobsError),
    #[error("translation failed: {0}")]
    Translate(TranslateError),
    #[error("rendering failed")]
    Encode,
    #[error("no such image: unknown or evicted, upload it again")]
    ImageNotFound,
    #[error(transparent)]
    Image(#[from] ImageError),
    #[error("OCR is paused")]
    Paused,
}

/// Which parts besides the texts an image translation answers with.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImageParts {
    /// Clean patches per region (needs inpainting; ignored without it).
    pub clean: bool,
    /// Per-region crops of the rendered page (needs inpainting).
    pub rendered: bool,
}

/// What a client sends to translate one image.
#[derive(Debug)]
pub struct ImageRequest {
    pub bytes: Vec<u8>,
    pub profile: Arc<RenderProfile>,
    /// Source text of the previous page, for the translator.
    pub context: Option<String>,
    /// Bypass memoised and disk-cached translation and render results.
    pub force: bool,
}

/// The answer for one uploaded image.
#[derive(Debug, Clone)]
pub struct ImageOutput {
    pub image_id: String,
    pub page: Arc<PageResult>,
    /// Region id to translated text (no part markers).
    pub texts: BTreeMap<usize, String>,
    /// Region id to the pieces of a joined bubble, one per lobe.
    pub parts: BTreeMap<usize, Vec<Part>>,
    /// Some regions that have text are missing.
    pub partial: bool,
    pub lang: String,
    pub engine: &'static str,
    pub patches: Option<Vec<Patch>>,
    /// Crops of the rendered page (`id`, `box`, `png`), regions with no text omitted.
    pub rendered: Option<Vec<Patch>>,
}

/// Outcome of asking for an image translation.
#[derive(Debug, Clone)]
pub enum ImageWait {
    Ready(Box<ImageOutput>),
    /// Still running (the work goes on in the background).
    Pending {
        image_id: String,
    },
}

/// Outcome of asking for the full rendered image.
#[derive(Debug, Clone)]
pub enum ImageRenderWait {
    Ready(Rendered),
    Pending,
}
