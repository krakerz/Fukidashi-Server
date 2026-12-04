//! Public types for the job scheduler.

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use crate::engine::PageResult;
use crate::engine::inpaint::{DEFAULT_EXTRA_DILATE, Patch};
use crate::lrr::LrrError;

/// Tunables of the job scheduler.
#[derive(Debug, Clone)]
pub struct JobsConfig {
    /// Pages downloaded ahead of the one being read.
    pub fetch_concurrency: usize,
    /// A job nobody touched for this long is dropped.
    pub idle: std::time::Duration,
    /// Live jobs; the least recently touched one is evicted beyond this.
    pub max_jobs: usize,
    /// Extra dilation around detected text masks when inpainting, in page pixels.
    pub inpaint_dilate: Arc<AtomicUsize>,
}

impl Default for JobsConfig {
    fn default() -> Self {
        Self {
            fetch_concurrency: 3,
            idle: std::time::Duration::from_secs(30 * 60),
            max_jobs: 4,
            inpaint_dilate: Arc::new(AtomicUsize::new(DEFAULT_EXTRA_DILATE)),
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
}

/// Pages finished after a sequence number.
#[derive(Debug, Clone)]
pub struct Batch {
    pub seq: u64,
    pub done: usize,
    pub total: usize,
    pub pages: Vec<Arc<PageResult>>,
}
