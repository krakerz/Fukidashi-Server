//! Book jobs: page queue, one inference worker, result bookkeeping.
//!
//! Priority of the next page to read: explicit page requests (newest first, one per
//! book: a newer request or focus of a book demotes its older ones to read-ahead),
//! then the most recently touched book in focus order, then other books (most recent
//! first). A prefetch stage downloads the pages at the head of that order while the
//! worker is busy.

mod render;
mod scheduler;
mod types;
mod uploads;
mod worker;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use tokio::sync::Notify;
use tokio::task::JoinHandle;
use tracing::{info, warn};

use scheduler::{Job, PageId, State};
use worker::read_page;

use crate::cache::{BookKey, Cache};
use crate::engine::inpaint::{CleanSpec, Inpainter, Patch};
use crate::engine::mask::Mask;
use crate::engine::{PageRecognizer, PageResult};
use crate::lrr::{ApiKey, LrrError, LrrSource};
use crate::render::Typesetter;
use crate::render::fonts::FontStore;

pub use scheduler::focus_order;
pub use types::*;

/// A page plus the key of the work being gated.
type GateId = (PageId, String);

struct Inner {
    engine: Arc<dyn PageRecognizer>,
    /// `None` when inpainting is off (disabled, no GPU, or the model did not load).
    inpainter: Option<Arc<dyn Inpainter>>,
    /// One gate per page being cleaned, so concurrent requests compute once.
    cleaning: Mutex<HashMap<PageId, Arc<tokio::sync::Mutex<()>>>>,
    /// One gate per (page, render key) being rendered, and per (page, `t:` + translation key)
    /// being translated; shared by client requests and the render-ahead task.
    gates: Mutex<HashMap<GateId, Arc<tokio::sync::Mutex<()>>>>,
    typesetter: Arc<dyn Typesetter>,
    /// Translated uploads by image id (their profiles and memoised results).
    images: Mutex<uploads::ImageRegistry>,
    fonts: Option<Arc<FontStore>>,
    /// Client of the translators.
    translate_client: reqwest::Client,
    /// Free web endpoints rate-limit: at most two page translations at a time.
    translate_gate: tokio::sync::Semaphore,
    /// Focus clean/render/translate requests in flight; render-ahead waits while any runs.
    focus_requests: AtomicUsize,
    /// Wakes the render-ahead task.
    render_wake: Notify,
    cache: Arc<Cache>,
    cfg: JobsConfig,
    client: reqwest::Client,
    state: Mutex<State>,
    /// Wakes the driver.
    wake: Notify,
    /// Wakes request handlers waiting for a page.
    progress: Notify,
    /// No new page is started while set.
    paused: AtomicBool,
    /// Pages recognised without error since start.
    pages_read: AtomicU64,
}

/// Owns the scheduler task; dropping it stops the worker.
pub struct Jobs {
    inner: Arc<Inner>,
    driver: JoinHandle<()>,
    render_ahead: JoinHandle<()>,
}

impl Drop for Jobs {
    fn drop(&mut self) {
        self.driver.abort();
        self.render_ahead.abort();
    }
}

impl Jobs {
    /// Starts the worker. Must be called inside a Tokio runtime.
    pub fn new(
        engine: Arc<dyn PageRecognizer>,
        cache: Arc<Cache>,
        cfg: JobsConfig,
        client: reqwest::Client,
    ) -> Self {
        Self::with_inpainter(engine, None, cache, cfg, client)
    }

    /// Like [`Jobs::new`], with an inpainter serving the `clean` requests.
    pub fn with_inpainter(
        engine: Arc<dyn PageRecognizer>,
        inpainter: Option<Arc<dyn Inpainter>>,
        cache: Arc<Cache>,
        cfg: JobsConfig,
        client: reqwest::Client,
    ) -> Self {
        Self::with_render(
            engine,
            inpainter,
            cache,
            cfg,
            client,
            RenderSetup::default(),
        )
    }

    /// Like [`Jobs::with_inpainter`], with the typesetter, fonts and translator client of
    /// the render pipeline.
    pub fn with_render(
        engine: Arc<dyn PageRecognizer>,
        inpainter: Option<Arc<dyn Inpainter>>,
        cache: Arc<Cache>,
        cfg: JobsConfig,
        client: reqwest::Client,
        render: RenderSetup,
    ) -> Self {
        let inner = Arc::new(Inner {
            engine,
            inpainter,
            cleaning: Mutex::new(HashMap::new()),
            gates: Mutex::new(HashMap::new()),
            typesetter: render.typesetter,
            images: Mutex::new(uploads::ImageRegistry::default()),
            fonts: render.fonts,
            translate_client: render.client,
            translate_gate: tokio::sync::Semaphore::new(cfg.translate_concurrency.max(1)),
            focus_requests: AtomicUsize::new(0),
            render_wake: Notify::new(),
            cache,
            cfg,
            client,
            state: Mutex::new(State::default()),
            wake: Notify::new(),
            progress: Notify::new(),
            paused: AtomicBool::new(false),
            pages_read: AtomicU64::new(0),
        });
        let driver = tokio::spawn(Arc::clone(&inner).drive());
        let render_ahead = tokio::spawn(Arc::clone(&inner).render_ahead_loop());
        Self {
            inner,
            driver,
            render_ahead,
        }
    }

    pub fn ocr_version(&self) -> u32 {
        self.inner.engine.ocr_version()
    }

    pub fn typesetter_version(&self) -> u32 {
        self.inner.typesetter.version()
    }

    pub fn device(&self) -> &str {
        self.inner.engine.device()
    }

    /// Whether `clean` requests are served.
    pub fn inpaint_enabled(&self) -> bool {
        self.inner.inpainter.is_some()
    }

    /// Stops starting new pages; a page being read finishes.
    pub fn pause(&self) {
        if !self.inner.paused.swap(true, Ordering::Relaxed) {
            info!("OCR paused");
        }
    }

    pub fn resume(&self) {
        if self.inner.paused.swap(false, Ordering::Relaxed) {
            info!("OCR resumed");
        }
        self.inner.wake.notify_one();
    }

    pub fn is_paused(&self) -> bool {
        self.inner.paused.load(Ordering::Relaxed)
    }

    /// Pages (book pages and uploads) recognised without error since start.
    pub fn pages_read(&self) -> u64 {
        self.inner.pages_read.load(Ordering::Relaxed)
    }

    /// Pages still waiting to be read, over all jobs.
    pub fn queue(&self) -> usize {
        let state = self.inner.lock();
        state.jobs.iter().map(|j| j.results.len() - j.done()).sum()
    }

    /// Drops in-memory book jobs and upload memos so subsequent requests re-read from disk.
    pub fn clear_memory_cache(&self) {
        *self.inner.images.lock().expect("images lock poisoned") =
            uploads::ImageRegistry::default();
        let mut state = self.inner.lock();
        state.jobs.clear();
        state.explicit.clear();
        state.fetched.clear();
    }

    /// Opens (or re-focuses) the job of a book.
    ///
    /// `base` is a normalised LANraragi URL. Opening a book again returns the
    /// same job, moves its focus to `page` and retries pages that failed.
    ///
    /// # Errors
    /// [`LrrError`] when the page list cannot be fetched.
    pub async fn open_book(
        &self,
        base: &str,
        archive_id: &str,
        page: usize,
        api_key: Option<ApiKey>,
        render: ProfileChange,
    ) -> Result<BookInfo, LrrError> {
        let key = BookKey::new(base, archive_id);
        if let Some(info) = self
            .inner
            .refocus(&key, page, api_key.clone(), render.clone())
        {
            return Ok(info);
        }
        let source = LrrSource::new(base.to_owned(), api_key.clone(), self.inner.client.clone());
        let urls = source.page_urls(archive_id).await?;
        // Another request may have opened the same book meanwhile.
        if let Some(info) = self
            .inner
            .refocus(&key, page, api_key.clone(), render.clone())
        {
            return Ok(info);
        }
        let cache = Arc::clone(&self.inner.cache);
        let want = self.inner.engine.tuning_key();
        let cache_key = key.clone();
        let cache_urls = urls.clone();
        let (results, seq, finished) = tokio::task::spawn_blocking(move || {
            match cache.sync_page_list(&cache_key, &cache_urls) {
                Ok(true) => info!(
                    book = cache_key.as_str(),
                    "page list changed, cache dropped"
                ),
                Ok(false) => {}
                Err(e) => warn!(error = %e, "cannot write page list"),
            }
            let mut results: Vec<Option<Arc<PageResult>>> = Vec::with_capacity(cache_urls.len());
            let (mut seq, mut finished) = (0, Vec::new());
            for index in 0..cache_urls.len() {
                // A result read with other tracing settings does not count.
                let cached = cache
                    .get_page(&cache_key, index)
                    .filter(|r| r.tuning == want)
                    .map(Arc::new);
                if cached.is_some() {
                    seq += 1;
                    finished.push((seq, index));
                }
                results.push(cached);
            }
            (results, seq, finished)
        })
        .await
        .unwrap_or_else(|e| {
            warn!(error = %e, "cache scan task failed");
            (vec![None; urls.len()], 0, Vec::new())
        });
        let job = Job {
            id: key.as_str()[..16].to_owned(),
            key: key.clone(),
            source,
            results,
            urls,
            seq,
            finished,
            focus: page,
            last_touch: Instant::now(),
            render: match &render {
                ProfileChange::Set(profile) => Some(Arc::clone(profile)),
                ProfileChange::Keep | ProfileChange::Clear => None,
            },
            render_ahead: None,
        };
        let info = BookInfo {
            job_id: job.id.clone(),
            pages: job.results.len(),
            done: job.done(),
            render: job.render.as_deref().map(RenderSummary::of),
        };
        {
            let mut state = self.inner.lock();
            // Two concurrent open_book calls can both miss the early refocus before scanning cache.
            if let Some(existing) = Inner::refocus_locked(&mut state, &key, page, api_key, render) {
                drop(state);
                self.inner.wake.notify_one();
                return Ok(existing);
            }
            state.jobs.push(job);
            while state.jobs.len() > self.inner.cfg.max_jobs {
                let oldest = state
                    .jobs
                    .iter()
                    .min_by_key(|j| j.last_touch)
                    .map(|j| j.id.clone());
                match oldest {
                    Some(id) => {
                        info!(job = id, "evicting least recent job");
                        state.remove_job(&id);
                    }
                    None => break,
                }
            }
        }
        self.inner.wake.notify_one();
        Ok(info)
    }

    /// One page: from the job if finished, else (for [`PageIntent::Focus`])
    /// bumps it to the front of the queue and waits up to `wait` for it.
    ///
    /// # Errors
    /// [`JobsError`] for an unknown job or an index outside the book.
    pub async fn page(
        &self,
        job_id: &str,
        index: usize,
        wait: Duration,
        intent: PageIntent,
    ) -> Result<PageWait, JobsError> {
        self.inner.page(job_id, index, wait, intent).await
    }

    /// The inpainted patches of a page: waits for its OCR like [`Jobs::page`], then
    /// computes them (once, however many requests ask) and caches them on disk.
    ///
    /// # Errors
    /// [`CleanError`]: inpainting off, unknown job, bad index, failed download or inference.
    pub async fn clean(
        &self,
        job_id: &str,
        index: usize,
        wait: Duration,
        intent: PageIntent,
        force: bool,
    ) -> Result<CleanWait, CleanError> {
        self.run_clean(
            job_id,
            index,
            wait,
            intent,
            move |inner, inpainter, page, key, source, url| async move {
                if page.error.is_some() {
                    return Ok(Vec::new());
                }
                if force {
                    let specs: Vec<CleanSpec> = page
                        .regions
                        .iter()
                        .map(|r| CleanSpec {
                            id: r.id,
                            patch_box: r.bbox,
                            mask_box: r.bbox,
                            mask: r.mask.clone(),
                            force: true,
                        })
                        .collect();
                    if specs.is_empty() {
                        return Ok(Vec::new());
                    }
                    return inner
                        .clean_page_specs(inpainter, index, source, &url, specs)
                        .await;
                }
                if page.regions.iter().all(|r| r.mask.is_none()) {
                    return Ok(Vec::new());
                }
                inner
                    .clean_page(inpainter, &page, key, index, source, &url)
                    .await
            },
        )
        .await
    }

    /// Inpaints caller-specified regions/masks for a page (waits for OCR like [`Jobs::clean`],
    /// never reads or writes the `GET .../clean` disk cache).
    ///
    /// # Errors
    /// [`CleanError`]: inpainting off, unknown job, bad index, failed download or inference.
    pub async fn clean_custom(
        &self,
        job_id: &str,
        index: usize,
        wait: Duration,
        intent: PageIntent,
        inputs: Vec<CleanRegionInput>,
    ) -> Result<CleanWait, CleanError> {
        self.run_clean(
            job_id,
            index,
            wait,
            intent,
            |inner, inpainter, page, _key, source, url| async move {
                if page.error.is_some() {
                    return Ok(Vec::new());
                }
                let specs = resolve_clean_specs(&page, inputs);
                if specs.is_empty() {
                    return Ok(Vec::new());
                }
                inner
                    .clean_page_specs(inpainter, index, source, &url, specs)
                    .await
            },
        )
        .await
    }

    async fn run_clean<F, Fut>(
        &self,
        job_id: &str,
        index: usize,
        wait: Duration,
        intent: PageIntent,
        f: F,
    ) -> Result<CleanWait, CleanError>
    where
        F: FnOnce(
            Arc<Inner>,
            Arc<dyn Inpainter>,
            Arc<PageResult>,
            BookKey,
            LrrSource,
            String,
        ) -> Fut,
        Fut: std::future::Future<Output = Result<Vec<Patch>, CleanError>>,
    {
        let Some(inpainter) = self.inner.inpainter.clone() else {
            return Err(CleanError::Disabled);
        };
        let _focus = render::FocusGuard::for_intent(&self.inner, intent);
        let page = match self.page(job_id, index, wait, intent).await? {
            PageWait::Ready(page) => page,
            PageWait::Pending { position } => return Ok(CleanWait::Pending { position }),
        };
        let (key, source, url) = {
            let mut state = self.inner.lock();
            let job = state.job_mut(job_id).ok_or(JobsError::JobNotFound)?;
            (job.key.clone(), job.source.clone(), job.urls[index].clone())
        };
        let id: PageId = (job_id.to_owned(), index);
        let gate = {
            let mut gates = self.inner.cleaning.lock().expect("cleaning lock poisoned");
            Arc::clone(gates.entry(id.clone()).or_default())
        };
        let patches = {
            let _turn = gate.lock().await;
            f(Arc::clone(&self.inner), inpainter, page, key, source, url).await
        };
        self.inner
            .cleaning
            .lock()
            .expect("cleaning lock poisoned")
            .remove(&id);
        patches.map(CleanWait::Ready)
    }

    /// Pages finished after `since`; waits up to `wait` when there are none.
    ///
    /// # Errors
    /// [`JobsError::JobNotFound`] for an unknown job.
    pub async fn pages_since(
        &self,
        job_id: &str,
        since: u64,
        wait: Duration,
    ) -> Result<Batch, JobsError> {
        let deadline = Instant::now() + wait;
        loop {
            let notified = self.inner.progress.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let mut state = self.inner.lock();
                let job = state.job_mut(job_id).ok_or(JobsError::JobNotFound)?;
                job.touch(None);
                let mut fresh: Vec<(u64, usize)> = job
                    .finished
                    .iter()
                    .copied()
                    .filter(|e| e.0 > since)
                    .collect();
                fresh.sort_unstable();
                let remaining = deadline.saturating_duration_since(Instant::now());
                if !fresh.is_empty() || remaining.is_zero() {
                    let pages = fresh
                        .iter()
                        .filter_map(|&(_, i)| job.results[i].clone())
                        .collect();
                    return Ok(Batch {
                        seq: job.seq,
                        done: job.done(),
                        total: job.results.len(),
                        pages,
                    });
                }
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            let _ = tokio::time::timeout(remaining, notified).await;
        }
    }

    /// Reads an uploaded image right away (it only waits for a page already
    /// being read), cached by the sha256 of its bytes.
    ///
    /// # Errors
    /// [`ImageError`] when the bytes are no supported image or inference fails.
    pub async fn recognize_image(&self, bytes: Vec<u8>) -> Result<PageResult, ImageError> {
        self.inner.recognize_image(Arc::new(bytes)).await
    }
}

impl Inner {
    async fn recognize_image(&self, bytes: Arc<Vec<u8>>) -> Result<PageResult, ImageError> {
        let sha = hex::encode(Sha256::digest(bytes.as_slice()));
        let cache = Arc::clone(&self.cache);
        let sha_for_get = sha.clone();
        let want = self.engine.tuning_key();
        if let Some(hit) = tokio::task::spawn_blocking(move || cache.get_image(&sha_for_get))
            .await
            .ok()
            .flatten()
            .filter(|r| r.tuning == want)
        {
            return Ok(hit);
        }
        let engine = Arc::clone(&self.engine);
        let cache = Arc::clone(&self.cache);
        let result = tokio::task::spawn_blocking(move || {
            let page = read_page(engine.as_ref(), &bytes, 0)?;
            if let Err(e) = cache.put_image(&sha, &page) {
                warn!(error = %e, "cannot cache upload result");
            }
            if cache.cap_check_due()
                && let Err(e) = cache.enforce_cap()
            {
                warn!(error = %e, "cache size check failed");
            }
            Ok::<_, ImageError>(page)
        })
        .await
        .map_err(|_| ImageError::Inference)??;
        if result.error.is_none() {
            self.pages_read.fetch_add(1, Ordering::Relaxed);
        }
        Ok(result)
    }
}

/// Held by a waiting page request: if the request is dropped while still waiting
/// (the client disconnected), its page loses the explicit priority.
struct WaiterGuard {
    inner: Arc<Inner>,
    id: PageId,
    armed: bool,
}

impl WaiterGuard {
    fn new(inner: &Arc<Inner>, job_id: &str, index: usize) -> Self {
        Self {
            inner: Arc::clone(inner),
            id: (job_id.to_owned(), index),
            armed: true,
        }
    }

    /// The request finished normally; its priority stays until a newer one.
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        if self.armed {
            let mut state = self.inner.lock();
            state.explicit.retain(|p| *p != self.id);
        }
    }
}

/// Caller override for one region in `POST /v1/books/{job_id}/pages/{index}/clean`.
#[derive(Debug, Clone)]
pub struct CleanRegionInput {
    pub id: usize,
    pub bbox: Option<[i32; 4]>,
    pub mask: Option<Mask>,
    pub force: bool,
}

fn resolve_clean_specs(page: &PageResult, inputs: Vec<CleanRegionInput>) -> Vec<CleanSpec> {
    inputs
        .into_iter()
        .filter_map(|input| {
            let region = page.regions.iter().find(|r| r.id == input.id);
            match (region, input.mask) {
                (Some(r), Some(mask)) => {
                    let bbox = input.bbox.unwrap_or(r.bbox);
                    Some(CleanSpec {
                        id: input.id,
                        patch_box: bbox,
                        mask_box: bbox,
                        mask: Some(mask),
                        force: input.force,
                    })
                }
                (Some(r), None) => {
                    if r.mask.is_none() && !input.force {
                        return None;
                    }
                    Some(CleanSpec {
                        id: input.id,
                        patch_box: input.bbox.unwrap_or(r.bbox),
                        mask_box: r.bbox,
                        mask: r.mask.clone(),
                        force: input.force,
                    })
                }
                (None, Some(mask)) => {
                    let bbox = input.bbox?;
                    Some(CleanSpec {
                        id: input.id,
                        patch_box: bbox,
                        mask_box: bbox,
                        mask: Some(mask),
                        force: input.force,
                    })
                }
                (None, None) => None,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_job(id: &str, pages: usize) -> Job {
        Job {
            id: id.to_owned(),
            key: BookKey::new("http://lrr.test", id),
            source: LrrSource::new("http://lrr.test".to_owned(), None, reqwest::Client::new()),
            urls: (0..pages).map(|i| format!("/p/{i}")).collect(),
            results: vec![None; pages],
            seq: 0,
            finished: Vec::new(),
            focus: 0,
            last_touch: Instant::now(),
            render: None,
            render_ahead: None,
        }
    }

    struct Never;

    impl crate::engine::PageRecognizer for Never {
        fn recognize(&self, _: &image::DynamicImage) -> anyhow::Result<PageResult> {
            unreachable!("no page is read in this test")
        }
        fn ocr_version(&self) -> u32 {
            1
        }
        fn device(&self) -> &str {
            "test"
        }
    }

    fn idle_jobs(dir: &std::path::Path) -> Jobs {
        Jobs::new(
            Arc::new(Never),
            Arc::new(Cache::new(dir, 1, 10)),
            JobsConfig::default(),
            reqwest::Client::new(),
        )
    }

    #[tokio::test]
    async fn prefetch_request_does_not_demote_the_focused_page() {
        let dir = tempfile::tempdir().expect("temp dir");
        let jobs = idle_jobs(dir.path());
        {
            let mut state = jobs.inner.lock();
            let mut job = test_job("book", 100);
            // Unroutable, so downloads hang and nothing completes during the test.
            job.source =
                LrrSource::new("http://10.255.255.1:9".into(), None, reqwest::Client::new());
            state.jobs.push(job);
        }
        let zero = Duration::ZERO;
        jobs.page("book", 30, zero, PageIntent::Focus)
            .await
            .expect("focus");
        jobs.page("book", 31, zero, PageIntent::Prefetch)
            .await
            .expect("prefetch");
        let next = jobs.inner.lock().upcoming(1);
        assert_eq!(next, vec![("book".to_owned(), 30)]);
        // Without the flag the later request wins.
        jobs.page("book", 31, zero, PageIntent::Focus)
            .await
            .expect("focus");
        let next = jobs.inner.lock().upcoming(1);
        assert_eq!(next, vec![("book".to_owned(), 31)]);
    }

    #[tokio::test]
    async fn waiter_dropped_while_waiting_loses_priority() {
        let dir = tempfile::tempdir().expect("temp dir");
        let jobs = idle_jobs(dir.path());
        {
            let mut state = jobs.inner.lock();
            state.jobs.push(test_job("book", 10));
            state.request_page("book", 4);
        }
        let mut guard = WaiterGuard::new(&jobs.inner, "book", 4);
        guard.disarm();
        drop(guard);
        assert_eq!(
            jobs.inner.lock().explicit.len(),
            1,
            "finished request keeps priority"
        );
        drop(WaiterGuard::new(&jobs.inner, "book", 4));
        assert!(
            jobs.inner.lock().explicit.is_empty(),
            "dropped waiter loses it"
        );
    }
}
