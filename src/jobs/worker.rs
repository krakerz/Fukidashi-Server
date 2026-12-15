//! Async coordinator and background driver for book jobs.

use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::sync::{Arc, MutexGuard};
use std::time::{Duration, Instant};

use tokio::task::JoinSet;
use tracing::{debug, info, warn};

use super::scheduler::{Fetched, PageId, State};
use super::types::{
    BookInfo, CleanError, ImageError, JobsError, PageIntent, PageWait, ProfileChange, RenderSummary,
};
use super::{Inner, WaiterGuard};
use crate::cache::BookKey;
use crate::engine::inpaint::{CleanSpec, Inpainter, Patch};
use crate::engine::{PageRecognizer, PageResult};
use crate::lrr::{ApiKey, LrrError, LrrSource};

/// Longest the driver sleeps without being woken (idle expiry runs on wake-ups).
const DRIVER_TICK: Duration = Duration::from_secs(30);

struct FetchTask {
    id: PageId,
    source: LrrSource,
    url: String,
}

enum Next {
    /// Nothing ready: wait for a wake-up.
    Idle,
    /// A page finished (failed fetch) without inference.
    Progress,
    Infer {
        id: PageId,
        bytes: Vec<u8>,
        key: BookKey,
    },
}

/// Decodes and reads one page, timing the whole thing.
pub(super) fn read_page(
    engine: &dyn PageRecognizer,
    bytes: &[u8],
    index: usize,
) -> Result<PageResult, ImageError> {
    let start = Instant::now();
    let img = image::load_from_memory(bytes).map_err(|e| {
        debug!(error = %e, "image decode failed");
        ImageError::Unsupported
    })?;
    let mut result = engine.recognize(&img).map_err(|e| {
        warn!(error = %e, "inference failed");
        ImageError::Inference
    })?;
    result.index = index;
    result.ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(result)
}

fn lrr_code(e: &LrrError) -> &'static str {
    match e {
        LrrError::ArchiveNotFound => "page_not_found",
        LrrError::Unauthorized => "lrr_unauthorized",
        LrrError::Unreachable(_) => "lrr_unreachable",
    }
}

impl Inner {
    pub(super) fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("jobs state lock poisoned")
    }

    /// Re-focuses an already-open job under an existing state lock.
    pub(super) fn refocus_locked(
        state: &mut State,
        key: &BookKey,
        page: usize,
        api_key: Option<ApiKey>,
        render: ProfileChange,
    ) -> Option<BookInfo> {
        let job_id = state.jobs.iter().find(|j| j.key == *key)?.id.clone();
        // A new focus supersedes the explicit requests of earlier ones.
        state.request_page(&job_id, page);
        let job = state.job_mut(&job_id)?;
        if let Some(k) = api_key {
            job.source.set_api_key(k);
        }
        match render {
            ProfileChange::Keep => {}
            ProfileChange::Clear => job.render = None,
            ProfileChange::Set(profile) => job.render = Some(profile),
        }
        let failed: Vec<usize> = job
            .results
            .iter()
            .enumerate()
            .filter(|(_, r)| r.as_ref().is_some_and(|r| r.error.is_some()))
            .map(|(i, _)| i)
            .collect();
        for &i in &failed {
            job.results[i] = None;
            job.finished.retain(|e| e.1 != i);
        }
        Some(BookInfo {
            job_id: job.id.clone(),
            pages: job.results.len(),
            done: job.done(),
            render: job.render.as_deref().map(RenderSummary::of),
        })
    }

    /// An open job of `key`: re-focus it, retry its failed pages.
    pub(super) fn refocus(
        &self,
        key: &BookKey,
        page: usize,
        api_key: Option<ApiKey>,
        render: ProfileChange,
    ) -> Option<BookInfo> {
        let mut state = self.lock();
        let info = Self::refocus_locked(&mut state, key, page, api_key, render)?;
        drop(state);
        self.wake.notify_one();
        Some(info)
    }

    /// The scheduler: prefetch the head of the queue, read pages one at a time.
    pub(super) async fn drive(self: Arc<Self>) {
        // Owning fetches in a JoinSet aborts in-flight downloads when the driver is dropped.
        let mut fetches = JoinSet::new();
        loop {
            while fetches.try_join_next().is_some() {}
            let woken = self.wake.notified();
            tokio::pin!(woken);
            woken.as_mut().enable();
            let (to_fetch, next) = self.plan();
            for task in to_fetch {
                fetches.spawn(Arc::clone(&self).fetch(task));
            }
            match next {
                Next::Idle => {
                    let _ = tokio::time::timeout(DRIVER_TICK, woken).await;
                }
                Next::Progress => self.progress.notify_waiters(),
                Next::Infer { id, bytes, key } => self.infer(id, bytes, key).await,
            }
        }
    }

    /// Decides what to download and what to read now.
    fn plan(&self) -> (Vec<FetchTask>, Next) {
        let mut state = self.lock();
        let idle = self.cfg.idle;
        let expired: Vec<String> = state
            .jobs
            .iter()
            .filter(|j| j.last_touch.elapsed() > idle)
            .map(|j| j.id.clone())
            .collect();
        for id in expired {
            info!(job = id, "dropping idle job");
            state.remove_job(&id);
        }
        if self.paused.load(Ordering::Relaxed) {
            return (Vec::new(), Next::Idle);
        }

        let window = self.cfg.fetch_concurrency + 1;
        let picks = state.upcoming(window);
        let mut to_fetch = Vec::new();
        for id in &picks {
            if state.fetched.contains_key(id) || state.inferring.as_ref() == Some(id) {
                continue;
            }
            let Some(job) = state.jobs.iter().find(|j| j.id == id.0) else {
                continue;
            };
            to_fetch.push(FetchTask {
                id: id.clone(),
                source: job.source.clone(),
                url: job.urls[id.1].clone(),
            });
            state.fetched.insert(id.clone(), Fetched::Fetching);
        }
        if state.fetched.len() > window * 2 + 2 {
            let keep: HashSet<&PageId> = picks.iter().collect();
            state
                .fetched
                .retain(|id, f| keep.contains(id) || matches!(f, Fetched::Fetching));
        }

        let Some(head) = picks.first() else {
            return (to_fetch, Next::Idle);
        };
        let next = match state.fetched.get(head) {
            Some(Fetched::Ready(_)) => {
                let Some(Fetched::Ready(bytes)) = state.fetched.remove(head) else {
                    unreachable!("entry checked just above");
                };
                let key = state
                    .jobs
                    .iter()
                    .find(|j| j.id == head.0)
                    .map(|j| j.key.clone())
                    .expect("picked page belongs to a live job");
                state.inferring = Some(head.clone());
                Next::Infer {
                    id: head.clone(),
                    bytes,
                    key,
                }
            }
            Some(Fetched::Failed(code)) => {
                let code = *code;
                state.fetched.remove(head);
                let failed = PageResult::failed(head.1, code);
                Self::store_locked(&mut state, head, Arc::new(failed));
                Next::Progress
            }
            _ => Next::Idle,
        };
        (to_fetch, next)
    }

    async fn fetch(self: Arc<Self>, task: FetchTask) {
        let outcome = match task.source.fetch(&task.url).await {
            Ok(bytes) => Fetched::Ready(bytes),
            Err(e) => {
                warn!(page = task.id.1, error = %e, "page download failed");
                Fetched::Failed(lrr_code(&e))
            }
        };
        {
            let mut state = self.lock();
            // The entry is gone when its job was dropped meanwhile.
            if let Some(slot) = state.fetched.get_mut(&task.id) {
                *slot = outcome;
            }
        }
        self.wake.notify_one();
    }

    async fn infer(&self, id: PageId, bytes: Vec<u8>, key: BookKey) {
        let engine = Arc::clone(&self.engine);
        let cache = Arc::clone(&self.cache);
        let index = id.1;
        let outcome = tokio::task::spawn_blocking(move || {
            let page = read_page(engine.as_ref(), &bytes, index)?;
            if page.error.is_none() {
                if let Err(e) = cache.put_page(&key, &page) {
                    warn!(error = %e, "cannot cache page");
                }
                if cache.cap_check_due()
                    && let Err(e) = cache.enforce_cap()
                {
                    warn!(error = %e, "cache size check failed");
                }
            }
            Ok::<_, ImageError>(page)
        })
        .await;
        let result = match outcome {
            Ok(Ok(result)) => result,
            Ok(Err(ImageError::Unsupported)) => PageResult::failed(index, "unsupported_image"),
            Ok(Err(ImageError::Inference)) | Err(_) => PageResult::failed(index, "internal"),
        };
        info!(
            job = id.0,
            page = index,
            ms = result.ms,
            regions = result.regions.len(),
            "page read"
        );
        if result.error.is_none() {
            self.pages_read.fetch_add(1, Ordering::Relaxed);
        }
        {
            let mut state = self.lock();
            state.inferring = None;
            Self::store_locked(&mut state, &id, Arc::new(result));
        }
        self.progress.notify_waiters();
    }

    /// Cached patches of a page, else downloads it again and inpaints it. The OCR
    /// engine is not involved, so reading pages goes on meanwhile.
    pub(super) async fn clean_page(
        &self,
        inpainter: Arc<dyn Inpainter>,
        page: &Arc<PageResult>,
        key: BookKey,
        index: usize,
        source: LrrSource,
        url: &str,
    ) -> Result<Vec<Patch>, CleanError> {
        let dilate = self.cfg.inpaint_dilate.load(Ordering::Relaxed);
        let cache = Arc::clone(&self.cache);
        let cached_key = key.clone();
        let cached =
            tokio::task::spawn_blocking(move || cache.get_clean(&cached_key, index, dilate))
                .await
                .ok()
                .flatten();
        if let Some(patches) = cached {
            return Ok(patches);
        }
        let page = Arc::clone(page);
        let cache = Arc::clone(&self.cache);
        self.clean_with(index, source, url, move |img| {
            let patches = inpainter.clean(&img, &page.regions, dilate).map_err(|e| {
                warn!(error = %e, "inpainting failed");
                CleanError::Inference
            })?;
            if let Err(e) = cache.put_clean(&key, index, dilate, &patches) {
                warn!(error = %e, "cannot cache patches");
            }
            if cache.cap_check_due()
                && let Err(e) = cache.enforce_cap()
            {
                warn!(error = %e, "cache size check failed");
            }
            Ok(patches)
        })
        .await
    }

    /// Downloads the page and inpaints caller-specified [`CleanSpec`]s (not cached).
    pub(super) async fn clean_page_specs(
        &self,
        inpainter: Arc<dyn Inpainter>,
        index: usize,
        source: LrrSource,
        url: &str,
        specs: Vec<CleanSpec>,
    ) -> Result<Vec<Patch>, CleanError> {
        let dilate = self.cfg.inpaint_dilate.load(Ordering::Relaxed);
        self.clean_with(index, source, url, move |img| {
            inpainter.clean_specs(&img, &specs, dilate).map_err(|e| {
                warn!(error = %e, "inpainting failed");
                CleanError::Inference
            })
        })
        .await
    }

    async fn clean_with<F>(
        &self,
        index: usize,
        source: LrrSource,
        url: &str,
        work: F,
    ) -> Result<Vec<Patch>, CleanError>
    where
        F: FnOnce(image::RgbImage) -> Result<Vec<Patch>, CleanError> + Send + 'static,
    {
        self.with_page_image(source, url, move |img| {
            let start = Instant::now();
            let patches = work(img)?;
            debug!(
                page = index,
                ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
                patches = patches.len(),
                "page cleaned"
            );
            Ok(patches)
        })
        .await
    }

    /// Downloads and decodes a page, then runs `work` on it off the async threads.
    pub(super) async fn with_page_image<T, F>(
        &self,
        source: LrrSource,
        url: &str,
        work: F,
    ) -> Result<T, CleanError>
    where
        T: Send + 'static,
        F: FnOnce(image::RgbImage) -> Result<T, CleanError> + Send + 'static,
    {
        let bytes = source.fetch(url).await?;
        Self::with_image_bytes(Arc::new(bytes), work).await
    }

    /// Decodes an image, then runs `work` on it off the async threads.
    pub(super) async fn with_image_bytes<T, F>(
        bytes: Arc<Vec<u8>>,
        work: F,
    ) -> Result<T, CleanError>
    where
        T: Send + 'static,
        F: FnOnce(image::RgbImage) -> Result<T, CleanError> + Send + 'static,
    {
        tokio::task::spawn_blocking(move || {
            let img = image::load_from_memory(&bytes)
                .map_err(|e| {
                    debug!(error = %e, "image decode failed");
                    CleanError::Unsupported
                })?
                .to_rgb8();
            work(img)
        })
        .await
        .map_err(|_| CleanError::Inference)?
    }

    /// One page: from the job if finished, else (for [`PageIntent::Focus`])
    /// bumps it to the front of the queue and waits up to `wait` for it.
    pub(super) async fn page(
        self: &Arc<Self>,
        job_id: &str,
        index: usize,
        wait: Duration,
        intent: PageIntent,
    ) -> Result<PageWait, JobsError> {
        let deadline = Instant::now() + wait;
        let mut first = true;
        let mut waiter = WaiterGuard::new(self, job_id, index);
        if intent != PageIntent::Focus {
            waiter.disarm();
        }
        loop {
            let notified = self.progress.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let mut state = self.lock();
                let job = state.job_mut(job_id).ok_or(JobsError::JobNotFound)?;
                if index >= job.results.len() {
                    return Err(JobsError::BadIndex);
                }
                if first {
                    first = false;
                    match intent {
                        // Newest request wins: only the first look moves the focus.
                        PageIntent::Focus => {
                            state.request_page(job_id, index);
                        }
                        PageIntent::Prefetch => job.touch(None),
                        PageIntent::Background => {}
                    }
                    self.wake.notify_one();
                } else if intent != PageIntent::Background {
                    job.touch(None);
                }
                let job = state.job_mut(job_id).ok_or(JobsError::JobNotFound)?;
                if let Some(result) = &job.results[index] {
                    waiter.disarm();
                    return Ok(PageWait::Ready(Arc::clone(result)));
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    waiter.disarm();
                    let id = (job_id.to_owned(), index);
                    let position = state
                        .upcoming(usize::MAX)
                        .iter()
                        .position(|p| *p == id)
                        .unwrap_or(0);
                    return Ok(PageWait::Pending { position });
                }
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            let _ = tokio::time::timeout(remaining, notified).await;
        }
    }

    /// Records a finished page if its job is still alive.
    fn store_locked(state: &mut State, id: &PageId, result: Arc<PageResult>) {
        state.explicit.retain(|p| p != id);
        if let Some(job) = state.job_mut(&id.0) {
            job.set_result(id.1, result);
        }
    }
}
