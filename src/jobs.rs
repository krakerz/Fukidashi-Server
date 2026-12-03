//! Book jobs: page queue, one inference worker, result bookkeeping.
//!
//! Priority of the next page to read: explicit page requests (newest first, one per
//! book: a newer request or focus of a book demotes its older ones to read-ahead),
//! then the most recently touched book in focus order, then other books (most recent
//! first). A prefetch stage downloads the pages at the head of that order while the
//! worker is busy.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use tokio::sync::Notify;
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};

use crate::cache::{BookKey, Cache};
use crate::engine::{PageRecognizer, PageResult};
use crate::lrr::{ApiKey, LrrError, LrrSource};

/// Longest the driver sleeps without being woken (idle expiry runs on wake-ups).
const DRIVER_TICK: Duration = Duration::from_secs(30);

/// Tunables of the job scheduler.
#[derive(Debug, Clone)]
pub struct JobsConfig {
    /// Pages downloaded ahead of the one being read.
    pub fetch_concurrency: usize,
    /// A job nobody touched for this long is dropped.
    pub idle: Duration,
    /// Live jobs; the least recently touched one is evicted beyond this.
    pub max_jobs: usize,
}

impl Default for JobsConfig {
    fn default() -> Self {
        Self {
            fetch_concurrency: 3,
            idle: Duration::from_secs(30 * 60),
            max_jobs: 4,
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

struct Job {
    id: String,
    key: BookKey,
    source: LrrSource,
    urls: Vec<String>,
    results: Vec<Option<Arc<PageResult>>>,
    seq: u64,
    /// `(seq, index)` of finished pages, one entry per index.
    finished: Vec<(u64, usize)>,
    focus: usize,
    last_touch: Instant,
}

impl Job {
    fn done(&self) -> usize {
        self.results.iter().flatten().count()
    }

    fn touch(&mut self, focus: Option<usize>) {
        self.last_touch = Instant::now();
        if let Some(f) = focus {
            self.focus = f;
        }
    }

    fn set_result(&mut self, index: usize, result: Arc<PageResult>) {
        self.seq += 1;
        self.finished.retain(|e| e.1 != index);
        self.finished.push((self.seq, index));
        self.results[index] = Some(result);
    }
}

enum Fetched {
    Fetching,
    Ready(Vec<u8>),
    Failed(&'static str),
}

type PageId = (String, usize);

#[derive(Default)]
struct State {
    jobs: Vec<Job>,
    /// Explicit page requests, front = newest, at most one per job.
    explicit: VecDeque<PageId>,
    fetched: HashMap<PageId, Fetched>,
    inferring: Option<PageId>,
}

impl State {
    fn job_mut(&mut self, id: &str) -> Option<&mut Job> {
        self.jobs.iter_mut().find(|j| j.id == id)
    }

    /// A reader asked for `index` of job `job_id` (or moved its focus there):
    /// that page goes to the front and the job's older explicit requests drop back
    /// to normal read-ahead, now centred on `index`. Returns false for an unknown job.
    fn request_page(&mut self, job_id: &str, index: usize) -> bool {
        let Some(job) = self.job_mut(job_id) else {
            return false;
        };
        job.touch(Some(index));
        let pending = job.results.get(index).is_some_and(Option::is_none);
        self.explicit.retain(|p| p.0 != job_id);
        if pending {
            self.explicit.push_front((job_id.to_owned(), index));
        }
        true
    }

    fn remove_job(&mut self, id: &str) {
        self.jobs.retain(|j| j.id != id);
        self.explicit.retain(|p| p.0 != id);
        self.fetched.retain(|p, _| p.0 != id);
    }

    /// Pages to read next, in priority order, at most `limit`.
    fn upcoming(&self, limit: usize) -> Vec<PageId> {
        let mut out: Vec<PageId> = Vec::new();
        let mut seen: HashSet<PageId> = HashSet::new();
        for id in &self.explicit {
            let pending = self
                .jobs
                .iter()
                .find(|j| j.id == id.0)
                .is_some_and(|j| j.results.get(id.1).is_some_and(Option::is_none));
            if pending && seen.insert(id.clone()) {
                out.push(id.clone());
            }
        }
        let mut order: Vec<&Job> = self.jobs.iter().collect();
        order.sort_by_key(|j| std::cmp::Reverse(j.last_touch));
        for job in order {
            for index in focus_order(job.focus, job.results.len()) {
                if job.results[index].is_none() {
                    let id = (job.id.clone(), index);
                    if seen.insert(id.clone()) {
                        out.push(id);
                    }
                }
            }
        }
        out.truncate(limit);
        out
    }
}

/// Page order around a focus page: the focus, then two ahead per one back.
pub fn focus_order(focus: usize, total: usize) -> Vec<usize> {
    if total == 0 {
        return Vec::new();
    }
    let focus = focus.min(total - 1);
    let mut out = vec![focus];
    let (mut ahead, mut back) = (focus + 1, focus);
    while ahead < total || back > 0 {
        for _ in 0..2 {
            if ahead < total {
                out.push(ahead);
                ahead += 1;
            }
        }
        if back > 0 {
            back -= 1;
            out.push(back);
        }
    }
    out
}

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

struct Inner {
    engine: Arc<dyn PageRecognizer>,
    cache: Arc<Cache>,
    cfg: JobsConfig,
    client: reqwest::Client,
    state: Mutex<State>,
    /// Wakes the driver.
    wake: Notify,
    /// Wakes request handlers waiting for a page.
    progress: Notify,
}

/// Owns the scheduler task; dropping it stops the worker.
pub struct Jobs {
    inner: Arc<Inner>,
    driver: JoinHandle<()>,
}

impl Drop for Jobs {
    fn drop(&mut self) {
        self.driver.abort();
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
        let inner = Arc::new(Inner {
            engine,
            cache,
            cfg,
            client,
            state: Mutex::new(State::default()),
            wake: Notify::new(),
            progress: Notify::new(),
        });
        let driver = tokio::spawn(Arc::clone(&inner).drive());
        Self { inner, driver }
    }

    pub fn ocr_version(&self) -> u32 {
        self.inner.engine.ocr_version()
    }

    pub fn device(&self) -> &str {
        self.inner.engine.device()
    }

    /// Pages still waiting to be read, over all jobs.
    pub fn queue(&self) -> usize {
        let state = self.inner.lock();
        state.jobs.iter().map(|j| j.results.len() - j.done()).sum()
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
    ) -> Result<BookInfo, LrrError> {
        let key = BookKey::new(base, archive_id);
        if let Some(info) = self.inner.refocus(&key, page, api_key.clone()) {
            return Ok(info);
        }
        let source = LrrSource::new(base.to_owned(), api_key.clone(), self.inner.client.clone());
        let urls = source.page_urls(archive_id).await?;
        // Another request may have opened the same book meanwhile.
        if let Some(info) = self.inner.refocus(&key, page, api_key) {
            return Ok(info);
        }
        match self.inner.cache.sync_page_list(&key, &urls) {
            Ok(true) => info!(book = key.as_str(), "page list changed, cache dropped"),
            Ok(false) => {}
            Err(e) => warn!(error = %e, "cannot write page list"),
        }
        let mut results: Vec<Option<Arc<PageResult>>> = Vec::with_capacity(urls.len());
        let (mut seq, mut finished) = (0, Vec::new());
        for index in 0..urls.len() {
            let cached = self.inner.cache.get_page(&key, index).map(Arc::new);
            if cached.is_some() {
                seq += 1;
                finished.push((seq, index));
            }
            results.push(cached);
        }
        let job = Job {
            id: key.as_str()[..16].to_owned(),
            key,
            source,
            results,
            urls,
            seq,
            finished,
            focus: page,
            last_touch: Instant::now(),
        };
        let info = BookInfo {
            job_id: job.id.clone(),
            pages: job.results.len(),
            done: job.done(),
        };
        {
            let mut state = self.inner.lock();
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
        let deadline = Instant::now() + wait;
        let mut first = true;
        let mut waiter = WaiterGuard::new(&self.inner, job_id, index);
        if intent == PageIntent::Prefetch {
            waiter.disarm();
        }
        loop {
            let notified = self.inner.progress.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let mut state = self.inner.lock();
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
                    }
                    self.inner.wake.notify_one();
                } else {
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
        let sha = hex::encode(Sha256::digest(&bytes));
        if let Some(hit) = self.inner.cache.get_image(&sha) {
            return Ok(hit);
        }
        let engine = Arc::clone(&self.inner.engine);
        let result = tokio::task::spawn_blocking(move || read_page(engine.as_ref(), &bytes, 0))
            .await
            .map_err(|_| ImageError::Inference)??;
        if let Err(e) = self.inner.cache.put_image(&sha, &result) {
            warn!(error = %e, "cannot cache upload result");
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

/// Decodes and reads one page, timing the whole thing.
fn read_page(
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
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("jobs state lock poisoned")
    }

    /// An open job of `key`: re-focus it, retry its failed pages.
    fn refocus(&self, key: &BookKey, page: usize, api_key: Option<ApiKey>) -> Option<BookInfo> {
        let mut state = self.lock();
        let job_id = state.jobs.iter().find(|j| j.key == *key)?.id.clone();
        // A new focus supersedes the explicit requests of earlier ones.
        state.request_page(&job_id, page);
        let job = state.job_mut(&job_id)?;
        if let Some(k) = api_key {
            job.source.set_api_key(k);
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
        let info = BookInfo {
            job_id: job.id.clone(),
            pages: job.results.len(),
            done: job.done(),
        };
        drop(state);
        self.wake.notify_one();
        Some(info)
    }

    /// The scheduler: prefetch the head of the queue, read pages one at a time.
    async fn drive(self: Arc<Self>) {
        loop {
            let woken = self.wake.notified();
            tokio::pin!(woken);
            woken.as_mut().enable();
            let (to_fetch, next) = self.plan();
            for task in to_fetch {
                tokio::spawn(Arc::clone(&self).fetch(task));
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
        let index = id.1;
        let outcome =
            tokio::task::spawn_blocking(move || read_page(engine.as_ref(), &bytes, index)).await;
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
            if let Err(e) = self.cache.put_page(&key, &result) {
                warn!(error = %e, "cannot cache page");
            }
            if self.cache.cap_check_due() {
                let cache = Arc::clone(&self.cache);
                tokio::task::spawn_blocking(move || {
                    if let Err(e) = cache.enforce_cap() {
                        warn!(error = %e, "cache size check failed");
                    }
                });
            }
        }
        {
            let mut state = self.lock();
            state.inferring = None;
            Self::store_locked(&mut state, &id, Arc::new(result));
        }
        self.progress.notify_waiters();
    }

    /// Records a finished page if its job is still alive.
    fn store_locked(state: &mut State, id: &PageId, result: Arc<PageResult>) {
        state.explicit.retain(|p| p != id);
        if let Some(job) = state.job_mut(&id.0) {
            job.set_result(id.1, result);
        }
    }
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
        }
    }

    #[test]
    fn newest_request_goes_first_and_older_ones_drop_back() {
        let mut state = State::default();
        state.jobs.push(test_job("book", 100));
        for page in 52..=58 {
            assert!(state.request_page("book", page));
        }
        assert_eq!(state.upcoming(1), vec![("book".to_owned(), 58)]);
        assert!(state.request_page("book", 59));
        let got: Vec<usize> = state.upcoming(8).iter().map(|p| p.1).collect();
        // Read-ahead around 59, forward-biased; 52..58 only as ordinary back pages.
        assert_eq!(got, vec![59, 60, 61, 58, 62, 63, 57, 64]);
        assert_eq!(state.explicit.len(), 1);
    }

    #[test]
    fn prefetch_keeps_the_focused_page_first() {
        let mut state = State::default();
        state.jobs.push(test_job("book", 100));
        state.request_page("book", 30);
        // What `Jobs::page` does for `PageIntent::Prefetch`: touch only.
        state.job_mut("book").expect("job").touch(None);
        let got: Vec<usize> = state.upcoming(4).iter().map(|p| p.1).collect();
        assert_eq!(got, vec![30, 31, 32, 29]);
    }

    #[test]
    fn newer_request_of_one_book_leaves_other_books_requests() {
        let mut state = State::default();
        state.jobs.push(test_job("a", 10));
        state.jobs.push(test_job("b", 10));
        state.request_page("a", 3);
        state.request_page("b", 5);
        state.request_page("a", 7);
        let got = state.upcoming(2);
        assert_eq!(got, vec![("a".to_owned(), 7), ("b".to_owned(), 5)]);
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

    #[test]
    fn focus_order_goes_two_ahead_one_back() {
        assert_eq!(focus_order(0, 6), vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(focus_order(5, 10), vec![5, 6, 7, 4, 8, 9, 3, 2, 1, 0]);
        assert_eq!(focus_order(9, 10), vec![9, 8, 7, 6, 5, 4, 3, 2, 1, 0]);
        assert_eq!(focus_order(20, 3), vec![2, 1, 0]);
        assert!(focus_order(0, 0).is_empty());
    }

    #[test]
    fn focus_order_covers_every_page_once() {
        for total in 1..20 {
            for focus in 0..total {
                let mut order = focus_order(focus, total);
                assert_eq!(order[0], focus);
                order.sort_unstable();
                assert_eq!(order, (0..total).collect::<Vec<_>>(), "{focus}/{total}");
            }
        }
    }
}
