//! Translated and rendered pages: translation cache, clean + typeset pipeline, render-ahead.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use image::RgbImage;
use tracing::{debug, info, warn};

use super::scheduler::{PageId, RenderAhead};
use super::types::{
    CleanError, JobsError, MAX_RENDER_AHEAD, PageIntent, PageWait, RenderError, RenderWait,
    Rendered, Translated, TranslatedWait,
};
use super::{GateId, Inner, Jobs};
use crate::cache::BookKey;
use crate::engine::inpaint::{CleanSpec, Inpainter, clean_flat_bubbles, leftover_specs};
use crate::engine::{PageResult, Region, RegionRole, RegionStyle};
use crate::lrr::LrrSource;
use crate::render::fonts::{self, FontStatus, FontStore};
use crate::render::{
    ImageFormat, Part, RenderProfile, Typesetter, apply_patches, compose, region_parts,
    should_render,
};
use crate::translate::parts;
use crate::translate::prompt::{MAX_CONTEXT_CHARS, clamp_context};
use crate::translate::{Segment, TranslateError, TranslateRequest, lang};

/// How often the render-ahead task looks again while a reader's request is busy.
const AHEAD_POLL: Duration = Duration::from_millis(500);
/// Longest the render-ahead task waits for the OCR of one page.
const AHEAD_PAGE_WAIT: Duration = Duration::from_secs(2);
/// Longest the render-ahead task sleeps without a window to work on.
const AHEAD_IDLE: Duration = Duration::from_secs(30);
/// How often a request re-checks a font that is downloading.
const FONT_POLL: Duration = Duration::from_millis(250);

/// Counts a reader's clean/render request in flight; render-ahead steps aside while any runs.
pub(super) struct FocusGuard(Arc<Inner>);

impl FocusGuard {
    pub(super) fn new(inner: &Arc<Inner>) -> Self {
        inner.focus_requests.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(inner))
    }

    /// A guard when `intent` is the reader's own request.
    pub(super) fn for_intent(inner: &Arc<Inner>, intent: PageIntent) -> Option<Self> {
        (intent == PageIntent::Focus).then(|| Self::new(inner))
    }
}

impl Drop for FocusGuard {
    fn drop(&mut self) {
        self.0.focus_requests.fetch_sub(1, Ordering::AcqRel);
        self.0.render_wake.notify_one();
    }
}

/// One entry of [`Inner::gates`]; removed again when the last user lets go.
struct Gate {
    inner: Arc<Inner>,
    id: GateId,
    mutex: Arc<tokio::sync::Mutex<()>>,
}

impl Gate {
    async fn enter(&self) -> tokio::sync::MutexGuard<'_, ()> {
        self.mutex.lock().await
    }
}

impl Drop for Gate {
    fn drop(&mut self) {
        let mut gates = self.inner.gates.lock().expect("gates lock poisoned");
        // The map and this guard hold one reference each; more means someone else waits.
        if Arc::strong_count(&self.mutex) <= 2 {
            gates.remove(&self.id);
        }
    }
}

/// What a request needs to know about its job.
struct Snapshot {
    key: BookKey,
    source: LrrSource,
    url: String,
    profile: Option<Arc<RenderProfile>>,
}

/// Translated texts of one page.
pub(super) struct Texts {
    pub(super) map: BTreeMap<usize, String>,
    pub(super) partial: bool,
}

/// Outcome of [`Inner::translate_missing`].
pub(super) struct Fetched {
    pub(super) texts: Texts,
    /// New texts were fetched: the caller stores them.
    pub(super) fresh: bool,
}

pub(super) fn target_lang(
    profile: &RenderProfile,
    lang: Option<&str>,
) -> Result<String, RenderError> {
    let tgt = lang.unwrap_or(&profile.target_lang);
    if lang::is_supported_target(tgt) {
        Ok(tgt.to_owned())
    } else {
        Err(RenderError::BadLang(tgt.to_owned()))
    }
}

/// The regions to translate: those with text not already in `tgt`, and in bubbles only when
/// the profile says so.
#[cfg(test)]
fn segments(profile: &RenderProfile, page: &PageResult, tgt: &str) -> Vec<Segment> {
    segments_with_behavior(
        profile,
        page,
        tgt,
        &crate::render::RegionBehavior::default(),
        true,
    )
}

fn segments_with_behavior(
    profile: &RenderProfile,
    page: &PageResult,
    tgt: &str,
    behavior: &crate::render::RegionBehavior,
    skip_sfx: bool,
) -> Vec<Segment> {
    if page.error.is_some() {
        return Vec::new();
    }
    page.regions
        .iter()
        .filter(|r| behavior.policy_for(r.role, skip_sfx).translate)
        .filter(|r| !profile.skip_outside_bubbles || r.bubble.is_some())
        .filter(|r| !lang::is_already_target_lang(&r.text, tgt))
        .filter_map(|r| {
            let text = r.text.trim();
            if text.is_empty() {
                return None;
            }
            // A joined bubble goes out as its lobe texts with a marker between them.
            let text = if profile.split_parts && r.lobes.len() >= 2 {
                parts::join_parts(r.lobes.iter().map(|l| l.text.trim()))
            } else {
                text.to_owned()
            };
            Some(Segment { id: r.id, text })
        })
        .collect()
}

/// The texts a client gets: markers stripped, plus the per-lobe pieces of joined bubbles.
/// The cached map keeps the markers.
pub(super) fn client_texts(
    profile: &RenderProfile,
    page: &PageResult,
    texts: BTreeMap<usize, String>,
) -> (BTreeMap<usize, String>, BTreeMap<usize, Vec<Part>>) {
    let mut pieces = BTreeMap::new();
    for region in &page.regions {
        if let Some(text) = texts.get(&region.id)
            && let Some(p) = region_parts(region, text, profile.split_parts)
        {
            pieces.insert(region.id, p);
        }
    }
    let texts = texts
        .into_iter()
        .map(|(id, t)| (id, parts::strip_marker(&t)))
        .collect();
    (texts, pieces)
}

impl Inner {
    fn snapshot(&self, job_id: &str, index: usize) -> Result<Snapshot, JobsError> {
        let mut state = self.lock();
        let job = state.job_mut(job_id).ok_or(JobsError::JobNotFound)?;
        let url = job.urls.get(index).ok_or(JobsError::BadIndex)?.clone();
        Ok(Snapshot {
            key: job.key.clone(),
            source: job.source.clone(),
            url,
            profile: job.render.clone(),
        })
    }

    /// The text of the page before `index`, when it is finished.
    fn previous_text(&self, job_id: &str, index: usize) -> Option<String> {
        let prev = index.checked_sub(1)?;
        let mut state = self.lock();
        let job = state.job_mut(job_id)?;
        let page = job.results.get(prev)?.as_ref()?;
        if page.error.is_some() {
            return None;
        }
        let text = page
            .regions
            .iter()
            .map(|r| r.text.trim())
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        (!text.is_empty()).then_some(text)
    }

    fn gate(self: &Arc<Self>, page: PageId, key: String) -> Gate {
        let id = (page, key);
        let mutex = {
            let mut gates = self.gates.lock().expect("gates lock poisoned");
            Arc::clone(gates.entry(id.clone()).or_default())
        };
        Gate {
            inner: Arc::clone(self),
            id,
            mutex,
        }
    }

    /// The translated texts of a page: from the disk cache, plus a translator call for the
    /// regions that are missing.
    async fn translate_page(
        self: &Arc<Self>,
        job_id: &str,
        index: usize,
        key: &BookKey,
        profile: &Arc<RenderProfile>,
        page: &PageResult,
        tgt: &str,
    ) -> Result<Texts, TranslateError> {
        let tkey = profile.translation_key(self.engine.ocr_version(), tgt);
        let gate = self.gate((job_id.to_owned(), index), format!("t:{tkey}"));
        let _turn = gate.enter().await;
        let cache = Arc::clone(&self.cache);
        let (cache_key, read_key) = (key.clone(), tkey.clone());
        let cached = tokio::task::spawn_blocking(move || {
            cache.get_translation(&cache_key, index, &read_key)
        })
        .await
        .ok()
        .flatten()
        .unwrap_or_default();
        let context = || {
            self.previous_text(job_id, index)
                .map(|t| clamp_context(&t, MAX_CONTEXT_CHARS))
                .filter(|c| !c.is_empty())
        };
        let fetched = self
            .translate_missing(profile, page, tgt, context, cached)
            .await?;
        if fetched.fresh {
            let cache = Arc::clone(&self.cache);
            let (cache_key, stored) = (key.clone(), fetched.texts.map.clone());
            let stored_ok = tokio::task::spawn_blocking(move || {
                cache.put_translation(&cache_key, index, &tkey, &stored)
            })
            .await;
            if let Ok(Err(e)) = stored_ok {
                warn!(error = %e, "cannot cache translation");
            }
        }
        Ok(fetched.texts)
    }

    /// Translates the regions of `page` that `cached` has no text for. `context` is asked for
    /// only when a translator call is needed (and the profile uses context).
    pub(super) async fn translate_missing(
        &self,
        profile: &RenderProfile,
        page: &PageResult,
        tgt: &str,
        context: impl FnOnce() -> Option<String>,
        cached: BTreeMap<usize, String>,
    ) -> Result<Fetched, TranslateError> {
        let behavior = self
            .cfg
            .region_behavior
            .read()
            .expect("region_behavior lock poisoned")
            .clone();
        let skip_sfx = self.cfg.skip_sfx_inpaint.load(Ordering::Relaxed);
        let wanted = segments_with_behavior(profile, page, tgt, &behavior, skip_sfx);
        let missing: Vec<Segment> = wanted
            .iter()
            .filter(|s| !cached.contains_key(&s.id))
            .cloned()
            .collect();
        if missing.is_empty() {
            return Ok(Fetched {
                texts: Texts {
                    map: cached,
                    partial: false,
                },
                fresh: false,
            });
        }
        let context = if profile.use_context { context() } else { None };
        let _permit = self
            .translate_gate
            .acquire()
            .await
            .expect("translate gate is never closed");
        let outcome = profile
            .translator
            .translate(TranslateRequest {
                segments: &missing,
                src: &profile.source_lang,
                tgt,
                context: context.as_deref(),
                glossary: &profile.glossary,
            })
            .await;
        match outcome {
            Ok(fresh) => {
                let mut map = cached;
                map.extend(fresh);
                let partial = wanted.iter().any(|s| !map.contains_key(&s.id));
                Ok(Fetched {
                    texts: Texts { map, partial },
                    fresh: true,
                })
            }
            Err(e) if cached.is_empty() => Err(e),
            Err(e) => {
                warn!(error = %e, "translation failed, using the cached texts");
                Ok(Fetched {
                    texts: Texts {
                        map: cached,
                        partial: true,
                    },
                    fresh: false,
                })
            }
        }
    }

    /// Whether the script font of the target is ready; starts its download when it is not.
    ///
    /// `Ok(false)`: still downloading when `deadline` passed.
    pub(super) async fn font_ready(
        &self,
        name: &'static str,
        deadline: Instant,
    ) -> Result<bool, RenderError> {
        let Some(store): Option<&Arc<FontStore>> = self.fonts.as_ref() else {
            return Err(RenderError::FontUnavailable(name.to_owned()));
        };
        let mut started = false;
        loop {
            match store.status(name) {
                FontStatus::Ready => return Ok(true),
                FontStatus::Failed(reason) => {
                    // The next request retries the download.
                    if !started {
                        store.ensure(name);
                    }
                    debug!(font = name, %reason, "font download failed");
                    return Err(RenderError::FontUnavailable(name.to_owned()));
                }
                FontStatus::Missing => {
                    store.ensure(name);
                    started = true;
                }
                FontStatus::Downloading => started = true,
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Ok(false);
            }
            tokio::time::sleep(remaining.min(FONT_POLL)).await;
        }
    }

    /// The rendered image of a page; see [`Jobs::rendered`].
    pub(super) async fn render(
        self: &Arc<Self>,
        job_id: &str,
        index: usize,
        wait: Duration,
        intent: PageIntent,
        lang: Option<&str>,
        format: ImageFormat,
    ) -> Result<RenderWait, RenderError> {
        let inpainter = self.inpainter.clone().ok_or(RenderError::Unavailable)?;
        let snap = self.snapshot(job_id, index)?;
        let profile = snap.profile.clone().ok_or(RenderError::NoProfile)?;
        let tgt = target_lang(&profile, lang)?;
        if intent == PageIntent::Focus {
            self.schedule_render_ahead(job_id, index, lang, format);
        }
        let deadline = Instant::now() + wait;
        let page = match self.page(job_id, index, wait, intent).await? {
            PageWait::Ready(page) => page,
            PageWait::Pending { position } => return Ok(RenderWait::Pending { position }),
        };
        if page.error.is_none()
            && let Some(font) = fonts::script_font_for(&tgt)
            && !self.font_ready(font, deadline).await?
        {
            return Ok(RenderWait::Pending { position: 0 });
        }

        let tkey = profile.translation_key(self.engine.ocr_version(), &tgt);
        let dilate = self.cfg.inpaint_dilate.load(Ordering::Relaxed);
        let skip_sfx = self.cfg.skip_sfx_inpaint.load(Ordering::Relaxed);
        let flat_bubble_cleanup = self.cfg.flat_bubble_cleanup.load(Ordering::Relaxed);
        let rkey = profile.render_key(
            &tkey,
            dilate,
            format,
            self.typesetter.version(),
            &self.typesetter.tuning_key(),
            flat_bubble_cleanup,
            skip_sfx,
        );
        let cache_on = self.cfg.render_cache.load(Ordering::Relaxed);
        let ext = format.extension();
        let gate = self.gate((job_id.to_owned(), index), rkey.clone());
        let _turn = gate.enter().await;
        if cache_on {
            let cache = Arc::clone(&self.cache);
            let (key, read_key) = (snap.key.clone(), rkey.clone());
            let hit = tokio::task::spawn_blocking(move || {
                cache.get_rendered(&key, index, &read_key, ext)
            })
            .await
            .ok()
            .flatten();
            if let Some(bytes) = hit {
                return Ok(RenderWait::Ready(Rendered {
                    bytes: Arc::new(bytes),
                    content_type: format.content_type(),
                    key: rkey,
                }));
            }
        }
        let start = Instant::now();

        if page.error.is_some() {
            // A page that could not be read goes out as it is; not cached, so its key differs.
            let bytes = self
                .with_page_image(snap.source, &snap.url, move |img| {
                    Ok(format.encode(&img).map_err(|_| RenderError::Encode))
                })
                .await??;
            return Ok(RenderWait::Ready(Rendered {
                bytes: Arc::new(bytes),
                content_type: format.content_type(),
                key: format!("{rkey}e"),
            }));
        }

        let texts = self
            .translate_page(job_id, index, &snap.key, &profile, &page, &tgt)
            .await
            .map_err(RenderError::Translate)?
            .map;
        let typesetter = Arc::clone(&self.typesetter);
        let style = profile.style.clone();
        let split = profile.split_parts;
        let work_page = Arc::clone(&page);
        let work_lang = tgt.clone();
        let behavior = self
            .cfg
            .region_behavior
            .read()
            .expect("region_behavior lock poisoned")
            .clone();
        let bytes = self
            .with_page_image(snap.source, &snap.url, move |original| {
                Ok(render_image_with_behavior(
                    inpainter.as_ref(),
                    typesetter.as_ref(),
                    &original,
                    &work_page,
                    &texts,
                    &style,
                    &work_lang,
                    dilate,
                    skip_sfx,
                    flat_bubble_cleanup,
                    split,
                    format,
                    &behavior,
                ))
            })
            .await??;
        info!(
            page = index,
            ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
            bytes = bytes.len(),
            "page rendered"
        );
        let bytes = Arc::new(bytes);
        if cache_on {
            let cache = Arc::clone(&self.cache);
            let (key, stored, store_key) = (snap.key, Arc::clone(&bytes), rkey.clone());
            let stored = tokio::task::spawn_blocking(move || {
                let put = cache.put_rendered(&key, index, &store_key, ext, &stored);
                if cache.cap_check_due()
                    && let Err(e) = cache.enforce_cap()
                {
                    warn!(error = %e, "cache size check failed");
                }
                put
            })
            .await;
            if let Ok(Err(e)) = stored {
                warn!(error = %e, "cannot cache rendered page");
            }
        }
        Ok(RenderWait::Ready(Rendered {
            bytes,
            content_type: format.content_type(),
            key: rkey,
        }))
    }

    /// Records the pages after `index` that the render-ahead task should render.
    pub(super) fn schedule_render_ahead(
        &self,
        job_id: &str,
        index: usize,
        lang: Option<&str>,
        format: ImageFormat,
    ) {
        let ahead = self
            .cfg
            .render_ahead
            .load(Ordering::Relaxed)
            .min(MAX_RENDER_AHEAD);
        // Pre-rendered pages are only reachable through the disk cache.
        let on = ahead > 0 && self.cfg.render_cache.load(Ordering::Relaxed);
        {
            let mut state = self.lock();
            let Some(job) = state.job_mut(job_id) else {
                return;
            };
            let last = job.results.len().saturating_sub(1);
            let (from, to) = (index + 1, (index + ahead).min(last));
            job.render_ahead = (on && from <= to).then(|| RenderAhead {
                from,
                to,
                lang: lang.map(str::to_owned),
                format,
            });
        }
        self.render_wake.notify_one();
    }

    /// Background task: renders the windows of [`Inner::schedule_render_ahead`], one page at a
    /// time, only while no reader's request is waiting.
    pub(super) async fn render_ahead_loop(self: Arc<Self>) {
        loop {
            let woken = self.render_wake.notified();
            tokio::pin!(woken);
            woken.as_mut().enable();
            match self.next_ahead() {
                Ahead::Idle => {
                    let _ = tokio::time::timeout(AHEAD_IDLE, woken).await;
                }
                Ahead::Busy => {
                    let _ = tokio::time::timeout(AHEAD_POLL, woken).await;
                }
                Ahead::Page { job_id, window } => self.render_ahead_page(&job_id, window).await,
            }
        }
    }

    fn next_ahead(&self) -> Ahead {
        if self.cfg.render_ahead.load(Ordering::Relaxed) == 0
            || !self.cfg.render_cache.load(Ordering::Relaxed)
        {
            return Ahead::Idle;
        }
        let state = self.lock();
        let Some(job) = state
            .jobs
            .iter()
            .filter(|j| j.render_ahead.is_some())
            .max_by_key(|j| j.last_touch)
        else {
            return Ahead::Idle;
        };
        if self.focus_requests.load(Ordering::Acquire) > 0 || !state.explicit.is_empty() {
            return Ahead::Busy;
        }
        match &job.render_ahead {
            Some(window) => Ahead::Page {
                job_id: job.id.clone(),
                window: window.clone(),
            },
            None => Ahead::Idle,
        }
    }

    async fn render_ahead_page(self: &Arc<Self>, job_id: &str, window: RenderAhead) {
        let index = window.from;
        let outcome = self
            .render(
                job_id,
                index,
                AHEAD_PAGE_WAIT,
                PageIntent::Background,
                window.lang.as_deref(),
                window.format,
            )
            .await;
        let advance = match &outcome {
            Ok(RenderWait::Ready(_)) => true,
            Ok(RenderWait::Pending { .. }) => false,
            Err(e) => {
                warn!(page = index, error = %e, "render-ahead failed");
                true
            }
        };
        if !advance {
            tokio::time::sleep(AHEAD_POLL).await;
            return;
        }
        let mut state = self.lock();
        if let Some(job) = state.job_mut(job_id)
            && job.render_ahead.as_ref() == Some(&window)
        {
            job.render_ahead = (index < window.to).then(|| RenderAhead {
                from: index + 1,
                ..window
            });
        }
    }
}

/// What the render-ahead task does next.
enum Ahead {
    /// No window, or the feature is off.
    Idle,
    /// A reader's request is running: look again soon.
    Busy,
    Page {
        job_id: String,
        window: RenderAhead,
    },
}

/// Cleans `specs` on `page` with the inpainter and pastes the patches; returns the boxes
/// that were cleaned, by region id.
fn clean_pass(
    inpainter: &dyn Inpainter,
    page: &mut RgbImage,
    specs: &[CleanSpec],
    dilate: usize,
) -> Result<Vec<(usize, [i32; 4])>, CleanError> {
    if specs.is_empty() {
        return Ok(Vec::new());
    }
    let patches = inpainter.clean_specs(page, specs, dilate).map_err(|e| {
        warn!(error = %e, "inpainting failed");
        CleanError::Inference
    })?;
    apply_patches(page, &patches).map_err(|e| {
        warn!(error = %e, "cannot apply patches");
        CleanError::Inference
    })?;
    Ok(patches.iter().map(|p| (p.id, p.bbox)).collect())
}

/// A finished page and what is needed to cut per-region crops out of it.
pub(super) struct Composed {
    pub(super) page: crate::render::RenderedPage,
    /// Region id to the union of the boxes cleaned for it.
    pub(super) cleaned: BTreeMap<usize, [i32; 4]>,
}

/// Clean (every region with a mask, forced), leftover pass, typeset, encode.
#[cfg_attr(not(test), expect(dead_code, reason = "used by unit tests"))]
#[expect(clippy::too_many_arguments, reason = "one pure pipeline step")]
fn render_image(
    inpainter: &dyn Inpainter,
    typesetter: &dyn Typesetter,
    original: &RgbImage,
    page: &PageResult,
    texts: &BTreeMap<usize, String>,
    style: &crate::render::RenderStyle,
    lang: &str,
    dilate: usize,
    skip_sfx: bool,
    flat_bubble_cleanup: bool,
    split: bool,
    format: ImageFormat,
) -> Result<Vec<u8>, RenderError> {
    render_image_with_behavior(
        inpainter,
        typesetter,
        original,
        page,
        texts,
        style,
        lang,
        dilate,
        skip_sfx,
        flat_bubble_cleanup,
        split,
        format,
        &crate::render::RegionBehavior::default(),
    )
}

#[expect(clippy::too_many_arguments, reason = "one pure pipeline step")]
fn render_image_with_behavior(
    inpainter: &dyn Inpainter,
    typesetter: &dyn Typesetter,
    original: &RgbImage,
    page: &PageResult,
    texts: &BTreeMap<usize, String>,
    style: &crate::render::RenderStyle,
    lang: &str,
    dilate: usize,
    skip_sfx: bool,
    flat_bubble_cleanup: bool,
    split: bool,
    format: ImageFormat,
    behavior: &crate::render::RegionBehavior,
) -> Result<Vec<u8>, RenderError> {
    let composed = compose_page_with_behavior(
        inpainter,
        typesetter,
        original,
        page,
        texts,
        style,
        lang,
        dilate,
        skip_sfx,
        flat_bubble_cleanup,
        split,
        behavior,
    )?;
    composed.page.encode(format).map_err(|e| {
        warn!(error = %format!("{e:#}"), "encoding failed");
        RenderError::Encode
    })
}

/// Pads `bbox` by `dilate + 6` px (clamped to page bounds) so dilated halo/furigana
/// pixels near `bbox` edges are not clipped during paste-back.
fn padded_patch_box(bbox: [i32; 4], dilate: usize, w: u32, h: u32) -> [i32; 4] {
    let pad = dilate as i32 + 6;
    [
        (bbox[0] - pad).max(0),
        (bbox[1] - pad).max(0),
        (bbox[2] + pad).min(w as i32),
        (bbox[3] + pad).min(h as i32),
    ]
}

/// The clean and typeset steps of [`render_image`], before encoding.
#[cfg(test)]
#[expect(clippy::too_many_arguments, reason = "one pure pipeline step")]
pub(super) fn compose_page(
    inpainter: &dyn Inpainter,
    typesetter: &dyn Typesetter,
    original: &RgbImage,
    page: &PageResult,
    texts: &BTreeMap<usize, String>,
    style: &crate::render::RenderStyle,
    lang: &str,
    dilate: usize,
    skip_sfx: bool,
    flat_bubble_cleanup: bool,
    split: bool,
) -> Result<Composed, RenderError> {
    compose_page_with_behavior(
        inpainter,
        typesetter,
        original,
        page,
        texts,
        style,
        lang,
        dilate,
        skip_sfx,
        flat_bubble_cleanup,
        split,
        &crate::render::RegionBehavior::default(),
    )
}

/// The clean and typeset steps of [`render_image_with_behavior`], before encoding.
#[expect(clippy::too_many_arguments, reason = "one pure pipeline step")]
pub(super) fn compose_page_with_behavior(
    inpainter: &dyn Inpainter,
    typesetter: &dyn Typesetter,
    original: &RgbImage,
    page: &PageResult,
    texts: &BTreeMap<usize, String>,
    style: &crate::render::RenderStyle,
    lang: &str,
    dilate: usize,
    skip_sfx: bool,
    flat_bubble_cleanup: bool,
    split: bool,
    behavior: &crate::render::RegionBehavior,
) -> Result<Composed, RenderError> {
    let should_clean_region = |r: &Region| {
        let policy = behavior.policy_for(r.role, skip_sfx);
        if !policy.clean {
            // Preserve oval-bubble dialogue misclassified as Sfx when skip_sfx is true,
            // but never clean BrushSfx even if a bubble was traced around it.
            return skip_sfx
                && r.role == Some(RegionRole::Sfx)
                && r.bubble.is_some()
                && r.style != Some(RegionStyle::BrushSfx);
        }
        true
    };
    // A region with nothing to typeset (no translation, only symbols, already in target
    // language, or identical to source) keeps its original pixels.
    let regions: Vec<Region> = page
        .regions
        .iter()
        .filter(|r| {
            texts.get(&r.id).is_some_and(|t| should_render(r, t, lang)) && should_clean_region(r)
        })
        .cloned()
        .collect();
    let mut cleaned = original.clone();
    let mut boxes = if flat_bubble_cleanup {
        clean_flat_bubbles(&mut cleaned, &regions, dilate)
    } else {
        Vec::new()
    };
    let flat_ids: std::collections::HashSet<usize> = boxes.iter().map(|(id, _)| *id).collect();
    let lama_regions: Vec<Region> = regions
        .iter()
        .filter(|r| !flat_ids.contains(&r.id))
        .cloned()
        .collect();
    let specs: Vec<CleanSpec> = lama_regions
        .iter()
        .filter(|r| r.mask.is_some())
        .map(|r| CleanSpec {
            id: r.id,
            patch_box: padded_patch_box(r.bbox, dilate, original.width(), original.height()),
            mask_box: r.bbox,
            mask: r.mask.clone(),
            force: true,
        })
        .collect();
    boxes.extend(clean_pass(inpainter, &mut cleaned, &specs, dilate)?);
    let leftover = leftover_specs(&cleaned, &lama_regions);
    boxes.extend(clean_pass(inpainter, &mut cleaned, &leftover, dilate)?);
    let mut union: BTreeMap<usize, [i32; 4]> = BTreeMap::new();
    for (id, b) in boxes {
        union
            .entry(id)
            .and_modify(|u| {
                *u = [
                    u[0].min(b[0]),
                    u[1].min(b[1]),
                    u[2].max(b[2]),
                    u[3].max(b[3]),
                ];
            })
            .or_insert(b);
    }
    // Omit regions whose role disables typesetting or whose pixels were kept un-erased.
    let omit_ids: std::collections::HashSet<usize> = page
        .regions
        .iter()
        .filter(|r| {
            let policy = behavior.policy_for(r.role, skip_sfx);
            !policy.typeset || !should_clean_region(r)
        })
        .map(|r| r.id)
        .collect();
    let compose_texts: std::borrow::Cow<'_, BTreeMap<usize, String>> = if omit_ids.is_empty() {
        std::borrow::Cow::Borrowed(texts)
    } else {
        std::borrow::Cow::Owned(
            texts
                .iter()
                .filter(|(id, _)| !omit_ids.contains(id))
                .map(|(&id, t)| (id, t.clone()))
                .collect(),
        )
    };
    // A typesetter panic fails this page only (the locks it holds recover from poisoning).
    let composed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        compose(
            original,
            cleaned,
            page,
            compose_texts.as_ref(),
            style,
            lang,
            split,
            typesetter,
        )
    }));
    let rendered = match composed {
        Ok(result) => result.map_err(|e| {
            warn!(page = page.index, error = %format!("{e:#}"), "typesetting failed");
            RenderError::Encode
        })?,
        Err(panic) => {
            let msg = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or("unknown panic");
            warn!(page = page.index, panic = msg, "typesetting panicked");
            return Err(RenderError::Encode);
        }
    };
    Ok(Composed {
        page: rendered,
        cleaned: union,
    })
}

impl Jobs {
    /// The page as a finished image: cleaned, translated and typeset with the render
    /// profile of the job. Waits for the page's OCR like [`Jobs::page`]; the rest runs to
    /// the end (once, however many requests ask) and is cached on disk. `lang` replaces the
    /// profile's target language. A reader's request (`Focus`) also starts the render-ahead.
    ///
    /// # Errors
    /// [`RenderError`]: no inpainter, no profile, bad language, unusable font, failed
    /// download, translation or inference.
    pub async fn rendered(
        &self,
        job_id: &str,
        index: usize,
        wait: Duration,
        intent: PageIntent,
        lang: Option<&str>,
        format: ImageFormat,
    ) -> Result<RenderWait, RenderError> {
        let _focus = FocusGuard::for_intent(&self.inner, intent);
        self.inner
            .render(job_id, index, wait, intent, lang, format)
            .await
    }

    /// The translated texts of a page (translating when they are not cached yet).
    ///
    /// # Errors
    /// [`RenderError`]: no profile, bad language, unknown job or page, failed translation.
    pub async fn translated(
        &self,
        job_id: &str,
        index: usize,
        wait: Duration,
        intent: PageIntent,
        lang: Option<&str>,
    ) -> Result<TranslatedWait, RenderError> {
        let _focus = FocusGuard::for_intent(&self.inner, intent);
        let snap = self.inner.snapshot(job_id, index)?;
        let profile = snap.profile.clone().ok_or(RenderError::NoProfile)?;
        let tgt = target_lang(&profile, lang)?;
        let page = match self.inner.page(job_id, index, wait, intent).await? {
            PageWait::Ready(page) => page,
            PageWait::Pending { position } => return Ok(TranslatedWait::Pending { position }),
        };
        let texts = self
            .inner
            .translate_page(job_id, index, &snap.key, &profile, &page, &tgt)
            .await
            .map_err(RenderError::Translate)?;
        let (texts_out, parts_out) = client_texts(&profile, &page, texts.map);
        Ok(TranslatedWait::Ready(Translated {
            texts: texts_out,
            parts: parts_out,
            partial: texts.partial,
            lang: tgt,
            engine: profile.translator.kind().as_str(),
        }))
    }

    /// The translated texts already stored for a page; never calls a translator.
    pub async fn cached_translation(
        &self,
        job_id: &str,
        index: usize,
        lang: Option<&str>,
        page: &PageResult,
    ) -> Option<Translated> {
        let snap = self.inner.snapshot(job_id, index).ok()?;
        let profile = snap.profile?;
        let tgt = target_lang(&profile, lang).ok()?;
        let tkey = profile.translation_key(self.inner.engine.ocr_version(), &tgt);
        let cache = Arc::clone(&self.inner.cache);
        let texts =
            tokio::task::spawn_blocking(move || cache.get_translation(&snap.key, index, &tkey))
                .await
                .ok()
                .flatten()
                .filter(|t| !t.is_empty())?;
        let (texts, parts) = client_texts(&profile, page, texts);
        Some(Translated {
            texts,
            parts,
            partial: false,
            lang: tgt,
            engine: profile.translator.kind().as_str(),
        })
    }

    /// Pages rendered ahead of the reader (live setting, 0 = off).
    pub fn render_ahead(&self) -> usize {
        self.inner.cfg.render_ahead.load(Ordering::Relaxed)
    }

    /// The downloadable fonts, when the server has a store for them.
    pub fn font_store(&self) -> Option<&Arc<FontStore>> {
        self.inner.fonts.as_ref()
    }

    /// The HTTP client of the translators; settings builds profiles with it.
    pub fn translate_client(&self) -> &reqwest::Client {
        &self.inner.translate_client
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use image::Rgb;

    use super::*;
    use crate::engine::inpaint::Patch;
    use crate::engine::mask::Mask;
    use crate::render::{LayoutTypesetter, RenderStyle};

    /// Paints every spec box grey and records which regions it was asked to clean.
    #[derive(Default)]
    struct GreyInpainter(Mutex<Vec<usize>>);

    impl Inpainter for GreyInpainter {
        fn clean(
            &self,
            _page: &RgbImage,
            _regions: &[Region],
            _extra_dilate: usize,
        ) -> anyhow::Result<Vec<Patch>> {
            Ok(Vec::new())
        }

        fn clean_specs(
            &self,
            _page: &RgbImage,
            specs: &[CleanSpec],
            _extra_dilate: usize,
        ) -> anyhow::Result<Vec<Patch>> {
            use base64::Engine as _;
            use image::ImageEncoder;
            let mut patches = Vec::new();
            for s in specs {
                self.0.lock().unwrap().push(s.id);
                let [l, t, r, b] = s.patch_box;
                let grey = RgbImage::from_pixel((r - l) as u32, (b - t) as u32, Rgb([128; 3]));
                let mut png = Vec::new();
                image::codecs::png::PngEncoder::new(&mut png).write_image(
                    grey.as_raw(),
                    grey.width(),
                    grey.height(),
                    image::ExtendedColorType::Rgb8,
                )?;
                patches.push(Patch {
                    id: s.id,
                    bbox: s.patch_box,
                    png: base64::engine::general_purpose::STANDARD.encode(png),
                });
            }
            Ok(patches)
        }
    }

    fn region(id: usize, bbox: [i32; 4]) -> Region {
        Region {
            id,
            bbox,
            vertical: false,
            text: "原文".into(),
            conf: 1.0,
            lines: Vec::new(),
            mask: Some(Mask {
                w: 1,
                h: 1,
                png: String::new(),
            }),
            bubble: Some([bbox[0] - 10, bbox[1] - 10, bbox[2] + 10, bbox[3] + 10]),
            outline: None,
            contour: Vec::new(),
            room: None,
            lobes: Vec::new(),
            role: None,
            style: None,
            split: None,
            placement: None,
        }
    }

    #[test]
    fn regions_without_readable_text_keep_their_original_pixels() {
        let mut original = RgbImage::from_pixel(300, 200, Rgb([250, 250, 250]));
        for y in 100..140 {
            for x in 200..260 {
                original.put_pixel(x, y, Rgb([10, 10, 10]));
            }
        }
        let page = PageResult {
            index: 0,
            w: 300,
            h: 200,
            ocr_version: 1,
            tuning: None,
            ms: 0,
            regions: vec![
                region(1, [40, 40, 120, 90]),
                region(2, [200, 100, 260, 140]),
                region(3, [20, 150, 60, 190]),
            ],
            error: None,
        };
        // 1: text, 2: a heart only, 3: no translation at all
        let texts = BTreeMap::from([(1, "Hello".to_owned()), (2, "\u{2661}".to_owned())]);
        let inpainter = GreyInpainter::default();
        let bytes = render_image(
            &inpainter,
            &LayoutTypesetter::new(),
            &original,
            &page,
            &texts,
            &RenderStyle::default(),
            "en",
            4,
            true,
            false,
            true,
            ImageFormat::Png,
        )
        .unwrap();
        let cleaned = inpainter.0.lock().unwrap().clone();
        assert!(cleaned.contains(&1) && !cleaned.contains(&2) && !cleaned.contains(&3));
        let out = image::load_from_memory(&bytes).unwrap().into_rgb8();
        // region 2 is exactly as the original (the heart stays), region 1 was cleaned
        for y in 100..140 {
            for x in 200..260 {
                assert_eq!(out.get_pixel(x, y), original.get_pixel(x, y));
            }
        }
        assert_ne!(out.get_pixel(45, 45), original.get_pixel(45, 45));
    }

    #[test]
    fn patch_box_is_padded_by_dilate_plus_halo_and_clamped() {
        assert_eq!(
            padded_patch_box([95, 1143, 190, 1316], 2, 960, 1365),
            [87, 1135, 198, 1324]
        );
        assert_eq!(
            padded_patch_box([3, 4, 958, 1362], 3, 960, 1365),
            [0, 0, 960, 1365]
        );
    }

    #[test]
    fn segments_skips_regions_already_in_target_lang() {
        use crate::render::{RenderStyle, TranslatorSource};
        use crate::translate::{BackendKind, Translator, TranslatorSpec};

        let profile = RenderProfile {
            source_lang: "auto".into(),
            target_lang: "en".into(),
            translator: Arc::new(Translator::new(
                TranslatorSpec::new(BackendKind::GoogleWeb),
                reqwest::Client::new(),
            )),
            translator_source: TranslatorSource::Server,
            style: RenderStyle::default(),
            glossary: Vec::new(),
            use_context: false,
            skip_outside_bubbles: false,
            split_parts: false,
        };
        let mut r1 = region(1, [10, 10, 50, 50]);
        r1.text = "OK".into();
        let mut r2 = region(2, [60, 10, 100, 50]);
        r2.text = "STOP!".into();
        let mut r3 = region(3, [110, 10, 150, 50]);
        r3.text = "はい".into();
        let mut r4 = region(4, [160, 10, 200, 50]);
        r4.text = "Aさん".into();
        let mut r5 = region(5, [210, 10, 250, 50]);
        r5.text = "123".into();
        let page = PageResult {
            index: 0,
            w: 300,
            h: 200,
            ocr_version: 1,
            tuning: None,
            ms: 0,
            regions: vec![r1, r2, r3, r4, r5],
            error: None,
        };

        let en_ids: Vec<usize> = segments(&profile, &page, "en")
            .into_iter()
            .map(|s| s.id)
            .collect();
        assert_eq!(en_ids, vec![3, 4, 5]);

        let ja_ids: Vec<usize> = segments(&profile, &page, "ja")
            .into_iter()
            .map(|s| s.id)
            .collect();
        assert_eq!(ja_ids, vec![1, 2, 4, 5]);
    }

    #[test]
    fn compose_page_skips_already_target_lang_and_identical_translations() {
        let mut original = RgbImage::from_pixel(300, 200, Rgb([250, 250, 250]));
        for y in 100..140 {
            for x in 200..260 {
                original.put_pixel(x, y, Rgb([10, 10, 10]));
            }
        }
        let mut r1 = region(1, [40, 40, 120, 90]);
        r1.text = "はい".into();
        let mut r2 = region(2, [200, 100, 260, 140]);
        r2.text = "OK".into();
        let mut r3 = region(3, [20, 150, 60, 190]);
        r3.text = "STOP".into();
        let page = PageResult {
            index: 0,
            w: 300,
            h: 200,
            ocr_version: 1,
            tuning: None,
            ms: 0,
            regions: vec![r1, r2, r3],
            error: None,
        };
        // r1: translated; r2: omitted (skipped before translation); r3: identical after trim/case.
        let texts = BTreeMap::from([(1, "Yes".to_owned()), (3, " stop ".to_owned())]);
        let inpainter = GreyInpainter::default();
        let composed = compose_page(
            &inpainter,
            &LayoutTypesetter::new(),
            &original,
            &page,
            &texts,
            &RenderStyle::default(),
            "en",
            4,
            true,
            false,
            true,
        )
        .unwrap();
        let cleaned = inpainter.0.lock().unwrap().clone();
        assert_eq!(cleaned, vec![1]);
        assert!(composed.cleaned.contains_key(&1));
        assert!(!composed.cleaned.contains_key(&2));
        assert!(!composed.cleaned.contains_key(&3));
        assert_eq!(composed.page.1.len(), 1);
        assert_eq!(composed.page.1[0].id, 1);
        for y in 100..140 {
            for x in 200..260 {
                assert_eq!(composed.page.0.get_pixel(x, y), original.get_pixel(x, y));
            }
        }
    }

    #[test]
    fn compose_page_skips_rendering_sfx_when_skip_sfx_is_true() {
        let mut original = RgbImage::from_pixel(200, 200, Rgb([20, 20, 20]));
        for y in 40..100 {
            for x in 40..120 {
                original.put_pixel(x, y, Rgb([220, 220, 220]));
            }
        }
        let mut sfx = region(1, [40, 40, 120, 100]);
        sfx.text = "ドキッ".into();
        sfx.role = Some(RegionRole::Sfx);
        sfx.bubble = None;
        let page = PageResult {
            index: 0,
            w: 200,
            h: 200,
            ocr_version: 1,
            tuning: None,
            ms: 0,
            regions: vec![sfx],
            error: None,
        };
        let texts = BTreeMap::from([(1, "Thump!".to_owned())]);
        let inpainter = GreyInpainter::default();
        let composed = compose_page(
            &inpainter,
            &LayoutTypesetter::new(),
            &original,
            &page,
            &texts,
            &RenderStyle::default(),
            "en",
            4,
            true,
            true,
            true,
        )
        .unwrap();
        assert!(inpainter.0.lock().unwrap().is_empty());
        assert!(composed.page.1.is_empty());
        assert_eq!(composed.page.0.as_raw(), original.as_raw());
    }

    #[test]
    fn compose_page_flat_cleans_light_bubble_without_calling_inpainter() {
        use base64::Engine as _;
        use image::ImageEncoder as _;
        use image::codecs::png::PngEncoder;

        let mut original = RgbImage::from_pixel(200, 120, Rgb([250, 250, 250]));
        let mut mask_img = image::GrayImage::new(40, 40);
        for y in 15..25 {
            for x in 15..25 {
                mask_img.put_pixel(x, y, image::Luma([255]));
                original.put_pixel(20 + x, 20 + y, Rgb([10, 10, 10]));
            }
        }
        let mut png = Vec::new();
        PngEncoder::new(&mut png)
            .write_image(mask_img.as_raw(), 40, 40, image::ExtendedColorType::L8)
            .unwrap();
        let mut r1 = region(1, [20, 20, 60, 60]);
        r1.mask = Some(crate::engine::mask::Mask {
            w: 40,
            h: 40,
            png: base64::engine::general_purpose::STANDARD.encode(png),
        });
        let page = PageResult {
            index: 0,
            w: 200,
            h: 120,
            ocr_version: 1,
            tuning: None,
            ms: 0,
            regions: vec![r1],
            error: None,
        };
        let texts = BTreeMap::from([(1, "Hi".to_owned())]);
        let inpainter = GreyInpainter::default();
        let composed = compose_page(
            &inpainter,
            &LayoutTypesetter::new(),
            &original,
            &page,
            &texts,
            &RenderStyle::default(),
            "en",
            4,
            true,
            true,
            true,
        )
        .unwrap();
        assert!(inpainter.0.lock().unwrap().is_empty());
        assert!(composed.cleaned.contains_key(&1));
    }
}
