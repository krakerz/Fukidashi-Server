//! Translated uploads: the whole pipeline (OCR, translate, clean, render) for one image
//! that has no LANraragi book behind it.
//!
//! An upload is identified by its image id, a hash over the bytes and every setting that
//! changes the answer. The profile (which may hold a client's API key) is kept in memory
//! only, next to the memoised results; the bytes, texts and images live in the disk cache.
//! The work runs in a background task, so a request that stops waiting does not cancel it.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use tracing::{debug, info, warn};

use super::render::{FocusGuard, client_texts, compose_page_with_behavior, target_lang};
use super::types::{
    CleanError, ImageOutput, ImageParts, ImageRenderWait, ImageRequest, ImageWait, RenderError,
    Rendered,
};
use super::{Inner, Jobs};
use crate::engine::PageResult;
use crate::engine::inpaint::Patch;
use crate::render::fonts;
use crate::render::{ImageFormat, RenderProfile, region_crops};
use crate::translate::prompt::{MAX_CONTEXT_CHARS, clamp_context};

/// Live uploads kept in memory; the least recently used one is forgotten beyond this.
const MAX_IMAGES: usize = 64;
/// A request always gives the work this long, so a cached answer is returned at `wait=0`.
const MIN_WAIT: Duration = Duration::from_millis(100);

/// Results already computed for an upload (the entry's mutex is also its in-flight gate).
#[derive(Default)]
struct Memo {
    page: Option<Arc<PageResult>>,
    /// Only complete translations are kept.
    texts: Option<BTreeMap<usize, String>>,
    patches: Option<Vec<Patch>>,
    render: Option<MemoRender>,
}

struct MemoRender {
    rkey: String,
    image: Rendered,
    crops: Arc<Vec<Patch>>,
}

/// One upload known to the server.
pub(super) struct ImageEntry {
    id: String,
    /// Sha256 of the bytes: the cache directory of the upload.
    sha: String,
    /// Texts are cached per (bytes, translation settings, context), not per style.
    text_key: String,
    tgt: String,
    context: Option<String>,
    profile: Mutex<Arc<RenderProfile>>,
    memo: tokio::sync::Mutex<Memo>,
}

impl ImageEntry {
    fn profile(&self) -> Arc<RenderProfile> {
        Arc::clone(&self.profile.lock().expect("profile lock poisoned"))
    }
}

/// Uploads by image id, least recently used first out.
#[derive(Default)]
pub(super) struct ImageRegistry {
    map: HashMap<String, (Arc<ImageEntry>, Instant)>,
}

impl ImageRegistry {
    fn get(&mut self, id: &str) -> Option<Arc<ImageEntry>> {
        let (entry, touched) = self.map.get_mut(id)?;
        *touched = Instant::now();
        Some(Arc::clone(entry))
    }

    fn remove(&mut self, id: &str) {
        self.map.remove(id);
    }

    /// The entry for `id`, created from `make` when unknown; `profile` replaces the stored
    /// one (the latest request wins, like re-opening a book).
    fn get_or_insert(
        &mut self,
        id: &str,
        profile: &Arc<RenderProfile>,
        make: impl FnOnce() -> ImageEntry,
    ) -> Arc<ImageEntry> {
        if let Some(entry) = self.get(id) {
            *entry.profile.lock().expect("profile lock poisoned") = Arc::clone(profile);
            return entry;
        }
        let entry = Arc::new(make());
        self.map
            .insert(id.to_owned(), (Arc::clone(&entry), Instant::now()));
        while self.map.len() > MAX_IMAGES {
            let oldest = self
                .map
                .iter()
                .min_by_key(|(_, (_, t))| *t)
                .map(|(k, _)| k.clone());
            match oldest {
                Some(k) => self.map.remove(&k),
                None => break,
            };
        }
        entry
    }
}

/// What a run has to produce besides the page and its texts.
#[derive(Clone, Copy)]
struct Want {
    clean: bool,
    crops: bool,
    /// The full rendered image in this format.
    image: Option<ImageFormat>,
    force: bool,
}

/// The finished work of a run.
struct Done {
    page: Arc<PageResult>,
    texts: BTreeMap<usize, String>,
    partial: bool,
    patches: Option<Vec<Patch>>,
    crops: Option<Arc<Vec<Patch>>>,
    image: Option<Rendered>,
}

/// Hash of length-prefixed parts.
fn hash_parts(parts: &[&[u8]]) -> String {
    let mut hash = Sha256::new();
    for p in parts {
        hash.update((p.len() as u64).to_le_bytes());
        hash.update(p);
    }
    hex::encode(hash.finalize())
}

/// The keys of an upload: the sha of its bytes (its cache directory), the key of its
/// texts (translation settings and context, no style) and its id (all of those plus the
/// style).
fn upload_keys(
    bytes: &[u8],
    profile: &RenderProfile,
    ocr_version: u32,
    context: Option<&str>,
) -> (String, String, String) {
    let sha = hex::encode(Sha256::digest(bytes));
    let translation = profile.translation_key(ocr_version, &profile.target_lang);
    let text_key = hash_parts(&[
        translation.as_bytes(),
        context.unwrap_or_default().as_bytes(),
    ]);
    let id = hash_parts(&[
        sha.as_bytes(),
        text_key.as_bytes(),
        profile.style.cache_key().as_bytes(),
    ]);
    (sha, text_key, id)
}

impl Inner {
    /// The bytes of an upload: the ones in hand, else from the disk cache.
    async fn upload_bytes(
        &self,
        id: &str,
        held: &mut Option<Arc<Vec<u8>>>,
    ) -> Result<Arc<Vec<u8>>, RenderError> {
        if let Some(bytes) = held {
            return Ok(Arc::clone(bytes));
        }
        let (cache, key) = (Arc::clone(&self.cache), id.to_owned());
        let bytes = tokio::task::spawn_blocking(move || cache.get_upload(&key))
            .await
            .ok()
            .flatten()
            .ok_or(RenderError::ImageNotFound)?;
        let bytes = Arc::new(bytes);
        *held = Some(Arc::clone(&bytes));
        Ok(bytes)
    }

    /// OCR of an upload; a cached result is served while OCR is paused.
    async fn read_upload(&self, bytes: &Arc<Vec<u8>>) -> Result<Arc<PageResult>, RenderError> {
        let sha = hex::encode(Sha256::digest(bytes.as_slice()));
        let cache = Arc::clone(&self.cache);
        let cached = tokio::task::spawn_blocking(move || cache.get_image(&sha))
            .await
            .ok()
            .flatten();
        if let Some(page) = cached {
            return Ok(Arc::new(page));
        }
        if self.paused.load(Ordering::Relaxed) {
            return Err(RenderError::Paused);
        }
        Ok(Arc::new(self.recognize_image(Arc::clone(bytes)).await?))
    }

    /// Forgets an upload that turned out not to be an image.
    fn drop_upload(&self, id: &str) {
        self.images.lock().expect("images lock poisoned").remove(id);
        let (cache, key) = (Arc::clone(&self.cache), id.to_owned());
        drop(tokio::task::spawn_blocking(move || {
            cache.remove_upload(&key)
        }));
    }

    /// Runs the pipeline for an upload in the background and waits `wait` for it; `None`
    /// when it is still running (or a font is still downloading).
    async fn await_image(
        self: &Arc<Self>,
        entry: Arc<ImageEntry>,
        given: Option<Arc<Vec<u8>>>,
        want: Want,
        wait: Duration,
    ) -> Result<Option<Done>, RenderError> {
        let deadline = Instant::now() + wait;
        let task = tokio::spawn(Arc::clone(self).run_image(entry, given, want, deadline));
        match tokio::time::timeout(wait.max(MIN_WAIT), task).await {
            Ok(joined) => joined.map_err(|_| RenderError::Encode)?,
            Err(_) => Ok(None),
        }
    }

    async fn run_image(
        self: Arc<Self>,
        entry: Arc<ImageEntry>,
        given: Option<Arc<Vec<u8>>>,
        want: Want,
        deadline: Instant,
    ) -> Result<Option<Done>, RenderError> {
        let _focus = FocusGuard::new(&self);
        let renders = want.crops || want.image.is_some();
        let inpainter = self.inpainter.clone();
        if renders && inpainter.is_none() {
            return Err(RenderError::Unavailable);
        }
        let profile = entry.profile();
        let mut memo = entry.memo.lock().await;
        if want.force {
            memo.texts = None;
            memo.patches = None;
            memo.render = None;
        }
        let mut held = given;

        let page = match &memo.page {
            Some(page) => Arc::clone(page),
            None => {
                let bytes = self.upload_bytes(&entry.sha, &mut held).await?;
                let page = match self.read_upload(&bytes).await {
                    Ok(page) => page,
                    Err(e @ RenderError::Image(super::types::ImageError::Unsupported)) => {
                        self.drop_upload(&entry.sha);
                        return Err(e);
                    }
                    Err(e) => return Err(e),
                };
                memo.page = Some(Arc::clone(&page));
                page
            }
        };

        let (texts, partial) = match &memo.texts {
            Some(texts) => (texts.clone(), false),
            None => {
                let cached = if want.force {
                    BTreeMap::new()
                } else {
                    let (cache, id, key) = (
                        Arc::clone(&self.cache),
                        entry.sha.clone(),
                        entry.text_key.clone(),
                    );
                    tokio::task::spawn_blocking(move || cache.get_upload_translation(&id, &key))
                        .await
                        .ok()
                        .flatten()
                        .unwrap_or_default()
                };
                let context = entry.context.clone();
                let fetched = self
                    .translate_missing(&profile, &page, &entry.tgt, move || context, cached)
                    .await
                    .map_err(RenderError::Translate)?;
                if fetched.fresh {
                    let (cache, id, key) = (
                        Arc::clone(&self.cache),
                        entry.sha.clone(),
                        entry.text_key.clone(),
                    );
                    let stored = fetched.texts.map.clone();
                    let put = tokio::task::spawn_blocking(move || {
                        cache.put_upload_translation(&id, &key, &stored)
                    })
                    .await;
                    if let Ok(Err(e)) = put {
                        warn!(error = %e, "cannot cache translation");
                    }
                }
                if !fetched.texts.partial {
                    memo.texts = Some(fetched.texts.map.clone());
                }
                (fetched.texts.map, fetched.texts.partial)
            }
        };

        let dilate = self.cfg.inpaint_dilate.load(Ordering::Relaxed);
        let skip_sfx = self.cfg.skip_sfx_inpaint.load(Ordering::Relaxed);
        let patches = match inpainter.as_ref().filter(|_| want.clean) {
            None => None,
            Some(inpainter) => {
                if memo.patches.is_none() {
                    let patches = self
                        .upload_patches(
                            &entry.sha, &page, &mut held, inpainter, dilate, skip_sfx, want.force,
                        )
                        .await?;
                    memo.patches = Some(patches);
                }
                memo.patches.clone()
            }
        };

        let (mut crops, mut image) = (None, None);
        if let Some(inpainter) = inpainter.filter(|_| renders) {
            if page.error.is_none()
                && let Some(font) = fonts::script_font_for(&entry.tgt)
                && !self.font_ready(font, deadline).await?
            {
                return Ok(None);
            }
            let format = want.image.unwrap_or_default();
            let tsv = self.typesetter.version();
            let tuning = self.typesetter.tuning_key();
            let flat_bubble_cleanup = self.cfg.flat_bubble_cleanup.load(Ordering::Relaxed);
            let skip_sfx = self.cfg.skip_sfx_inpaint.load(Ordering::Relaxed);
            let rkey = profile.render_key(
                &entry.id,
                dilate,
                format,
                tsv,
                &tuning,
                flat_bubble_cleanup,
                skip_sfx,
            );
            let ckey = profile.render_key(
                &entry.id,
                dilate,
                ImageFormat::default(),
                tsv,
                &tuning,
                flat_bubble_cleanup,
                skip_sfx,
            );
            let cache_on = self.cfg.render_cache.load(Ordering::Relaxed);
            if let Some(m) = memo.render.as_ref().filter(|m| m.rkey == rkey) {
                image = Some(m.image.clone());
                crops = Some(Arc::clone(&m.crops));
            } else if cache_on && !want.force {
                let (cache, id) = (Arc::clone(&self.cache), entry.sha.clone());
                let (read_r, read_c) = (rkey.clone(), ckey.clone());
                let ext = format.extension();
                let hit = tokio::task::spawn_blocking(move || {
                    Some((
                        cache.get_upload_rendered(&id, &read_r, ext)?,
                        cache.get_upload_crops(&id, &read_c)?,
                    ))
                })
                .await
                .ok()
                .flatten();
                if let Some((bytes, cached_crops)) = hit {
                    image = Some(Rendered {
                        bytes: Arc::new(bytes),
                        content_type: format.content_type(),
                        key: rkey.clone(),
                    });
                    crops = Some(Arc::new(cached_crops));
                }
            }
            if image.is_none() {
                let (rendered, made) = self
                    .render_upload(
                        &entry, &profile, &page, &texts, &mut held, inpainter, dilate, format,
                    )
                    .await?;
                let rendered = Rendered {
                    bytes: Arc::new(rendered),
                    content_type: format.content_type(),
                    key: rkey.clone(),
                };
                let made = Arc::new(made);
                if cache_on {
                    let (cache, id) = (Arc::clone(&self.cache), entry.sha.clone());
                    let (bytes, stored_crops) = (Arc::clone(&rendered.bytes), Arc::clone(&made));
                    let (store_r, store_c) = (rkey.clone(), ckey);
                    let ext = format.extension();
                    let put = tokio::task::spawn_blocking(move || {
                        cache.put_upload_rendered(&id, &store_r, ext, &bytes)?;
                        cache.put_upload_crops(&id, &store_c, &stored_crops)?;
                        if cache.cap_check_due() {
                            cache.enforce_cap()?;
                        }
                        Ok::<_, std::io::Error>(())
                    })
                    .await;
                    if let Ok(Err(e)) = put {
                        warn!(error = %e, "cannot cache rendered upload");
                    }
                }
                image = Some(rendered);
                crops = Some(made);
            }
            if let (Some(image), Some(crops)) = (&image, &crops) {
                memo.render = Some(MemoRender {
                    rkey,
                    image: image.clone(),
                    crops: Arc::clone(crops),
                });
            }
        }

        Ok(Some(Done {
            page,
            texts,
            partial,
            patches,
            crops: crops.filter(|_| want.crops),
            image: image.filter(|_| want.image.is_some()),
        }))
    }

    /// Clean patches of every region of an upload (cached on disk).
    #[expect(clippy::too_many_arguments, reason = "internal upload helper")]
    async fn upload_patches(
        &self,
        id: &str,
        page: &Arc<PageResult>,
        held: &mut Option<Arc<Vec<u8>>>,
        inpainter: &Arc<dyn crate::engine::inpaint::Inpainter>,
        dilate: usize,
        skip_sfx: bool,
        force: bool,
    ) -> Result<Vec<Patch>, RenderError> {
        let cached = if force {
            None
        } else {
            let (cache, key) = (Arc::clone(&self.cache), id.to_owned());
            tokio::task::spawn_blocking(move || cache.get_upload_clean(&key, dilate, skip_sfx))
                .await
                .ok()
                .flatten()
        };
        if let Some(patches) = cached {
            return Ok(patches);
        }
        if page.regions.iter().all(|r| r.mask.is_none()) {
            return Ok(Vec::new());
        }
        let bytes = self.upload_bytes(id, held).await?;
        let (work_page, work_inpainter) = (Arc::clone(page), Arc::clone(inpainter));
        let start = Instant::now();
        let patches = Self::with_image_bytes(bytes, move |img| {
            work_inpainter
                .clean(&img, &work_page.regions, dilate)
                .map_err(|e| {
                    warn!(error = %e, "inpainting failed");
                    CleanError::Inference
                })
        })
        .await?;
        debug!(
            ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
            patches = patches.len(),
            "upload cleaned"
        );
        let (cache, key, stored) = (Arc::clone(&self.cache), id.to_owned(), patches.clone());
        let put = tokio::task::spawn_blocking(move || {
            cache.put_upload_clean(&key, dilate, skip_sfx, &stored)
        })
        .await;
        if let Ok(Err(e)) = put {
            warn!(error = %e, "cannot cache patches");
        }
        Ok(patches)
    }

    /// Cleans and typesets an upload; returns the encoded page and the per-region crops.
    #[expect(clippy::too_many_arguments, reason = "one pipeline step")]
    async fn render_upload(
        &self,
        entry: &ImageEntry,
        profile: &RenderProfile,
        page: &Arc<PageResult>,
        texts: &BTreeMap<usize, String>,
        held: &mut Option<Arc<Vec<u8>>>,
        inpainter: Arc<dyn crate::engine::inpaint::Inpainter>,
        dilate: usize,
        format: ImageFormat,
    ) -> Result<(Vec<u8>, Vec<Patch>), RenderError> {
        let bytes = self.upload_bytes(&entry.sha, held).await?;
        let typesetter = Arc::clone(&self.typesetter);
        let (style, lang) = (profile.style.clone(), entry.tgt.clone());
        let split = profile.split_parts;
        let skip_sfx = self.cfg.skip_sfx_inpaint.load(Ordering::Relaxed);
        let flat_bubble_cleanup = self.cfg.flat_bubble_cleanup.load(Ordering::Relaxed);
        let behavior = self
            .cfg
            .region_behavior
            .read()
            .expect("region_behavior lock poisoned")
            .clone();
        let (work_page, work_texts) = (Arc::clone(page), texts.clone());
        let start = Instant::now();
        let out = Self::with_image_bytes(bytes, move |original| {
            Ok::<_, CleanError>(
                compose_page_with_behavior(
                    inpainter.as_ref(),
                    typesetter.as_ref(),
                    &original,
                    &work_page,
                    &work_texts,
                    &style,
                    &lang,
                    dilate,
                    skip_sfx,
                    flat_bubble_cleanup,
                    split,
                    &behavior,
                )
                .and_then(|composed| {
                    let crops = region_crops(&composed.page.0, &composed.cleaned, &composed.page.1)
                        .map_err(|e| {
                            warn!(error = %format!("{e:#}"), "cannot cut crops");
                            RenderError::Encode
                        })?;
                    let bytes = composed.page.encode(format).map_err(|e| {
                        warn!(error = %format!("{e:#}"), "encoding failed");
                        RenderError::Encode
                    })?;
                    Ok((bytes, crops))
                }),
            )
        })
        .await??;
        info!(
            ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
            bytes = out.0.len(),
            crops = out.1.len(),
            "upload rendered"
        );
        Ok(out)
    }

    /// An upload known to this server whose bytes are still stored.
    async fn known_image(&self, id: &str) -> Result<Arc<ImageEntry>, RenderError> {
        let entry = self
            .images
            .lock()
            .expect("images lock poisoned")
            .get(id)
            .ok_or(RenderError::ImageNotFound)?;
        let (cache, key) = (Arc::clone(&self.cache), entry.sha.clone());
        let stored = tokio::task::spawn_blocking(move || cache.has_upload(&key))
            .await
            .unwrap_or(false);
        if !stored {
            self.images.lock().expect("images lock poisoned").remove(id);
            return Err(RenderError::ImageNotFound);
        }
        Ok(entry)
    }
}

fn output(entry: &ImageEntry, done: Done) -> ImageOutput {
    let (texts, parts) = client_texts(&entry.profile(), &done.page, done.texts);
    ImageOutput {
        image_id: entry.id.clone(),
        page: done.page,
        texts,
        parts,
        partial: done.partial,
        lang: entry.tgt.clone(),
        engine: entry.profile().translator.kind().as_str(),
        patches: done.patches,
        rendered: done.crops.map(|c| c.as_ref().clone()),
    }
}

impl Jobs {
    /// Translates (and optionally cleans and renders) one uploaded image with `request`'s
    /// profile. The work is shared between identical uploads and goes on in the background
    /// when `wait` is over.
    ///
    /// # Errors
    /// [`RenderError`]: unsupported image, OCR paused, no inpainter for rendered parts,
    /// failed translation, download of a font or inference.
    pub async fn translate_image(
        &self,
        request: ImageRequest,
        parts: ImageParts,
        wait: Duration,
    ) -> Result<ImageWait, RenderError> {
        let ImageRequest {
            bytes,
            profile,
            context,
            force,
        } = request;
        let tgt = target_lang(&profile, None)?;
        let context = context
            .filter(|_| profile.use_context)
            .map(|c| clamp_context(&c, MAX_CONTEXT_CHARS))
            .filter(|c| !c.is_empty());
        let (sha, text_key, id) = upload_keys(
            &bytes,
            &profile,
            self.inner.engine.ocr_version(),
            context.as_deref(),
        );
        let bytes = Arc::new(bytes);
        let cache = Arc::clone(&self.inner.cache);
        let (key, stored) = (sha.clone(), Arc::clone(&bytes));
        let put = tokio::task::spawn_blocking(move || {
            cache.put_upload(&key, &stored)?;
            if cache.cap_check_due() {
                cache.enforce_cap()?;
            }
            Ok::<_, std::io::Error>(())
        })
        .await;
        if let Ok(Err(e)) = put {
            warn!(error = %e, "cannot store the upload");
        }
        let entry = self
            .inner
            .images
            .lock()
            .expect("images lock poisoned")
            .get_or_insert(&id, &profile, || ImageEntry {
                id: id.clone(),
                sha,
                text_key,
                tgt,
                context,
                profile: Mutex::new(Arc::clone(&profile)),
                memo: tokio::sync::Mutex::new(Memo::default()),
            });
        self.finish_image(entry, Some(bytes), parts, force, wait)
            .await
    }

    /// The answer of [`Jobs::translate_image`] again, by image id, without the bytes.
    ///
    /// # Errors
    /// [`RenderError::ImageNotFound`] when the id is unknown or evicted, else as
    /// [`Jobs::translate_image`].
    pub async fn translated_image(
        &self,
        image_id: &str,
        parts: ImageParts,
        wait: Duration,
    ) -> Result<ImageWait, RenderError> {
        let entry = self.inner.known_image(image_id).await?;
        self.finish_image(entry, None, parts, false, wait).await
    }

    async fn finish_image(
        &self,
        entry: Arc<ImageEntry>,
        given: Option<Arc<Vec<u8>>>,
        parts: ImageParts,
        force: bool,
        wait: Duration,
    ) -> Result<ImageWait, RenderError> {
        let want = Want {
            clean: parts.clean,
            crops: parts.rendered,
            image: None,
            force,
        };
        let done = self
            .inner
            .await_image(Arc::clone(&entry), given, want, wait)
            .await?;
        Ok(match done {
            Some(done) => ImageWait::Ready(Box::new(output(&entry, done))),
            None => ImageWait::Pending {
                image_id: entry.id.clone(),
            },
        })
    }

    /// The full rendered page of an upload.
    ///
    /// # Errors
    /// [`RenderError`] as [`Jobs::translated_image`]; `Unavailable` without an inpainter.
    pub async fn rendered_image(
        &self,
        image_id: &str,
        format: ImageFormat,
        wait: Duration,
    ) -> Result<ImageRenderWait, RenderError> {
        let entry = self.inner.known_image(image_id).await?;
        let want = Want {
            clean: false,
            crops: false,
            image: Some(format),
            force: false,
        };
        let done = self.inner.await_image(entry, None, want, wait).await?;
        Ok(match done.and_then(|d| d.image) {
            Some(image) => ImageRenderWait::Ready(image),
            None => ImageRenderWait::Pending,
        })
    }
}
