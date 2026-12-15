//! On-disk cache of page results.
//!
//! Layout: `<cache_dir>/v<ocr_version>/<book key>/<index>.json` plus `pages.json`
//! (the LANraragi page list) and `<index>.clean<inpaint_version>.json` (inpainted
//! patches), `<index>.tr<translate_version>_<key>.json` (translated texts) and
//! `<index>.r<render_version>_<key>.<ext>` (rendered page images) per book, and
//! `img/<sha256>.json` for uploads (OCR only) and `images/<sha256 of the bytes>/` for translated
//! uploads (bytes, texts, patches, rendered pages and crops; evicted per image id).
//! The book key is a hash of the normalised LANraragi URL and the archive id,
//! so neither is readable on disk and the API key never takes part.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::SystemTime;

use sha2::{Digest, Sha256};

use crate::engine::PageResult;
use crate::engine::inpaint::{INPAINT_VERSION, Patch};
use crate::render::RENDER_VERSION;
use crate::translate::TRANSLATE_VERSION;

/// Writes between two size-cap checks.
const CAP_CHECK_EVERY: usize = 100;
/// Directory (below the version directory) holding results of uploaded images.
const IMAGE_DIR: &str = "img";
/// Directory (below the version directory) with one subdirectory per translated upload;
/// each of them is evicted as a unit like a book directory.
const UPLOAD_DIR: &str = "images";

/// Identifies one book (LANraragi server + archive) in the cache.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BookKey(String);

impl BookKey {
    /// Hash of `url` (trailing slashes ignored) and `archive_id`.
    pub fn new(url: &str, archive_id: &str) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(url.trim_end_matches('/').as_bytes());
        hasher.update(b"\n");
        hasher.update(archive_id.as_bytes());
        Self(hex::encode(hasher.finalize())[..32].to_owned())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Result cache for one `ocr_version`.
#[derive(Debug)]
pub struct Cache {
    root: PathBuf,
    max_bytes: AtomicU64,
    writes: AtomicUsize,
    cap_due: AtomicBool,
}

impl Cache {
    /// Results live below `<cache_dir>/v<ocr_version>`.
    pub fn new(cache_dir: &Path, ocr_version: u32, max_mb: u64) -> Self {
        Self {
            root: cache_dir.join(format!("v{ocr_version}")),
            max_bytes: AtomicU64::new(max_mb.saturating_mul(1 << 20)),
            writes: AtomicUsize::new(0),
            cap_due: AtomicBool::new(false),
        }
    }

    pub fn book_dir(&self, key: &BookKey) -> PathBuf {
        self.root.join(key.as_str())
    }

    fn page_path(&self, key: &BookKey, index: usize) -> PathBuf {
        self.book_dir(key).join(format!("{index}.json"))
    }

    /// A cached page, `None` when absent or unreadable.
    pub fn get_page(&self, key: &BookKey, index: usize) -> Option<PageResult> {
        read_result(&self.page_path(key, index))
    }

    /// Stores a finished page. Failed pages are not cached.
    ///
    /// # Errors
    /// The file cannot be written.
    pub fn put_page(&self, key: &BookKey, result: &PageResult) -> io::Result<()> {
        if result.error.is_some() {
            return Ok(());
        }
        write_result(&self.page_path(key, result.index), result)?;
        self.record_write();
        Ok(())
    }

    fn clean_path(&self, key: &BookKey, index: usize, dilate: usize) -> PathBuf {
        self.book_dir(key)
            .join(format!("{index}.clean{INPAINT_VERSION}_d{dilate}.json"))
    }

    /// The cached inpainted patches of a page, `None` when absent or unreadable.
    pub fn get_clean(&self, key: &BookKey, index: usize, dilate: usize) -> Option<Vec<Patch>> {
        serde_json::from_slice(&fs::read(self.clean_path(key, index, dilate)).ok()?).ok()
    }

    /// Stores the inpainted patches of a page (an empty list too: "nothing to clean").
    ///
    /// # Errors
    /// The file cannot be written.
    pub fn put_clean(
        &self,
        key: &BookKey,
        index: usize,
        dilate: usize,
        patches: &[Patch],
    ) -> io::Result<()> {
        let path = self.clean_path(key, index, dilate);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        crate::fs_util::write_atomic(&path, &serde_json::to_vec(patches)?)?;
        self.record_write();
        Ok(())
    }

    fn translation_path(&self, key: &BookKey, index: usize, tkey: &str) -> PathBuf {
        self.book_dir(key)
            .join(format!("{index}.tr{TRANSLATE_VERSION}_{tkey}.json"))
    }

    fn rendered_path(&self, key: &BookKey, index: usize, rkey: &str, ext: &str) -> PathBuf {
        self.book_dir(key)
            .join(format!("{index}.r{RENDER_VERSION}_{rkey}.{ext}"))
    }

    /// The cached translated texts (region id to text) of a page, `None` when absent or unreadable.
    pub fn get_translation(
        &self,
        key: &BookKey,
        index: usize,
        tkey: &str,
    ) -> Option<BTreeMap<usize, String>> {
        serde_json::from_slice(&fs::read(self.translation_path(key, index, tkey)).ok()?).ok()
    }

    /// Stores the translated texts of a page.
    ///
    /// # Errors
    /// The file cannot be written.
    pub fn put_translation(
        &self,
        key: &BookKey,
        index: usize,
        tkey: &str,
        texts: &BTreeMap<usize, String>,
    ) -> io::Result<()> {
        let path = self.translation_path(key, index, tkey);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        crate::fs_util::write_atomic(&path, &serde_json::to_vec(texts)?)?;
        self.record_write();
        Ok(())
    }

    /// The cached image bytes of a rendered page, `None` when absent.
    pub fn get_rendered(
        &self,
        key: &BookKey,
        index: usize,
        rkey: &str,
        ext: &str,
    ) -> Option<Vec<u8>> {
        fs::read(self.rendered_path(key, index, rkey, ext)).ok()
    }

    /// Stores the encoded image of a rendered page.
    ///
    /// # Errors
    /// The file cannot be written.
    pub fn put_rendered(
        &self,
        key: &BookKey,
        index: usize,
        rkey: &str,
        ext: &str,
        bytes: &[u8],
    ) -> io::Result<()> {
        let path = self.rendered_path(key, index, rkey, ext);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        crate::fs_util::write_atomic(&path, bytes)?;
        self.record_write();
        Ok(())
    }

    /// Records the current page list. When a list is already stored and its length
    /// differs, the book's cached pages are dropped first. Returns whether they were.
    ///
    /// # Errors
    /// The list cannot be read back or written.
    pub fn sync_page_list(&self, key: &BookKey, urls: &[String]) -> io::Result<bool> {
        let dir = self.book_dir(key);
        let list_path = dir.join("pages.json");
        let old_len = fs::read(&list_path)
            .ok()
            .and_then(|b| serde_json::from_slice::<Vec<String>>(&b).ok())
            .map(|l| l.len());
        let invalidated = old_len.is_some_and(|n| n != urls.len());
        if invalidated {
            fs::remove_dir_all(&dir)?;
        }
        fs::create_dir_all(&dir)?;
        crate::fs_util::write_atomic(&list_path, &serde_json::to_vec(urls)?)?;
        Ok(invalidated)
    }

    /// A cached result of an uploaded image, by the sha256 of its bytes.
    pub fn get_image(&self, sha256: &str) -> Option<PageResult> {
        read_result(&self.image_path(sha256))
    }

    /// Stores the result of an uploaded image.
    ///
    /// # Errors
    /// The file cannot be written.
    pub fn put_image(&self, sha256: &str, result: &PageResult) -> io::Result<()> {
        if result.error.is_some() {
            return Ok(());
        }
        write_result(&self.image_path(sha256), result)?;
        self.record_write();
        Ok(())
    }

    fn image_path(&self, sha256: &str) -> PathBuf {
        self.root.join(IMAGE_DIR).join(format!("{sha256}.json"))
    }

    fn upload_dir(&self, image_id: &str) -> PathBuf {
        self.root.join(UPLOAD_DIR).join(image_id)
    }

    /// Whether the bytes of an uploaded image are stored.
    pub fn has_upload(&self, image_id: &str) -> bool {
        self.upload_dir(image_id).join("image.bin").is_file()
    }

    /// The stored bytes of an uploaded image.
    pub fn get_upload(&self, image_id: &str) -> Option<Vec<u8>> {
        fs::read(self.upload_dir(image_id).join("image.bin")).ok()
    }

    /// Stores the bytes of an uploaded image (kept when already stored).
    ///
    /// # Errors
    /// The file cannot be written.
    pub fn put_upload(&self, image_id: &str, bytes: &[u8]) -> io::Result<()> {
        if self.has_upload(image_id) {
            return Ok(());
        }
        self.write_upload_file(image_id, "image.bin", bytes)
    }

    /// Forgets an uploaded image and everything stored for it.
    pub fn remove_upload(&self, image_id: &str) {
        let _ = fs::remove_dir_all(self.upload_dir(image_id));
    }

    fn write_upload_file(&self, image_id: &str, name: &str, bytes: &[u8]) -> io::Result<()> {
        let dir = self.upload_dir(image_id);
        fs::create_dir_all(&dir)?;
        crate::fs_util::write_atomic(&dir.join(name), bytes)?;
        self.record_write();
        Ok(())
    }

    fn upload_text_file(text_key: &str) -> String {
        format!("tr{TRANSLATE_VERSION}_{text_key}.json")
    }

    /// The cached translated texts (region id to text) of an uploaded image, by the key of
    /// the translation settings and context.
    pub fn get_upload_translation(
        &self,
        image: &str,
        text_key: &str,
    ) -> Option<BTreeMap<usize, String>> {
        let path = self
            .upload_dir(image)
            .join(Self::upload_text_file(text_key));
        serde_json::from_slice(&fs::read(path).ok()?).ok()
    }

    /// Stores the translated texts of an uploaded image.
    ///
    /// # Errors
    /// The file cannot be written.
    pub fn put_upload_translation(
        &self,
        image: &str,
        text_key: &str,
        texts: &BTreeMap<usize, String>,
    ) -> io::Result<()> {
        self.write_upload_file(
            image,
            &Self::upload_text_file(text_key),
            &serde_json::to_vec(texts)?,
        )
    }

    fn upload_patch_file(dilate: usize, skip_sfx: bool) -> String {
        let sfx = u8::from(skip_sfx);
        format!("clean{INPAINT_VERSION}_d{dilate}_s{sfx}.json")
    }

    /// The cached clean patches of an uploaded image.
    pub fn get_upload_clean(
        &self,
        image_id: &str,
        dilate: usize,
        skip_sfx: bool,
    ) -> Option<Vec<Patch>> {
        let path = self
            .upload_dir(image_id)
            .join(Self::upload_patch_file(dilate, skip_sfx));
        serde_json::from_slice(&fs::read(path).ok()?).ok()
    }

    /// Stores the clean patches of an uploaded image.
    ///
    /// # Errors
    /// The file cannot be written.
    pub fn put_upload_clean(
        &self,
        image_id: &str,
        dilate: usize,
        skip_sfx: bool,
        patches: &[Patch],
    ) -> io::Result<()> {
        self.write_upload_file(
            image_id,
            &Self::upload_patch_file(dilate, skip_sfx),
            &serde_json::to_vec(patches)?,
        )
    }

    fn upload_render_file(rkey: &str, ext: &str) -> String {
        format!("r{RENDER_VERSION}_{rkey}.{ext}")
    }

    /// The cached rendered page of an uploaded image.
    pub fn get_upload_rendered(&self, image_id: &str, rkey: &str, ext: &str) -> Option<Vec<u8>> {
        fs::read(
            self.upload_dir(image_id)
                .join(Self::upload_render_file(rkey, ext)),
        )
        .ok()
    }

    /// Stores the rendered page of an uploaded image.
    ///
    /// # Errors
    /// The file cannot be written.
    pub fn put_upload_rendered(
        &self,
        image_id: &str,
        rkey: &str,
        ext: &str,
        bytes: &[u8],
    ) -> io::Result<()> {
        self.write_upload_file(image_id, &Self::upload_render_file(rkey, ext), bytes)
    }

    /// The cached region crops of a rendered upload.
    pub fn get_upload_crops(&self, image_id: &str, ckey: &str) -> Option<Vec<Patch>> {
        let path = self
            .upload_dir(image_id)
            .join(Self::upload_render_file(ckey, "crops.json"));
        serde_json::from_slice(&fs::read(path).ok()?).ok()
    }

    /// Stores the region crops of a rendered upload.
    ///
    /// # Errors
    /// The file cannot be written.
    pub fn put_upload_crops(&self, image_id: &str, ckey: &str, crops: &[Patch]) -> io::Result<()> {
        self.write_upload_file(
            image_id,
            &Self::upload_render_file(ckey, "crops.json"),
            &serde_json::to_vec(crops)?,
        )
    }

    /// Size cap in MiB.
    pub fn max_mb(&self) -> u64 {
        self.max_bytes.load(Ordering::Relaxed) / (1 << 20)
    }

    /// Changes the size cap; the caller runs [`Cache::enforce_cap`] afterwards.
    pub fn set_max_mb(&self, mb: u64) {
        self.max_bytes
            .store(mb.saturating_mul(1 << 20), Ordering::Relaxed);
    }

    /// Bytes on disk (walks the cache directory: blocking).
    pub fn size_bytes(&self) -> u64 {
        dir_size(&self.root)
    }

    /// Removes every cached result and returns the bytes freed. Running jobs keep
    /// their in-memory results; later writes recreate the directories.
    ///
    /// # Errors
    /// An entry cannot be removed.
    pub fn clear(&self) -> io::Result<u64> {
        let Ok(entries) = fs::read_dir(&self.root) else {
            return Ok(0);
        };
        let mut freed = 0;
        for entry in entries {
            let path = entry?.path();
            if path.is_dir() {
                let size = dir_size(&path);
                fs::remove_dir_all(&path)?;
                freed += size;
            } else {
                let size = fs::metadata(&path).map_or(0, |m| m.len());
                fs::remove_file(&path)?;
                freed += size;
            }
        }
        Ok(freed)
    }

    fn record_write(&self) {
        let prev = self.writes.fetch_add(1, Ordering::Relaxed);
        if (prev + 1).is_multiple_of(CAP_CHECK_EVERY) {
            self.cap_due.store(true, Ordering::Release);
        }
    }

    /// True every [`CAP_CHECK_EVERY`] writes: time to run [`Cache::enforce_cap`].
    pub fn cap_check_due(&self) -> bool {
        self.cap_due.swap(false, Ordering::AcqRel)
    }

    /// Deletes the least recently modified book directories until the cache fits
    /// the size cap. Returns how many directories were removed.
    ///
    /// # Errors
    /// The cache directory cannot be listed.
    pub fn enforce_cap(&self) -> io::Result<usize> {
        let Ok(entries) = fs::read_dir(&self.root) else {
            return Ok(0);
        };
        let mut dirs: Vec<(SystemTime, u64, PathBuf)> = entries
            .filter_map(Result::ok)
            .filter(|e| e.path().is_dir())
            // Every translated upload is its own unit, not the whole `images` directory.
            .flat_map(|e| {
                if e.file_name() == UPLOAD_DIR {
                    fs::read_dir(e.path())
                        .into_iter()
                        .flatten()
                        .filter_map(Result::ok)
                        .filter(|u| u.path().is_dir())
                        .collect()
                } else {
                    vec![e]
                }
            })
            .map(|e| {
                let modified = e
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(SystemTime::UNIX_EPOCH);
                (modified, dir_size(&e.path()), e.path())
            })
            .collect();
        let mut total: u64 = dirs.iter().map(|d| d.1).sum();
        dirs.sort_by_key(|d| d.0);
        let mut removed = 0;
        for (_, size, path) in dirs {
            if total <= self.max_bytes.load(Ordering::Relaxed) {
                break;
            }
            if fs::remove_dir_all(&path).is_ok() {
                total = total.saturating_sub(size);
                removed += 1;
            }
        }
        Ok(removed)
    }
}

fn dir_size(dir: &Path) -> u64 {
    fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|e| match e.metadata() {
            Ok(m) if m.is_dir() => dir_size(&e.path()),
            Ok(m) => m.len(),
            Err(_) => 0,
        })
        .sum()
}

fn read_result(path: &Path) -> Option<PageResult> {
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

fn write_result(path: &Path, result: &PageResult) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    crate::fs_util::write_atomic(path, &serde_json::to_vec(result)?)
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::time::Duration;

    use super::*;

    fn page(index: usize) -> PageResult {
        PageResult {
            index,
            w: 10,
            h: 20,
            ocr_version: 1,
            tuning: None,
            ms: 5,
            regions: Vec::new(),
            error: None,
        }
    }

    #[test]
    fn key_ignores_trailing_slash_and_differs_per_archive() {
        let a = BookKey::new("http://lrr:3000/", "abc");
        assert_eq!(a, BookKey::new("http://lrr:3000", "abc"));
        assert_ne!(a, BookKey::new("http://lrr:3000", "abd"));
        assert_eq!(a.as_str().len(), 32);
        assert!(!a.as_str().contains("lrr"));
    }

    #[test]
    fn page_round_trip_and_errors_not_cached() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path(), 1, 100);
        let key = BookKey::new("http://x", "a");
        cache.put_page(&key, &page(4)).unwrap();
        assert_eq!(cache.get_page(&key, 4), Some(page(4)));
        assert_eq!(cache.get_page(&key, 5), None);
        cache
            .put_page(&key, &PageResult::failed(6, "unsupported_image"))
            .unwrap();
        assert_eq!(cache.get_page(&key, 6), None);
    }

    #[test]
    fn page_list_length_change_drops_the_book() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path(), 1, 100);
        let key = BookKey::new("http://x", "a");
        let urls: Vec<String> = (0..3).map(|i| format!("u{i}")).collect();
        assert!(!cache.sync_page_list(&key, &urls).unwrap());
        cache.put_page(&key, &page(0)).unwrap();
        assert!(!cache.sync_page_list(&key, &urls).unwrap());
        assert!(cache.get_page(&key, 0).is_some());
        assert!(cache.sync_page_list(&key, &urls[..2]).unwrap());
        assert!(cache.get_page(&key, 0).is_none());
    }

    /// A directory handle whose times can be set. Windows only opens a directory with
    /// FILE_FLAG_BACKUP_SEMANTICS, and setting times needs FILE_WRITE_ATTRIBUTES.
    fn open_dir(dir: &Path) -> File {
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_WRITE_ATTRIBUTES: u32 = 0x100;
            const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
            fs::OpenOptions::new()
                .access_mode(FILE_WRITE_ATTRIBUTES)
                .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
                .open(dir)
                .unwrap()
        }
        #[cfg(not(windows))]
        File::open(dir).unwrap()
    }

    #[test]
    fn cap_evicts_oldest_book_first() {
        let dir = tempfile::tempdir().unwrap();
        // Cap 1 MB; two books of ~0.6 MB each.
        let cache = Cache::new(dir.path(), 1, 1);
        let (old, new) = (
            BookKey::new("http://x", "old"),
            BookKey::new("http://x", "new"),
        );
        for key in [&old, &new] {
            let dir = cache.book_dir(key);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("0.json"), vec![b'x'; 600_000]).unwrap();
        }
        let aged = SystemTime::now() - Duration::from_secs(3600);
        open_dir(&cache.book_dir(&old)).set_modified(aged).unwrap();
        assert_eq!(cache.enforce_cap().unwrap(), 1);
        assert!(!cache.book_dir(&old).exists());
        assert!(cache.book_dir(&new).exists());
        assert_eq!(cache.enforce_cap().unwrap(), 0);
    }

    #[test]
    fn upload_cache_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path(), 1, 100);
        cache.put_image("abc", &page(0)).unwrap();
        assert_eq!(cache.get_image("abc"), Some(page(0)));
    }

    #[test]
    fn live_cap_evicts_everything_at_zero() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path(), 1, 100);
        let key = BookKey::new("http://x", "a");
        cache.put_page(&key, &page(0)).unwrap();
        assert_eq!(cache.max_mb(), 100);
        cache.set_max_mb(0);
        assert_eq!(cache.max_mb(), 0);
        assert_eq!(cache.enforce_cap().unwrap(), 1);
        assert!(cache.get_page(&key, 0).is_none());
    }

    #[test]
    fn clear_frees_space_and_cache_keeps_working() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path(), 1, 100);
        let key = BookKey::new("http://x", "a");
        cache.put_page(&key, &page(0)).unwrap();
        cache.put_image("abc", &page(1)).unwrap();
        assert!(cache.size_bytes() > 0);
        assert!(cache.clear().unwrap() > 0);
        assert_eq!(cache.size_bytes(), 0);
        cache.put_page(&key, &page(0)).unwrap();
        assert_eq!(cache.get_page(&key, 0), Some(page(0)));
    }

    #[test]
    fn cap_check_due_triggers_every_100_writes_and_resets() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path(), 1, 100);
        let key = BookKey::new("http://x", "a");
        assert!(!cache.cap_check_due());
        for i in 0..99 {
            cache.put_page(&key, &page(i)).unwrap();
            assert!(!cache.cap_check_due());
        }
        cache.put_page(&key, &page(99)).unwrap();
        assert!(cache.cap_check_due());
        assert!(!cache.cap_check_due());
    }

    #[test]
    fn clean_cache_is_keyed_by_dilate() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path(), 1, 100);
        let key = BookKey::new("http://x", "a");
        let p5 = vec![Patch {
            id: 1,
            bbox: [0, 0, 10, 10],
            png: "ZDU=".into(),
        }];
        let p8 = vec![Patch {
            id: 1,
            bbox: [0, 0, 10, 10],
            png: "ZDg=".into(),
        }];
        cache.put_clean(&key, 0, 5, &p5).unwrap();
        cache.put_clean(&key, 0, 8, &p8).unwrap();
        assert_eq!(cache.get_clean(&key, 0, 5), Some(p5));
        assert_eq!(cache.get_clean(&key, 0, 8), Some(p8));
        assert!(cache.get_clean(&key, 0, 2).is_none());
    }

    #[test]
    fn translations_and_renders_are_keyed_and_counted() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path(), 1, 100);
        let key = BookKey::new("http://x", "a");
        let texts = BTreeMap::from([(1, "hi".to_owned())]);
        cache.put_translation(&key, 0, "aa", &texts).unwrap();
        assert_eq!(cache.get_translation(&key, 0, "aa"), Some(texts));
        assert!(cache.get_translation(&key, 0, "bb").is_none());
        let before = cache.size_bytes();
        cache
            .put_rendered(&key, 0, "k1", "jpg", &[7; 4096])
            .unwrap();
        assert_eq!(
            cache.get_rendered(&key, 0, "k1", "jpg"),
            Some(vec![7; 4096])
        );
        assert!(cache.get_rendered(&key, 0, "k1", "png").is_none());
        assert!(cache.get_rendered(&key, 0, "k2", "jpg").is_none());
        assert!(cache.size_bytes() >= before + 4096);
        let urls = vec!["a".to_owned()];
        cache.sync_page_list(&key, &urls).unwrap();
        cache.sync_page_list(&key, &[]).unwrap();
        assert!(cache.get_rendered(&key, 0, "k1", "jpg").is_none());
    }

    #[test]
    fn uploads_are_stored_per_image_and_evicted_one_by_one() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::new(dir.path(), 1, 100);
        assert!(!cache.has_upload("aa"));
        cache.put_upload("aa", &[1; 3000]).unwrap();
        cache.put_upload("aa", &[2; 10]).unwrap();
        assert_eq!(
            cache.get_upload("aa"),
            Some(vec![1; 3000]),
            "kept as stored"
        );
        let texts = BTreeMap::from([(1, "hi".to_owned())]);
        cache.put_upload_translation("aa", "k", &texts).unwrap();
        assert_eq!(cache.get_upload_translation("aa", "k"), Some(texts));
        assert!(cache.get_upload_translation("aa", "other").is_none());
        cache
            .put_upload_rendered("aa", "k", "jpg", &[7; 2048])
            .unwrap();
        assert!(cache.get_upload_rendered("aa", "k", "png").is_none());
        cache.put_upload_clean("aa", 8, true, &[]).unwrap();
        assert_eq!(cache.get_upload_clean("aa", 8, true), Some(Vec::new()));
        assert!(cache.get_upload_clean("aa", 8, false).is_none());
        assert!(cache.get_upload_clean("aa", 2, true).is_none());
        cache.put_upload_crops("aa", "c", &[]).unwrap();
        assert_eq!(cache.get_upload_crops("aa", "c"), Some(Vec::new()));
        // a second image; a zero cap removes each image directory on its own
        std::thread::sleep(Duration::from_millis(20));
        cache.put_upload("bb", &[3; 3000]).unwrap();
        cache.set_max_mb(0);
        assert_eq!(cache.enforce_cap().unwrap(), 2);
        cache.put_upload("cc", &[1; 10]).unwrap();
        cache.remove_upload("cc");
        assert!(!cache.has_upload("cc"));
    }
}
