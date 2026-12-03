//! Polls amdgpu sysfs for VRAM use and GPU load while the bench runs.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const POLL: Duration = Duration::from_millis(50);

pub struct GpuPeaks {
    pub peak_vram_mb: Option<u64>,
    pub peak_busy: Option<u64>,
}

pub struct GpuSampler {
    stop: Arc<AtomicBool>,
    vram: Arc<AtomicU64>,
    busy: Arc<AtomicU64>,
    handle: Option<JoinHandle<()>>,
    found: bool,
}

impl GpuSampler {
    pub fn start() -> Self {
        let dir = find_card();
        let stop = Arc::new(AtomicBool::new(false));
        let vram = Arc::new(AtomicU64::new(0));
        let busy = Arc::new(AtomicU64::new(0));
        let found = dir.is_some();
        let handle = dir.map(|dir| {
            let (stop, vram, busy) = (stop.clone(), vram.clone(), busy.clone());
            thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    if let Some(v) = read_u64(&dir.join("mem_info_vram_used")) {
                        vram.fetch_max(v, Ordering::Relaxed);
                    }
                    if let Some(b) = read_u64(&dir.join("gpu_busy_percent")) {
                        busy.fetch_max(b, Ordering::Relaxed);
                    }
                    thread::sleep(POLL);
                }
            })
        });
        Self {
            stop,
            vram,
            busy,
            handle,
            found,
        }
    }

    pub fn stop(mut self) -> GpuPeaks {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        GpuPeaks {
            peak_vram_mb: self.found.then(|| self.vram.load(Ordering::Relaxed) >> 20),
            peak_busy: self.found.then(|| self.busy.load(Ordering::Relaxed)),
        }
    }
}

/// The DRM card with the most VRAM.
fn find_card() -> Option<PathBuf> {
    fs::read_dir("/sys/class/drm")
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path().join("device"))
        .filter_map(|d| read_u64(&d.join("mem_info_vram_total")).map(|t| (t, d)))
        .max_by_key(|(t, _)| *t)
        .map(|(_, d)| d)
}

fn read_u64(p: &std::path::Path) -> Option<u64> {
    fs::read_to_string(p).ok()?.trim().parse().ok()
}
