<div align="center">

<img src="assets/icon.svg" width="128" height="128" alt="Fukidashi Server logo" />

# Fukidashi Server

**A LAN manga OCR, inpainting, translation, and typesetting server powered by comic-text-detector and manga-ocr.**

[![Latest Release](https://img.shields.io/github/v/release/krakerz/Fukidashi-Server?style=for-the-badge&logo=github&label=Release&color=7EC8E3)](https://github.com/krakerz/Fukidashi-Server/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/krakerz/Fukidashi-Server/total?style=for-the-badge&logo=rust&logoColor=white&label=Downloads&color=4A5A6A)](https://github.com/krakerz/Fukidashi-Server/releases)
[![Platforms](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows%20%7C%20macOS-3DDC84?style=for-the-badge)](https://github.com/krakerz/Fukidashi-Server/releases/latest)
[![License](https://img.shields.io/github/license/krakerz/Fukidashi-Server?style=for-the-badge&label=License&color=5C7CFA)](LICENSE)

[Description](#description) • [Features](#features) • [Installation](#installation) • [Building](#building-from-source) • [Usage](#usage) • [FAQ](#faq)

</div>

## Description

Reading raw manga on a phone or tablet usually means running heavy OCR models on-device or copying text manually. Fukidashi Server runs on a PC in your local network, detects speech bubbles and text lines with [comic-text-detector](https://github.com/dmMaze/comic-text-detector) and reads Japanese text with [manga-ocr](https://github.com/kha-white/manga-ocr) (ONNX exports, Apache-2.0, downloaded from Hugging Face on first start and verified against pinned SHA-256 checksums).

For [BunkoRead](https://github.com/krakerz/BunkoRead) and [LANraragi](https://github.com/Difegue/LANraragi), it reads whole books ahead of the reader and serves structured speech bubbles (bounding box, reading order, orientation, Japanese text, optional text masks). For clients without LANraragi—such as the bundled [KomaKit](https://github.com/krakerz/Fukidashi-Server) Android plugin—it also accepts single-image uploads. With inpainting enabled, it can erase original text, translate bubbles, and typeset finished pages on the PC.

## Features

- **Cross-vendor GPU acceleration with CPU fallback:** Runs via WebGPU/Dawn (Vulkan on Linux for AMD, Intel, and NVIDIA; Direct3D 12 on Windows; Metal on macOS), DirectML on Windows, CoreML on macOS, optional CUDA, or multi-threaded CPU.
- **LANraragi book read-ahead & single-image endpoints:** Prefetches and caches upcoming pages in the background while prioritizing the page currently being read, or processes standalone image uploads.
- **Optional LaMa inpainting & server-side typesetting:** Erases text on textured backgrounds with LaMa (`lama-manga`), traces bubble interiors, splits joined multi-lobe bubbles, classifies regions (bubble, narration, SFX, shout) with `region-classifier.onnx` (auto-detected), and fits translated text with built-in or on-demand Noto/Comic Neue fonts (including SFX art styling, shout cap, and optional `skip_sfx_inpaint` to preserve hand-drawn SFX).
- **Multiple translation backends:** Supports OpenAI-compatible LLM servers (including local models) as well as unofficial `google_web`, `bing_web`, and `deepl_web` endpoints.
- **Local `/settings` web UI:** Live status, cache management, OCR pause/resume, `config.toml` editing (distinguishing live vs. restart-required settings with a restart banner button), and self-update controls—restricted to the host machine.
- **Linux, Windows & macOS system tray:** Status, Open settings, Pause/Resume OCR, Start with system, Check for updates / install updates, Restart server, Open log folder, and Quit.
- **KomaKit Android plugin APK:** Companion plugin shipped alongside server releases for live translation in KomaKit (KomaKit text overlay or server-rendered typeset).

## Dependencies

### Runtime

- **Linux (GPU):** System Vulkan loader (`libvulkan` and a Vulkan driver such as Mesa RADV/ANV or proprietary NVIDIA). `libwebgpu_dawn.so` is shipped next to the binary.
- **Linux (tray, optional):** A StatusNotifierItem host (e.g., waybar `tray` module, KDE, or GNOME with the AppIndicator extension) and `xdg-open`. If none is present, the server still runs without the tray icon.
- **Windows:** DirectML (`DirectML.dll`, bundled in the release archive) or Direct3D 12. No extra runtime installs needed.
- **macOS (Apple Silicon, arm64):** Metal via bundled `libwebgpu_dawn.dylib` and built-in CoreML fallback. No extra runtime installs needed.
- **CPU-only / headless:** No GPU or display dependencies.
- **Models (downloaded on first start):** ~555 MB for `comic-text-detector` and `manga-ocr` (+ 109 MB for `lama-manga` when inpainting is enabled), SHA-256 verified.

### Build

- **Server:** Rust >= 1.92 and Cargo. Default Linux, Windows, and macOS builds require no extra system dev libraries (`pkg-config` is used on Linux if needed by `-sys` crates).
- **KomaKit plugin APK (optional, in `komakit-fukidashi/`):** JDK 25 (Temurin), Android SDK (`platforms;android-37.2`, `build-tools;36.0.0`), and Git submodules (`komakit-plugin-api`).

## Installation

### Linux

1. Download `fukidashi-server-v<version>-linux-x86_64.tar.gz` from [GitHub Releases](https://github.com/krakerz/Fukidashi-Server/releases) and unpack it:
   ```sh
   tar xzf fukidashi-server-v*-linux-x86_64.tar.gz
   cd fukidashi-server
   ```
2. Install for your user (puts binaries and `libwebgpu_dawn.so` in `~/.local/share/fukidashi-server/app`, symlinks in `~/.local/bin`, and adds a desktop entry):
   ```sh
   ./install.sh
   ```
   Or run directly from the unpacked folder with `./fukidashi-server` (keep `libwebgpu_dawn.so` next to the binary).
3. To reach it from other devices on your LAN, open TCP port `8790` in your firewall for your local subnet only (for example, `sudo ufw allow from 192.168.0.0/16 to any port 8790 proto tcp`).

### Windows

1. Download `fukidashi-server-v<version>-windows-x86_64.zip` from [GitHub Releases](https://github.com/krakerz/Fukidashi-Server/releases) and extract it.
2. Double-click `fukidashi-tray.exe` to run with a system tray icon and no console window, or run `.\fukidashi-server.exe` in PowerShell. Keep the bundled `.dll` files in the same folder as the `.exe`.
3. Allow the program or TCP port `8790` through Windows Firewall for **Private** networks only.

### macOS

1. Download `fukidashi-server-v<version>-macos-arm64.tar.gz` (Apple Silicon, macOS 14+) from [GitHub Releases](https://github.com/krakerz/Fukidashi-Server/releases) and unpack it:
   ```sh
   tar xzf fukidashi-server-v*-macos-arm64.tar.gz
   cd fukidashi-server
   xattr -dr com.apple.quarantine .
   ```
2. Install for your user (puts binaries and `libwebgpu_dawn.dylib` in `~/Library/Application Support/fukidashi-server/app` and symlinks in `~/.local/bin`):
   ```sh
   ./install.sh
   ```
   Or run directly from the unpacked folder with `./fukidashi-server` (keep `libwebgpu_dawn.dylib` next to the binary).
3. To reach it from other devices on your LAN, allow incoming connections for `fukidashi-server` / TCP port `8790` in **System Settings → Network → Firewall** if enabled.

### KomaKit plugin (Android)

Each release includes `fukidashi-komakit-plugin-v<version>-release.apk`:

1. Download and install the `.apk` on your Android device.
2. In KomaKit, open **Settings → Plugins** and trust the plugin.
3. Set the Fukidashi Server address in the plugin settings.
4. Choose your display mode (KomaKit text overlay or server-rendered typeset) and toggle **Translate** in the reader toolbar.

## Building from source

### Server

Requires Rust 1.92 or newer:

```sh
# Linux default (WebGPU + system tray)
cargo build --release
# Copy libwebgpu_dawn.so (symlinked into target/release) alongside the binary:
cp -L target/release/libwebgpu_dawn.so /path/to/install/

# Linux headless (WebGPU, no tray)
cargo build --release --no-default-features --features webgpu

# CPU-only, no tray (single self-contained binary)
cargo build --release --no-default-features

# Windows (DirectML + system tray; ort does not bundle WebGPU + DirectML together on Windows)
cargo build --release --no-default-features --features tray

# macOS (Apple Silicon: WebGPU/Metal + CoreML + menu-bar tray)
cargo build --release
cp -L target/release/libwebgpu_dawn.dylib /path/to/install/

# Optional NVIDIA CUDA provider (not picked by `--device auto`)
cargo build --release --features cuda
```

### KomaKit plugin APK

```sh
git submodule update --init --recursive
cd komakit-fukidashi
./gradlew :app:distApk
```

## Usage

Start the server (downloads and verifies models on first run, then listens on `0.0.0.0:8790`):

```sh
fukidashi-server
```

Open `http://127.0.0.1:8790/settings` in a browser on the same PC to configure settings, or pass `--headless` / `serve` to run without a tray icon.

### CLI commands and flags

```text
fukidashi-server [OPTIONS] [COMMAND]
  serve                         Run without a system tray icon
  tray                          Run with a system tray icon (default when built with `tray`)
  models fetch                  Only download and verify the ONNX models

fukidashi-tray [OPTIONS]        Same as `fukidashi-server tray`, no console window on Windows
```

Options:
- `--device auto|webgpu|directml|coreml|cpu|cuda` — Execution provider (default `auto`).
- `--listen ADDR` — Listen address (default `0.0.0.0:8790`).
- `--models-dir DIR` — Model storage directory.
- `--cache-dir DIR` — Result cache directory.
- `--cache-max-mb N` — Cache size cap in MB (default `2048`).
- `--threads N` — CPU intra-op threads (default: half the logical CPUs).
- `--allow-public` — Accept clients outside private/LAN IP ranges.
- `--inpaint` — Enable LaMa text erasure over textured backgrounds (GPU only; downloads 109 MB model).
- `--inpaint-dilate N` — Extra dilation around detected text masks when inpainting (`0–16` px, default `3`).
- `--classifier-model FILE` — Path to `region-classifier.onnx` (~3.26 MB fp16; auto-detected from `assets/models/region-classifier.onnx` by default).
- `--offline` — Never download models; fail if any required model is missing.
- `--config FILE` — Path to `config.toml`.
- `--headless` — Run without a system tray icon.

### System tray

In tray mode (`fukidashi-server tray` or `fukidashi-tray`), the menu provides:
- Status summary (queued pages / pages read)
- **Open settings** (opens `http://127.0.0.1:8790/settings`)
- **Pause OCR** / **Resume OCR**
- **Start with system** (writes `~/.config/autostart/fukidashi-server.desktop` on Linux, a Windows `Run` registry entry, or a `~/Library/LaunchAgents/rie_zel.fukidashi-server.plist` LaunchAgent on macOS)
- **Check for updates** (and **Update to `<version>`** / **Restart to `<version>`** when an update is available on installed release builds)
- **Restart server** (shows `(settings pending)` when restart-required settings were saved)
- **Open log folder**
- **Quit**

### Settings page and configuration

Settings load in order: built-in defaults → `config.toml` → CLI flags. Default `config.toml` locations:
- Linux: `~/.config/fukidashi-server/config.toml` (or `$XDG_CONFIG_HOME/fukidashi-server/config.toml`)
- Windows: `%APPDATA%\fukidashi-server\config\config.toml`
- macOS: `~/Library/Application Support/fukidashi-server/config.toml`

`http://127.0.0.1:8790/settings` is served only to the local machine (other peers receive `403`). It shows queue status, pages read, and cache usage; lets you pause OCR, clear the cache, check/install updates, and edit `config.toml` while preserving comments.
- **Applied immediately:** `cache_max_mb`, `allow_public`, `allowed_lrr_servers`, `skip_sfx_inpaint`, translation defaults, and layout tuning keys.
- **Require restart:** `listen`, `device`, `models_dir`, `inpaint`, `inpaint_dilate`, `classifier_model` (the page marks these and shows a **Restart server** banner button when saved).

Core `config.toml` keys: `listen`, `device`, `models_dir`, `cache_dir`, `cache_max_mb`, `allow_public`, `fetch_concurrency`, `translate_concurrency`, `job_idle_minutes`, `threads`, `ort_opt_level`, `ort_cache_optimized`, `ort_parallel_load`, `ort_memory_pattern`, `webgpu_graph_capture`, `webgpu_validation`, `mocr_batch_size`, `inpaint`, `inpaint_dilate`, `classifier_model`, `skip_sfx_inpaint`, `check_updates`, `allowed_lrr_servers` (list of allowed LANraragi base URLs; empty = any). See [Translated pages](#translated-pages) for translation and layout keys.

### Logs

- **`serve` / `--headless`:** Logs to stderr (`RUST_LOG=fukidashi_server=debug` for verbose logs).
- **`tray`:** Also writes daily-rotated log files (`fukidashi-server.YYYY-MM-DD.log`, 7 days kept, panics included) to `~/.local/share/fukidashi-server/logs` (Linux), `%LOCALAPPDATA%\fukidashi-server\data\logs` (Windows), or `~/Library/Application Support/fukidashi-server/logs` (macOS).

### Systemd user service (Linux)

Example `~/.config/systemd/user/fukidashi-server.service` (adjust the binary path):

```ini
[Unit]
Description=Fukidashi Server

[Service]
ExecStart=%h/.local/bin/fukidashi-server serve
Restart=on-failure

[Install]
WantedBy=default.target
```

Enable and start with `systemctl --user enable --now fukidashi-server`.

### GPU and benchmarks

`--device auto` tries, in order: WebGPU (Vulkan on Linux, Direct3D 12 on Windows, Metal on macOS), DirectML on Windows or CoreML on macOS, then CPU. Providers that fail to initialize are skipped with a warning (passing `--device webgpu` explicitly fails instead). `GET /v1/health` reports the active provider.

Measured on an AMD RX 9070 XT (Linux, Vulkan/RADV): ~0.4–0.9 s per page; CPU (16 threads): ~1.3 s per page.

### Concurrency and parallelism

- **Page fetching:** `fetch_concurrency` downloads up to `3` pages in parallel from LANraragi by default (`1–32` in `config.toml` or `/settings`).
- **OCR & inpainting:** ONNX inference (`comic-text-detector`, `manga-ocr`, `detector-v4-s_int8`, and `lama-manga`) runs **1 page at a time** behind a lock so GPU sessions stay contention-free.
- **Translation:** `translate_concurrency` translates up to `2` pages concurrently by default (`1–32` in `config.toml` or `/settings`); within an `openai` page translation, all bubbles are sent as one batch first, with up to **2 concurrent** per-segment fallback requests if any bubbles are missed.
- **Render-ahead:** Up to `render_ahead` upcoming pages (`3` by default, max `10`, `0` = off) are cleaned, translated, and typeset **1 page at a time** in the background, pausing whenever a foreground reader request is waiting.

### Inpainting

Opt-in (`inpaint = true` in `config.toml`, `--inpaint`, or `/settings`; requires a restart). Downloads `lama-manga` (fp16, 109 MB, SHA-256 pinned) into `models_dir` and runs only on a GPU (`webgpu`, `directml`, `coreml`, `cuda`). On CPU, the server logs a warning and leaves inpainting disabled. Regions on textured backgrounds get an on-demand clean patch (~0.2 s per region on WebGPU), cached alongside OCR results; plain bubbles are left for the client or typesetter to fill flat. Set `skip_sfx_inpaint = true` to preserve hand-drawn SFX when inpainting.

### Region classifier

The bundled `assets/models/region-classifier.onnx` (~3.26 MB fp16) is auto-detected by default (override with `--classifier-model` or `classifier_model`). It classifies regions to drive SFX art styling and shout cap behavior. An optional training toolkit is available in `tools/region-classifier/` (`./tools/region-classifier/train.sh`).

### Cache

Results are stored under `<cache_dir>/v<ocr_version>/<hash>/`:
- `<index>.json` — OCR result
- `<index>.clean<n>.json` — inpainted patches (`<n>` = `inpaint_version`)
- `<index>.tr<n>_<key>.json` — translated texts
- `<index>.r<n>_<key>.<ext>` — rendered images

The book folder name is a hash of the LANraragi URL and archive ID (the API key is never stored or hashed). If a book's page count changes, its cache is dropped. Above `cache_max_mb`, the least recently modified books are evicted.

## API Reference

JSON, `snake_case`. Errors use `{ "error": "<code>", "message": "..." }` with codes: `bad_request` (400), `lrr_unauthorized` (401), `forbidden` (403, peer outside LAN), `lrr_not_allowed` (403, server not in `allowed_lrr_servers`), `not_local` (403, settings endpoints from another host), `archive_not_found` / `job_not_found` / `image_not_found` / `render_unavailable` (404), `render_profile_missing` (409), `unsupported_image` (415), `translate_rate_limited` (429), `internal` / `config_file` (500), `lrr_unreachable` / `translate_failed` / `font_unavailable` (502), `busy` / `paused` (503).

| Endpoint | Purpose |
|---|---|
| `GET /v1/health` | `{name, version, ocr_version, device, queue, paused, inpaint, inpaint_version, render, render_version, typesetter_version, render_ahead, image_translate, translate_version}` |
| `POST /v1/books` | Body `{lrr_url, archive_id, page, api_key}` (`api_key` optional, memory-only) + optional `render` object. Returns `{job_id, pages, ocr_version, done}` (plus `render` when active). Idempotent per server + archive. |
| `GET /v1/books/{job_id}/pages/{index}?wait=0..30&prefetch=1` | `200` page result, or prioritizes `index` (unless `prefetch=1`) and waits up to `wait` s, then `202 {status: "pending", position}`. |
| `GET /v1/books/{job_id}/pages/{index}/clean?wait=0..30&prefetch=1` | `200 {index, inpaint_version, patches: [{id, box: [l, t, r, b], png}]}` for textured-background regions. `404 inpaint_disabled` when inpainting is off. |
| `GET /v1/books/{job_id}/pages/{index}/rendered?wait=0..30&prefetch=1&format=jpeg\|webp\|png&lang=xx` | Cleaned, translated, and typeset page image (`jpeg` q90 default, lossless `webp`) with `ETag` (`If-None-Match` → `304`) and `X-Fukidashi-Render-Version`. `202` while pending. |
| `GET /v1/books/{job_id}/pages/{index}/translated?wait=0..30&prefetch=1&lang=xx` | `200 {index, lang, engine, texts: {"<region id>": "text"}, partial}`. Works without inpainting. |
| `GET /v1/fonts` | `[{name, family, scripts, bundled, downloaded, size_bytes}]` for `style.font`. |
| `GET /v1/books/{job_id}/pages?since=<seq>&wait=0..30` | `{seq, done, total, pages: [...]}` for pages finished after `seq`. |
| `POST /v1/ocr/image` | Multipart field `image` (up to 25 MB): single page (`index` 0), cached by byte SHA-256. |
| `POST /v1/images/translate?wait=0..30&clean=0\|1&rendered=0\|1` | Translate one uploaded image without LANraragi (see [Single images](#single-images)). |
| `GET /v1/images/{image_id}/translated?wait=&clean=&rendered=` | Fetch single-image translation result by `image_id`. |
| `GET /v1/images/{image_id}/rendered?wait=0..30&format=jpeg\|webp\|png` | Full rendered page for a single-image upload, with `ETag` / `304` and `202`. |
| `GET /v1/settings`, `PUT /v1/settings` | Settings page data and update (local host only). |
| `POST /v1/settings/clear-cache` | Deletes all cached results, returns `{freed_bytes}` (local host only). |
| `POST /v1/settings/pause` | Body `{paused: bool}`: pause or resume OCR (local host only). |
| `POST /v1/settings/restart` | Restart the server process (local host only). |
| `GET /v1/settings/update`, `POST /v1/settings/update` | Query update status or trigger `{action: "check" \| "install" \| "restart"}` (local host only). |

### Page result

```json
{
  "index": 5,
  "w": 1280,
  "h": 1817,
  "ocr_version": 3,
  "ms": 640,
  "regions": [
    {
      "id": 1,
      "box": [100, 200, 180, 340],
      "vertical": true,
      "text": "...",
      "conf": 0.91,
      "lines": [[110, 210, 170, 330]],
      "mask": { "w": 31, "h": 74, "png": "<base64>" }
    }
  ],
  "error": null
}
```

Boxes are in pixels of the decoded page (`w` × `h`); `id` is 1-based reading order. `mask` (omitted if no text pixels were found) is an 8-bit grayscale PNG scaled to `box`. Failed pages set `error` (`unsupported_image`, `lrr_unreachable`, `lrr_unauthorized`, `page_not_found`, `internal`) with no `regions` and are not cached.

### Translated pages

Open a book with an optional `render` object (omitted fields fall back to `config.toml` defaults) and request `/rendered`:

```json
"render": {
  "source_lang": "ja",
  "target_lang": "en",
  "translator": {
    "kind": "openai",
    "base_url": "http://192.168.1.10:1234",
    "model": "plamo-2-translate",
    "prompt_style": "plamo",
    "json_mode": false,
    "disable_thinking": true,
    "unload_other_models": false,
    "timeout_s": 20,
    "api_key": "sk-..."
  },
  "style": {
    "font": "comic-neue-bold",
    "text_color": "#000000",
    "stroke_color": "#ffffff",
    "stroke_width": 0.07,
    "art_text_color": "#ffffff",
    "font_scale": 1.0,
    "art_font_scale": 1.0,
    "min_size_px": null,
    "max_size_px": null,
    "line_spacing": 1.1,
    "uppercase": true
  },
  "skip_outside_bubbles": false,
  "use_context": true,
  "glossary": [["先輩", "senpai"]]
}
```

- `kind` is `google_web`, `bing_web`, `deepl_web`, or `openai` (`prompt_style`: `plamo`, `gemma`, `index`, or `chat_json`; auto-detected from the model name when omitted). Unknown fields inside `render` are rejected. Omitting `text_color` uses the original ink colour.
- Re-opening a book without `render` keeps its profile; an object replaces it; `"render": null` removes it.
- Rendering requires inpainting (`404 render_unavailable` otherwise). Translated texts and rendered images are cached separately so style changes re-render without re-translating.
- `render_ahead` (default `3`, max `10`, `0` = off) renders upcoming pages at low priority while no reader request is waiting.
- Built-in fonts: Comic Neue (default) and Noto Sans (SIL OFL 1.1, licences in `assets/fonts/`). CJK and Thai targets download Noto Sans CJK / Thai on first use into `<models_dir>/fonts/` (returning `202` until ready, or `502 font_unavailable` on download failure).
- **Translation config keys:** `render_cache` (`true`), `translate_backend` (`google_web`), `translate_target` (`en`), `translate_concurrency` (`2`), `openai_base_url`, `openai_model`, `openai_prompt_style`, `openai_api_key`, `allow_client_translator` (`true`), `render_ahead` (`3`).
- **Recommended local translation models** (for `kind = "openai"` via LM Studio, `llama.cpp`, etc.):
  - [`pfnet/plamo-3-translate-2b-GGUF`](https://huggingface.co/pfnet/plamo-3-translate-2b-GGUF) — uses `prompt_style = "plamo"` (auto-detected when the model name contains `plamo`).
  - [`17slever17/translate-gemma-4-sub-e2b-GGUF`](https://huggingface.co/17slever17/translate-gemma-4-sub-e2b-GGUF) — uses `prompt_style = "gemma"` (auto-detected when the model name contains `gemma`).
- **Layout tuning keys (floats unless noted):** `split_bubbles` (`true`), `split_waist_ratio` (`0.75`, `0.40–0.90`), `split_min_lobe` (`0.25`, `0.10–0.45`), `bubble_color_tolerance` (`26`, `8–60`, int), `bubble_seal_gap` (`1`, `0–3`, int), `bubble_border_inset` (`4`, `0–16`, int), `bubble_leak_area_max` (`14.0`, `4.0–40.0`), `bubble_outside_min` (`0.15`, `0.0–1.0`), `room_max_aspect` (`0.75`, `0.30–1.50`), `room_clean` (`0.97`, `0.80–1.00`), `text_padding` (`0.06`, `0.0–0.20`), `text_vertical_min_aspect` (`0.75`, `0.30–1.50`), `text_art_grow` (`0.10`, `0.0–0.50`), `text_bubble_grow_limit` (`1.3`, `1.0–2.0`), `text_art_max_factor` (`1.6`, `1.0–3.0`).

### Single images

For clients without LANraragi (e.g., the KomaKit plugin): `POST /v1/images/translate` accepts multipart `image` (up to 25 MB, required), `render` (optional JSON), and `context` (optional previous-page source text), with query params `wait` (`0–30`), `clean=1`, and `rendered=1`.

```json
{
  "image_id": "<64 hex>",
  "w": 1280,
  "h": 1817,
  "lang": "en",
  "engine": "openai",
  "partial": false,
  "regions": [{ "id": 1, "box": [100, 200, 180, 340], "text": "...", "translated": "..." }],
  "patches": [{ "id": 1, "box": [100, 200, 180, 340], "png": "<base64>" }],
  "rendered": [{ "id": 1, "box": [100, 200, 180, 340], "png": "<base64>" }]
}
```

`image_id` is the SHA-256 of the image bytes, translation settings, style, and context. Concurrent identical uploads share one run; if `wait` expires (`202 {status: "pending", image_id, position}`), poll `GET /v1/images/{image_id}/translated`.

## FAQ

**Which GPUs are supported?**
AMD, Intel, and NVIDIA GPUs work out of the box via WebGPU/Vulkan on Linux and DirectML on Windows, and Apple Silicon Macs run via WebGPU/Metal and CoreML. An optional CUDA build (`--features cuda`) is also available for NVIDIA.

**Can I expose Fukidashi Server to the internet?**
No—the server has no authentication. By default it only accepts loopback, private LAN (`192.168/16`, `10/8`, `172.16/12`), link-local, CGNAT (`100.64/10`), and IPv6 ULA/link-local peers. On untrusted LANs, set `allow_client_translator = false` and keep any `openai_api_key` in `config.toml` on the server.

**Why does `localhost` in a client's LLM `base_url` fail from my phone?**
Fukidashi Server calls the LLM on behalf of the client, so `localhost` refers to the PC running Fukidashi Server, not the phone.

**What is the difference between BunkoRead and KomaKit support?**
BunkoRead connects to LANraragi via `/v1/books` for whole-book read-ahead caching. KomaKit uses the Android plugin APK against `/v1/images/translate` for standalone single-page translation.

**What licences apply to the bundled fonts?**
Comic Neue (Craig Rozynski) and Noto Sans / Noto Sans CJK / Noto Sans Thai (Google / Noto Project Authors) are distributed under the SIL Open Font License 1.1; licence files are in `assets/fonts/`.

---

### Notes

Built and maintained with the help of AI.
