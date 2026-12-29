# Changelog

## [0.23.1] — 2026-12-29

### Fixed
- Linux system tray icon and old server instance no longer linger and overlap menus after restarting or updating from the tray: `ksni` now unregisters immediately on shutdown, HTTP graceful drain is capped at 3 seconds so idle keep-alive connections cannot keep the old process alive, and the Tokio runtime shuts down with a bounded timeout.

## [0.23.0] — 2026-12-29

### Added
- macOS Apple Silicon (`aarch64-apple-darwin`) server release bundle (`fukidashi-server-v*-macos-arm64.tar.gz`) with WebGPU (Metal) and CoreML GPU acceleration (`--device coreml`), menu-bar tray icon, LaunchAgent autostart, and signed in-app self-update.

## [0.22.0] — 2026-12-29

### Added
- KomaKit plugin (`komakit-fukidashi`) now forwards `partial` page translation status via `komakit-plugin-api` v0.5.0 (`OverlayResult.partial`) so partially failed pages are included when retrying failed pages in KomaKit.

### Fixed
- Soft-glow speech bubbles with off-white background medians no longer collapse into narrow degenerate slivers or miss horizontal glow room over halftone shading, preventing tiny, vertically shifted translated text.

## [0.21.0] — 2026-12-27

### Added
- Auto-fetching OpenAI-compatible model dropdown in `/settings` (with always-visible refresh, connection status, and `POST /v1/settings/models` support for unsaved URLs/keys and custom prefixes).
- Configurable priority-ordered translation fallbacks (`[[translate_fallbacks]]`) in `config.toml` and `/settings` with add/delete controls and per-fallback OpenAI model pickers.
- Per-API translator circuit breaker with independent cooldown timers (`translate_fail_threshold`, `translate_cooldown_minutes`) in `config.toml` and `/settings` so down endpoints are skipped during cooldown instead of spamming errors.

### Changed
- Redesigned `/settings` into a dark-only warm sumi-charcoal interface with a full-height sidebar, constant-height Stage header with a live pipeline panel, equal-height multi-hue Status cards, and flat standalone settings rows.

## [0.20.0] — 2026-12-27

### Added
- KomaKit plugin desktop platform support (`android,desktop`), updated to `komakit-plugin-api` v0.4.0 using `PluginContext` and `PluginImages`.

## [0.19.0] — 2026-12-15

### Added
- `translate_ttl` setting (`0–86400` s) in `config.toml` and `/settings`, plus a filtered model dropdown in `/settings` backed by `/v1/settings/models`.

### Changed
- Noisy `ort::logging` startup warnings are suppressed by default.

## [0.18.0] — 2026-12-15

### Added
- `translate_concurrency` setting (`1–32`, default `2`) in `config.toml` and `/settings` to control concurrent page translations.
- ONNX Runtime and WebGPU tuning settings (`ort_opt_level`, `ort_cache_optimized`, `ort_parallel_load`, `ort_memory_pattern`, `webgpu_graph_capture`, `webgpu_validation`, `mocr_batch_size`) in `config.toml` and `/settings`, with parallel session loading and batched `manga-ocr` encoding.

### Changed
- Routine HTTP request logs, per-session execution provider registration logs, and intermediate clean-patch logs now emit at `debug` level instead of `info`.

### Fixed
- Inpainting now closes enclosed pockets inside white-filled SFX strokes and expands into solid white text halos on dark or screentone backgrounds.
- Numbered translation parsing now accepts unprefixed replies for single-segment requests, and punctuation-only segments are no longer rejected as untranslated Japanese.

## [0.17.2] — 2026-12-15

### Fixed
- Upload clean-patch cache now keys on `skip_sfx_inpaint` and clears on `force=1` so toggling SFX inpainting or forcing re-translation never returns stale patches.
- Bubble-contour text placement clamps within the bubble height and no longer shrinks non-brush SFX inside closed speech bubbles.
- `fill_enclosed_holes` in bubble tracing is scoped to the text bounding box to avoid filling interior drawings, and the OpenAI translator retries segments returned in untranslated Japanese.

## [0.17.1] — 2026-12-14

### Fixed
- Hand-drawn `brush_sfx` regions are no longer inpainted or overwritten when `skip_sfx_inpaint` is enabled, even if a bubble is traced around them.

## [0.17.0] — 2026-12-14

### Added
- Landing page at `/` and toggleable remote settings access (`settings_allow_remote`, `settings_allowed_ips` IP/CIDR whitelist, local-only by default).

## [0.16.0] — 2026-12-14

### Added
- Single-page re-translate support (`forceRefresh` in the KomaKit plugin and `force=1` cache bypass on `POST /v1/images/translate`).

## [0.15.0] — 2026-12-14

### Added
- `prefetch_chapter` setting and `ReadingSessionHook` chapter-scoped request cancellation in the KomaKit Fukidashi plugin.

## [0.14.1] — 2026-12-14

### Fixed
- Unknown keys in `config.toml` are ignored on startup instead of preventing the server from starting.

## [0.14.0] — 2026-12-14

### Added
- `system_ui` and `credit` region roles plus `whisper` and `handwritten` styles in the region classifier (with v1 ONNX model compatibility).
- Configurable `[region_roles.*]`, `[region_styles.*]`, and `[role_styles.*]` overrides in `config.toml` to control per-class translation, cleaning, and typesetting style.
- Progress bar, page count, pre-OCR hash resume, and `--workers` concurrency in `tools/region-classifier/dump_crops.py`.

## [0.13.0] — 2026-12-14

### Added
- Live server log viewer tab in the Web Settings UI backed by `GET /v1/settings/logs`.
- Daily-rotated file logging (max 7 log files) in `serve` mode as well as tray mode.
- `tools/region-classifier/dump_crops.sh` wrapper to convert a manga directory into classifier dataset crops.

### Changed
- KomaKit plugin defaults to `Server typeset` look instead of `KomaKit text`.

## [0.12.0] — 2026-12-14

### Added
- `text_font_size_aware` layout setting to cap each bubble's typeset font size at the raw source text size deduced from its detected lines (shrinking only when needed to fit).
- `text_fill_bubble` layout setting to grow text to fill each speech bubble as much as possible while leaving text outside bubbles (such as SFX) at its normal capped size.
- `openai_prompt_style` setting (`auto`, `plamo`, `index`, `gemma`, `generic`) with model-name auto-detection and dedicated `index` (numbered lines) and `gemma` (Gemma / TranslateGemma) prompt strategies.
- `flat_bubble_cleanup` setting (enabled by default) to fill uniform light speech bubbles directly with their sampled background colour instead of neural inpainting, avoiding leftover specks.

### Changed
- Retrained bundled `region-classifier.onnx` on 10,590 labeled manga region crops across all 4 heads (`role`, `style`, `split`, `placement`).

### Fixed
- Multiple text blocks sharing a bubble or overlapping bubbles are split at their midpoint instead of rendering on top of each other, including when their original detection boxes touch or overlap.
- Compound words with hyphens, em-dashes, en-dashes, or slashes now wrap across lines and tall boxes allow up to 24 lines instead of shrinking text to fit an unbreakable compound token.

## [0.11.0] — 2026-12-14

### Added
- RT-DETRv2 speech-bubble and text-block detector (`bubble/detector-v4-s_int8.onnx`, Apache-2.0) to split merged multi-bubble CTD blocks before OCR and clamp/recover bubble bounds when hand-drawn strokes cross bubble borders.
- Crop-level split (`single`/`split_v`/`split_h`) and placement (`inside_bubble`/`leaked_or_clipped`/`borderless`) heads in `tools/region-classifier/` and `OnnxRegionClassifier`.

### Changed
- Skip regions whose OCR text is already in the target language (conservative script check for `en`, `ja`, `ko`, `ru`) before calling the translator, and skip inpainting and typesetting for any region whose translation is empty or identical to the source text (trimmed, case-insensitive).

### Fixed
- Keep vertical bubble typesetting inside the inscribed `bubble` rectangle instead of widening to the axis-aligned `outline`, preventing text from clipping past curved oval walls and notched panel edges.
- Compute each joined-bubble lobe's inscribed rectangle from its own assigned lines, add aspect-aware scoring and low-fill-density / fallback-overlap leak guards, and reject lobe splits whose `rect` covers less than 50% of the lobe's text box.
- Prefer higher text-box coverage in the `best_inscribed_rect` fallback so tall tapered bubbles are not cramped into a small corner.
- Add contrast-guided halo expansion around dilated CTD masks on textured/floating text regions, pad `patch_box` in `compose_page`, and stop inpaint mask dilation at dark bubble/panel borders on light backgrounds.
- Skip typesetting `Sfx` regions when `skip_sfx_inpaint` is enabled so translated text is never drawn over un-erased Japanese SFX.
- Bump `OCR_VERSION` (11), `INPAINT_VERSION` (4), and `LayoutTypesetter::version` (9) to invalidate stale cached OCR, clean patches, and renders.

## [0.10.0] — 2026-12-13

### Added
- Optional ONNX region role/style classifier (`--classifier-model` / `classifier_model` and `skip_sfx_inpaint`) to classify regions as `dialogue`, `narration`, `sfx`, or `sign`, skip erasing SFX over artwork, and adjust typesetting style.
- Bundled `region-classifier.onnx` model with automatic detection when `classifier_model` is unset.
- `classifier_model` and live-applied `skip_sfx_inpaint` controls in the Settings web UI.
- Training and ONNX export toolkit under `tools/region-classifier/` (`dump_crops.py`, `label_vlm.py`, `train_export.py`) for building custom ~10 MB MobileNetV3-Small / ResNet-18 classifier models.

### Fixed
- Erase dilation hint in the Settings web UI now shows the actual default of 3 px.
- Open white page margins are no longer traced as speech bubbles, and widened vertical captions are clamped against sibling bubbles so margin text cannot overlap nearby speech bubbles.
- Server 5xx API errors are now logged with `tracing::error!`, and the KomaKit plugin retries transient 502/503/504 and network errors on `/v1/images/translate`.

## [0.9.1] — 2026-12-13

### Fixed
- Adjacent floating narration blocks no longer expand horizontally into each other and overlap.
- Text in narrow speech bubbles and split lobes stays inside the traced bubble outline instead of crossing borders.
- Tightened default inpainting mask dilation (`inpaint_dilate` default 3) to reduce smudging into surrounding artwork.

## [0.9.0] — 2026-12-13

### Added
- Restart server button in the settings page restart banner and in the system tray menu (outside of self-update).
- App icon for the KomaKit plugin APK.

## [0.8.1] — 2026-12-12

### Fixed
- Concave and side-by-side joined bubbles no longer let text cross curved borders or notches.
- Joined-bubble split now triggers on shallower waists (default waist ratio 0.75).
- KomaKit plugin no longer draws a fallback white rectangle behind secondary lobes of a split bubble.

## [0.8.0] — 2026-12-12

### Added
- Regions carry two optional layout fields: `outline` (bounds of the traced speech bubble) and `room` (for text without a bubble, the text box widened over plain background only).
- Joined speech bubbles get their translation split, one piece per bubble lobe: regions carry optional `lobes`, and translate responses add `parts` (`translated_parts` on the page JSON) next to the plain `texts`.
- Layout settings: bubble split, bubble tracing and text fitting knobs, in `config.toml` and on the settings page (15 keys, `split_*`, `bubble_*`, `room_*`, `text_*`; applied live).

### Changed
- Speech bubbles are traced properly: `bubble` now always contains the text box and covers the real bubble (tall, two-lobed, and panel-cut bubbles included), so translations fill the bubble instead of spilling over the art or getting squeezed. Pages are OCRed again once (OCR version 7) and re-rendered.

### Fixed
- KomaKit plugin: the "Server typeset" look shows the server's whole typeset text again; the plugin sent the `clean`/`rendered` options in the wrong place and cut the text at the original text box.
- Settings page: "Check now" and "Update to …" react on the first click (the page no longer gets the old state back and needs a second click).
- Settings page: after "Restart now" the page reloads by itself once the server is back.

## [0.7.1] — 2026-12-11

### Fixed
- KomaKit plugin: translated text in vertical bubbles is no longer stacked letter by letter.
- Server-typeset text in narrow vertical bubbles is no longer cut off: the text area widens instead of clipping letters.

## [0.7.0] — 2026-12-11

### Added
- Single-image translate and render endpoints for clients without LANraragi, e.g. the KomaKit plugin.
- KomaKit plugin APK (`fukidashi-komakit-plugin`) for live translation in KomaKit, attached to each release.

### Fixed
- Translated ellipses are tidied and no space is left before `!` or `?`.

## [0.6.0] — 2026-12-10

### Added
- Server-side translated page rendering: translate, clean and typeset pages, served from `/v1/books/{job_id}/pages/{index}/rendered`.
- Translation backends: public Google, Bing and DeepL web translators and OpenAI-compatible LLM APIs.
- Optional `render` profile in `POST /v1/books` for target language, translator and text style.
- `/translated` per-region texts endpoint and `/v1/fonts` font list.
- Pre-rendering of upcoming pages (`render_ahead`) and on-demand CJK/Thai font downloads.

## [0.5.1] — 2026-12-06

### Added
- Added `install.sh`, `uninstall.sh`, and `fukidashi-server.desktop` to the Linux release bundle.

## [0.5.0] — 2026-12-06

### Added
- Exposed `cache_dir`, `threads`, `fetch_concurrency`, and `job_idle_minutes` in `/v1/settings` and the settings web UI.
- Shipped `LUCIDE-LICENSE` alongside the settings UI Lucide icons.

### Changed
- Redesigned `/settings` into a compact, single-screen desktop grid and replaced permanent apply/restart field badges with conditional `"Restart needed"` indicators shown only when a restart is required.

## [0.4.0] — 2026-12-06

### Added
- In-app self-update from Ed25519-signed GitHub releases (`GET`/`POST /v1/settings/update`, Updates card in `/settings`, tray menu actions, `check_updates` setting, and CI `.sig` signing).

### Changed
- `fukidashi-server` now starts in system tray mode by default when built with `tray`; pass `--headless` or `fukidashi-server serve` for headless mode.

### Fixed
- Startup failures in tray mode (`fukidashi-server` and `fukidashi-tray`) are now logged and flushed to the log file before exiting.

## [0.3.0] — 2026-12-05

### Added
- `POST /v1/books/{job_id}/pages/{index}/clean` endpoint accepting per-region patch box, mask, and force-inpaint overrides for two-pass client layout workflows.
- `?force=true` query parameter on `GET /v1/books/{job_id}/pages/{index}/clean` to inpaint all detected regions including flat light bubbles.

### Fixed
- `POST /v1/books/{job_id}/pages/{index}/clean` with `force: true` dropping regions that had no detected text mask instead of deriving a contrast-based stroke mask.

## [0.2.0] — 2026-12-05

### Added
- Speech-bubble interior detection (`Region.bubble`) so clients can size translated text to the bubble instead of the tight text box (`OCR_VERSION` bumped to `6`).
- Configurable `inpaint_dilate` setting (`0`–`16` px, default `5`) via `config.toml`, `--inpaint-dilate`, and live in the settings page, with per-dilation clean-patch caching.

### Changed
- Redesigned the `/settings` web UI into a responsive two-column dashboard with live telemetry controls, inline Clear Cache confirmation, and a Discard/Save bar.
- Split `jobs` and `settings` into focused submodules and offloaded synchronous cache I/O from async worker threads.

### Fixed
- Duplicate-job race on concurrent `POST /v1/books` requests, memory/disk race on concurrent `PUT /v1/settings` updates, and temp-file collisions in atomic writes.
- Origin check for forwarding the LANraragi API key and response size caps on LANraragi fetches.
- Reachable panics on degenerate crop boxes or unexpected detector/recognizer tensor shapes.
- Windows system tray ghost icon on shutdown and Linux autostart disable removing the shared app icon.
- Speech-bubble bounds crossing balloon borders when a text box straddles the outline.

## [0.1.0] — 2026-12-03

### Added
- Manga OCR server: comic-text-detector finds the bubbles, manga-ocr reads them (Japanese), results come back as boxes, reading order, vertical flag and text.
- GPU inference through the ONNX Runtime WebGPU provider (Vulkan on AMD/Intel/NVIDIA, Direct3D 12 on Windows, Metal on macOS), DirectML on Windows, CPU fallback. `--device auto` picks the best one that works; CUDA is an optional, off-by-default build feature.
- HTTP API under `/v1`: health, open a LANraragi book, per-page long-poll, batch sync since a sequence number, upload a single image.
- Reads a whole book ahead of the reader, starting at the page being read (two pages ahead per one behind), downloading the next pages while the current one is recognised.
- Disk cache of results keyed by LANraragi URL, archive and OCR version, with a size cap.
- Models are downloaded on first run and verified by sha256.
- LAN-only guard (private ranges, loopback, link-local, CGNAT, IPv6 ULA); `--allow-public` to lift it.
- Settings page at /settings (this computer only): listen address, device, models folder, cache cap and usage with a Clear cache button, LAN guard, allowed LANraragi servers; saved to config.toml.
- allowed_lrr_servers config key limits which LANraragi servers books can come from.
- Pause/resume OCR without stopping the server.
- System tray (fukidashi-server tray): status, Open settings, Pause/Resume, Start with system, Quit.
- App and tray icon.
- `fukidashi-tray` program (same as `fukidashi-server tray`) that opens no console window on Windows; Start with system uses it.
- Tray mode writes a daily-rotated log file (last 7 kept, panics included); tray menu Open log folder; the settings page shows the log path.
- Release downloads: Linux tar.gz (WebGPU) and Windows zip (DirectML), each with an example config and install notes.
- Each region carries an optional `mask`: a small PNG of its text pixels, cut from the detector's text map; region boxes grow to take in glyph strokes the detector clipped.
- Opt-in inpainting (`inpaint`, `--inpaint`, settings page; GPU only): `GET /v1/books/{job_id}/pages/{index}/clean` returns text-erased patches for every region except flat light bubbles (dark, grey and textured backgrounds are inpainted), and `health` reports `inpaint` and `inpaint_version` (also in each `/clean` answer) for client patch caches.
- `examples/bench` benchmark and `bench/score.py` accuracy scoring.

### Fixed
- Text blocks lying 80% or more inside a larger block are dropped before recognition, so one bubble no longer comes back as two overlapping regions with repeated text.
- The newest page request wins: when the reader jumps (page slider scrub), only its latest request or book focus is read first; earlier still-queued requests fall back to ordinary read-ahead around the new page, and a waiting request whose client disconnected loses its priority. `GET …/pages/{i}?prefetch=1` marks a speculative request (next-page prefetch) that never demotes the page the reader is on.
- Text boxes now grow further at the end of their text (below a vertical column, right of a horizontal line: up to 24 seg px, was 12) to take in a trailing ♥, … or ！, so it is masked and inpainted with the text. OCR_VERSION is 5: cached results are redone.
