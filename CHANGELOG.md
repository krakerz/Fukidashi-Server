# Changelog

## [0.1.0] - Unreleased

### Added
- Manga OCR server: comic-text-detector finds the bubbles, manga-ocr reads them (Japanese), results come back as boxes, reading order, vertical flag and text.
- GPU inference through the ONNX Runtime WebGPU provider (Vulkan on AMD/Intel/NVIDIA, Direct3D 12 on Windows, Metal on macOS), DirectML on Windows, CPU fallback. `--device auto` picks the best one that works; CUDA is an optional, off-by-default build feature.
- HTTP API under `/v1`: health, open a LANraragi book, per-page long-poll, batch sync since a sequence number, upload a single image.
- Reads a whole book ahead of the reader, starting at the page being read (two pages ahead per one behind), downloading the next pages while the current one is recognised.
- Disk cache of results keyed by LANraragi URL, archive and OCR version, with a size cap.
- Models are downloaded on first run and verified by sha256.
- LAN-only guard (private ranges, loopback, link-local, CGNAT, IPv6 ULA); `--allow-public` to lift it.
- `examples/bench` benchmark and `bench/score.py` accuracy scoring.

### Fixed
- Text blocks lying 80% or more inside a larger block are dropped before recognition, so one bubble no longer comes back as two overlapping regions with repeated text.
- The newest page request wins: when the reader jumps (page slider scrub), only its latest request or book focus is read first; earlier still-queued requests fall back to ordinary read-ahead around the new page, and a waiting request whose client disconnected loses its priority. `GET …/pages/{i}?prefetch=1` marks a speculative request (next-page prefetch) that never demotes the page the reader is on.
