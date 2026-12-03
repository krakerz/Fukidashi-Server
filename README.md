# Fukidashi Server

A manga OCR server: [comic-text-detector](https://github.com/dmMaze/comic-text-detector)
finds the speech bubbles and [manga-ocr](https://github.com/kha-white/manga-ocr)
reads them. Inference runs on the GPU through WebGPU/Vulkan (AMD, Intel and
NVIDIA) and falls back to the CPU. [BunkoRead](https://github.com/krakerz/BunkoRead) is the first client.

It runs on a PC in your network, reads whole
[LANraragi](https://github.com/Difegue/LANraragi) books ahead of the reader and
hands the client the speech bubbles (box, reading order, vertical or
horizontal, Japanese text).

Models: [comic-text-detector](https://github.com/dmMaze/comic-text-detector)
(bubble and text-line detection) and
[manga-ocr](https://github.com/kha-white/manga-ocr) (recognition), as ONNX
exports (Apache-2.0) from Hugging Face. They are downloaded on first start
(about 555 MB) and checked against pinned sha256 sums.

## Run

```text
fukidashi-server [serve] [--device auto|webgpu|directml|cpu|cuda]
                  [--listen 0.0.0.0:8790] [--models-dir DIR] [--cache-dir DIR]
                  [--cache-max-mb 2048] [--threads N] [--allow-public]
                  [--offline] [--config FILE]
fukidashi-server models fetch      # only download and verify the models
```

Settings come from built-in defaults, then `config.toml` in the user config
directory (or `--config`), then flags. Keys: `listen`, `device`, `models_dir`,
`cache_dir`, `cache_max_mb`, `allow_public`, `fetch_concurrency`,
`job_idle_minutes`, `threads`. Models and cache default to the user data and
cache directories; set `--models-dir` to keep them elsewhere. `--offline`
never downloads and fails if a model is missing.

Open TCP port 8790 on the PC's firewall for your LAN. The server only answers
loopback, private (192.168/16, 10/8, 172.16/12), link-local, CGNAT
(100.64/10) and IPv6 ULA / link-local peers unless you pass `--allow-public`.
Do not expose it to the internet: it has no login.

Logs go to stderr; `RUST_LOG=fukidashi_server=debug` for more.

## GPU

`--device auto` tries, in order: WebGPU (through Dawn: Vulkan on Linux, so AMD,
Intel and NVIDIA all work; Direct3D 12 on Windows; Metal on macOS), DirectML on
Windows, then the CPU. `health` reports the provider that is in use. A provider
that cannot start is skipped with a warning (an explicit `--device webgpu`
fails instead). There is no NVIDIA-only path in the default build; CUDA needs
`cargo build --features cuda` and `--device cuda`.

Measured on an AMD RX 9070 XT (Linux, Vulkan/RADV): about 0.4 to 0.9 s per
page, CPU about 1.3 s per page (16 threads).

### Files next to the binary

- A WebGPU build (the default) needs `libwebgpu_dawn.so` (12 MB) in the same
  folder as `fukidashi-server`. The binary looks there (`$ORIGIN` runpath), so
  copying both files together is enough. After `cargo build --release` it is
  at `target/release/libwebgpu_dawn.so` (a link into the build cache: copy it
  with `cp -L`). The system Vulkan loader must be installed.
- `cargo build --release --no-default-features` makes a CPU-only build: one
  self-contained file (about 33 MB), no extra libraries.
- Windows (DirectML, WebGPU on Direct3D 12) and macOS builds are not tested yet.

## API

JSON, `snake_case`. Errors: `{ "error": "<code>", "message": "..." }` with
`bad_request` (400), `lrr_unauthorized` (401),
`archive_not_found` / `job_not_found` (404), `unsupported_image` (415),
`lrr_unreachable` (502), `busy` (503), `internal` (500), `forbidden` (403,
peer outside the LAN).

| Endpoint | Purpose |
|---|---|
| `GET /v1/health` | `{name, version, ocr_version, device, queue}` |
| `POST /v1/books` | body `{lrr_url, archive_id, page, api_key}` (`api_key` optional, kept in memory only). Returns `{job_id, pages, ocr_version, done}`. Idempotent per server + archive: re-focuses the job on `page` and retries failed pages. |
| `GET /v1/books/{job_id}/pages/{index}?wait=0..30&prefetch=1` | `200` page result when ready, else bumps the page to the front of the queue (the newest such request wins; older ones fall back to read-ahead) and waits up to `wait` s, then `202 {status: "pending", position}`. With `prefetch=1` (or `true`) the request is speculative: it never takes the front or demotes the page being read, the page just stays at read-ahead priority. `404 job_not_found` after a restart: post the book again. |
| `GET /v1/books/{job_id}/pages?since=<seq>&wait=0..30` | `{seq, done, total, pages: [...]}`: pages finished after `seq` (pages that were already cached count as finished when the job opens). Waits when there are none. |
| `POST /v1/ocr/image` | multipart field `image` (up to 25 MB): one page, `index` 0, `200` result or `415 unsupported_image`. Cached by the sha256 of the bytes. |

Page result:

```json
{ "index": 5, "w": 1280, "h": 1817, "ocr_version": 2, "ms": 640,
  "regions": [ { "id": 1, "box": [l, t, r, b], "vertical": true,
                 "text": "...", "conf": 0.91, "lines": [[l, t, r, b]] } ],
  "error": null }
```

Boxes are in pixels of the decoded LANraragi page (`w` x `h`); `id` is the
reading order from 1. A page that failed has `error` set (`unsupported_image`,
`lrr_unreachable`, `lrr_unauthorized`, `page_not_found`, `internal`), no
regions, and is not cached. `index` is the position in LANraragi's
`/api/archives/{id}/files` list, 0-based.

## Cache

`<cache_dir>/v<ocr_version>/<hash>/<index>.json`. The folder name is a hash of
the LANraragi URL and the archive id; the API key is never part of it or
stored. When a book's page count changes its cache is dropped. Above
`cache_max_mb` the least recently modified books are deleted. Bumping
`OCR_VERSION` (models or processing changed) starts a fresh cache.

## Run as a user service (Linux)

Example `~/.config/systemd/user/fukidashi-server.service` (adjust the path):

```ini
[Unit]
Description=Fukidashi Server

[Service]
ExecStart=%h/bin/fukidashi-server serve
Restart=on-failure

[Install]
WantedBy=default.target
```

`systemctl --user enable --now fukidashi-server`.

## Development

```text
cargo fmt --check
cargo clippy --all-targets -- -D warnings      # and with --no-default-features
cargo test
FUKIDASHI_SERVER_MODELS=<dir> FUKIDASHI_SERVER_PAGE=<image> cargo test --release -- --ignored
cargo run --release --example bench -- --device auto --models <dir> --pages <dir> --out <dir>
python3 -I bench/score.py <bench out dir>      # accuracy against bench/gt.py
```

`<dir>` for models holds `ctd/comic-text-detector.onnx` and
`mocr/{encoder_model,decoder_model}.onnx` + `mocr/vocab.txt` (what
`models fetch` writes). The decoder uses beam search (4 beams, 3-gram ban,
length penalty 2.0) like the reference implementation.
