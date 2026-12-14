#!/usr/bin/env python3
"""Dump 1.5x context-padded manga region crops from FukidashiServer cache."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image

try:
    _BILINEAR = Image.Resampling.BILINEAR
except AttributeError:
    _BILINEAR = Image.BILINEAR  # type: ignore[attr-defined]


def compute_padded_crop_box(
    box: list[float] | tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    scale: float = 1.5,
) -> tuple[int, int, int, int] | None:
    """Expand [x1, y1, x2, y2] by `scale` around its center, clamped to page bounds."""
    if len(box) != 4:
        return None
    x1, y1, x2, y2 = (float(v) for v in box)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    half_w = (bw * scale) * 0.5
    half_h = (bh * scale) * 0.5

    left = max(0, int(round(cx - half_w)))
    top = max(0, int(round(cy - half_h)))
    right = min(img_w, int(round(cx + half_w)))
    bottom = min(img_h, int(round(cy + half_h)))

    if right <= left or bottom <= top:
        return None
    return (left, top, right, bottom)


def load_existing_ids(manifest_path: Path) -> set[str]:
    """Read already-dumped region IDs from an existing manifest.jsonl."""
    existing: set[str] = set()
    if not manifest_path.exists():
        return existing
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                rid = rec.get("id")
                if isinstance(rid, str):
                    existing.add(rid)
            except json.JSONDecodeError:
                continue
    return existing


def iter_cache_pages(cache_dir: Path) -> list[tuple[str, Path, Path]]:
    """Find (page_hash, image_path, json_path) pairs under <cache_dir>/v*/."""
    pages: list[tuple[str, Path, Path]] = []
    for version_dir in sorted(cache_dir.glob("v*")):
        if not version_dir.is_dir():
            continue
        images_dir = version_dir / "images"
        img_json_dir = version_dir / "img"
        if not images_dir.is_dir() or not img_json_dir.is_dir():
            continue
        for json_path in sorted(img_json_dir.glob("*.json")):
            page_hash = json_path.stem
            image_path = images_dir / page_hash / "image.bin"
            if image_path.is_file():
                pages.append((page_hash, image_path, json_path))
    return pages


def dump_crops(
    cache_dir: Path,
    out_dir: Path,
    limit: int = 0,
    resize_to: int | None = None,
) -> dict[str, int]:
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    existing_ids = load_existing_ids(manifest_path)
    pages = iter_cache_pages(cache_dir)

    stats = {
        "pages_found": len(pages),
        "pages_read": 0,
        "dumped": 0,
        "skipped_existing": 0,
        "skipped_invalid": 0,
        "total_manifest": len(existing_ids),
    }

    with manifest_path.open("a", encoding="utf-8") as mf:
        for page_hash, image_path, json_path in pages:
            if limit > 0 and stats["total_manifest"] >= limit:
                break

            try:
                data: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                print(f"warn: failed to read {json_path}: {exc}", file=sys.stderr)
                continue

            regions = data.get("regions")
            if not isinstance(regions, list) or not regions:
                continue

            try:
                img = Image.open(image_path).convert("RGB")
            except OSError as exc:
                print(f"warn: failed to open {image_path}: {exc}", file=sys.stderr)
                continue

            stats["pages_read"] += 1
            img_w, img_h = img.size

            for region in regions:
                if limit > 0 and stats["total_manifest"] >= limit:
                    break

                region_id = region.get("id")
                box = region.get("box")
                if region_id is None or not isinstance(box, list):
                    stats["skipped_invalid"] += 1
                    continue

                sample_id = f"{page_hash}_{region_id}"
                crop_rel = f"crops/{sample_id}.png"
                crop_abs = out_dir / crop_rel

                if sample_id in existing_ids and crop_abs.is_file():
                    stats["skipped_existing"] += 1
                    continue

                crop_box = compute_padded_crop_box(box, img_w, img_h, scale=1.5)
                if crop_box is None:
                    stats["skipped_invalid"] += 1
                    continue

                crop_img = img.crop(crop_box)
                if resize_to is not None and resize_to > 0:
                    crop_img = crop_img.resize((resize_to, resize_to), _BILINEAR)
                crop_img.save(crop_abs, format="PNG")

                record = {
                    "id": sample_id,
                    "crop": crop_rel,
                    "page_hash": page_hash,
                    "region_id": region_id,
                    "box": box,
                    "text": region.get("text", ""),
                    "has_bubble": bool(region.get("bubble")),
                    "vertical": bool(region.get("vertical", False)),
                }
                if sample_id not in existing_ids:
                    mf.write(json.dumps(record, ensure_ascii=False) + "\n")
                    existing_ids.add(sample_id)
                    stats["total_manifest"] += 1
                stats["dumped"] += 1

    return stats


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _multipart_ocr(server: str, fname: str, data: bytes, timeout: int = 120) -> dict[str, Any]:
    boundary = "----FukidashiDumpCropsBoundary7MA4YWxkTrZu0gW"
    ext = Path(fname).suffix.lower()
    ctype = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }.get(ext, "application/octet-stream")
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{fname}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{server.rstrip('/')}/v1/ocr/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _iter_raw_pages(raw_dir: Path, max_pages: int = 0):
    """Yield (label, bytes) for loose images and .cbz/.zip pages under raw_dir."""
    count = 0
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file():
            continue
        suf = path.suffix.lower()
        if suf in IMAGE_EXTS:
            yield path.name, path.read_bytes()
            count += 1
            if max_pages > 0 and count >= max_pages:
                return
        elif suf in {".cbz", ".zip"}:
            try:
                with zipfile.ZipFile(path, "r") as zf:
                    names = sorted(
                        n for n in zf.namelist()
                        if not n.endswith("/") and Path(n).suffix.lower() in IMAGE_EXTS
                    )
                    for name in names:
                        yield f"{path.stem}_{Path(name).name}", zf.read(name)
                        count += 1
                        if max_pages > 0 and count >= max_pages:
                            return
            except zipfile.BadZipFile:
                print(f"warn: skipping bad archive {path}", file=sys.stderr)


def dump_from_raw(
    raw_dir: Path,
    cache_dir: Path,
    out_dir: Path,
    server_url: str | None,
    fukidashi_bin: Path | None,
    limit: int = 0,
    resize_to: int | None = None,
    raw_pages: int = 0,
) -> dict[str, int]:
    """Run /v1/ocr/image on raw images / CBZ archives and append crops directly to out_dir."""
    proc: subprocess.Popen[bytes] | None = None
    if server_url is None:
        bin_path = fukidashi_bin
        if bin_path is None:
            for cand in (
                Path("target/release/fukidashi-server"),
                Path("target/debug/fukidashi-server"),
                shutil.which("fukidashi-server") and Path(shutil.which("fukidashi-server")),
            ):
                if cand and Path(cand).is_file():
                    bin_path = Path(cand)
                    break
        if bin_path is None or not bin_path.is_file():
            raise RuntimeError(
                "No --server given and fukidashi-server binary not found; pass --server or --fukidashi-bin"
            )
        cache_dir.mkdir(parents=True, exist_ok=True)
        server_url = "http://127.0.0.1:8793"
        proc = subprocess.Popen(
            [str(bin_path), "serve", "--listen", "127.0.0.1:8793", "--cache-dir", str(cache_dir)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"{server_url}/v1/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        else:
            proc.terminate()
            raise RuntimeError("Timed out waiting for temporary fukidashi-server on :8793")

    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    existing_ids = load_existing_ids(manifest_path)

    stats = {
        "raw_pages": 0,
        "dumped": 0,
        "skipped_existing": 0,
        "skipped_invalid": 0,
        "total_manifest": len(existing_ids),
    }

    try:
        with manifest_path.open("a", encoding="utf-8") as mf:
            for fname, data in _iter_raw_pages(raw_dir, max_pages=raw_pages):
                if limit > 0 and stats["total_manifest"] >= limit:
                    break
                try:
                    res = _multipart_ocr(server_url, fname, data)
                except Exception as exc:
                    print(f"warn: failed OCR on {fname}: {exc}", file=sys.stderr)
                    continue

                stats["raw_pages"] += 1
                page_hash = hashlib.sha256(data).hexdigest()[:16]
                try:
                    with Image.open(io.BytesIO(data)) as im:
                        img = im.convert("RGB")
                except Exception:
                    continue
                img_w, img_h = img.size

                for idx, region in enumerate(res.get("regions") or []):
                    if limit > 0 and stats["total_manifest"] >= limit:
                        break
                    box = region.get("box") or region.get("bbox")
                    region_id = region.get("id", idx)
                    if not isinstance(box, list) or len(box) != 4:
                        stats["skipped_invalid"] += 1
                        continue
                    sample_id = f"{page_hash}_{region_id}"
                    crop_rel = f"crops/{sample_id}.png"
                    crop_abs = out_dir / crop_rel
                    if sample_id in existing_ids and crop_abs.is_file():
                        stats["skipped_existing"] += 1
                        continue
                    crop_box = compute_padded_crop_box(box, img_w, img_h, scale=1.5)
                    if crop_box is None:
                        stats["skipped_invalid"] += 1
                        continue
                    crop_img = img.crop(crop_box)
                    if resize_to is not None and resize_to > 0:
                        crop_img = crop_img.resize((resize_to, resize_to), _BILINEAR)
                    crop_img.save(crop_abs, format="PNG")
                    record = {
                        "id": sample_id,
                        "crop": crop_rel,
                        "page_hash": page_hash,
                        "region_id": region_id,
                        "box": box,
                        "text": region.get("text", ""),
                        "has_bubble": bool(region.get("bubble")),
                        "vertical": bool(region.get("vertical", False)),
                    }
                    if sample_id not in existing_ids:
                        mf.write(json.dumps(record, ensure_ascii=False) + "\n")
                        existing_ids.add(sample_id)
                        stats["total_manifest"] += 1
                    stats["dumped"] += 1

                if stats["raw_pages"] % 25 == 0:
                    print(
                        f"  Raw progress: {stats['raw_pages']} pages, dumped={stats['dumped']}...",
                        flush=True,
                    )
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dump 1.5x context-padded region crops from FukidashiServer cache."
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("~/.cache/fukidashi-server"),
        help="Path to FukidashiServer cache root (default: ~/.cache/fukidashi-server)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./dataset"),
        help="Output dataset directory (default: ./dataset)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum total regions in manifest (0 = no limit)",
    )
    parser.add_argument(
        "--resize",
        type=int,
        default=0,
        help="Optional square resize (e.g. 160); 0 keeps native 1.5x crop resolution",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Optional directory of .cbz/.zip archives or raw images to OCR into --cache-dir first",
    )
    parser.add_argument(
        "--raw-pages",
        type=int,
        default=0,
        help="Maximum raw/CBZ pages to OCR when --raw-dir is set (0 = all)",
    )
    parser.add_argument(
        "--server",
        type=str,
        default=None,
        help="Running FukidashiServer URL for --raw-dir (if omitted, starts a temporary local server)",
    )
    parser.add_argument(
        "--fukidashi-bin",
        type=Path,
        default=None,
        help="Path to fukidashi-server binary when auto-starting for --raw-dir",
    )
    args = parser.parse_args()

    cache_dir = args.cache_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()

    if args.raw_dir is not None:
        raw_dir = args.raw_dir.expanduser().resolve()
        if not raw_dir.is_dir():
            print(f"error: raw directory not found: {raw_dir}", file=sys.stderr)
            return 1
        rstats = dump_from_raw(
            raw_dir=raw_dir,
            cache_dir=cache_dir,
            out_dir=out_dir,
            server_url=args.server,
            fukidashi_bin=args.fukidashi_bin.expanduser().resolve() if args.fukidashi_bin else None,
            limit=args.limit,
            resize_to=args.resize if args.resize > 0 else None,
            raw_pages=args.raw_pages,
        )
        print(
            f"Raw done: raw_pages={rstats['raw_pages']} dumped={rstats['dumped']} "
            f"skipped_existing={rstats['skipped_existing']} skipped_invalid={rstats['skipped_invalid']} "
            f"total_manifest={rstats['total_manifest']}"
        )

    if cache_dir.is_dir():
        stats = dump_crops(
            cache_dir=cache_dir,
            out_dir=out_dir,
            limit=args.limit,
            resize_to=args.resize if args.resize > 0 else None,
        )
        print(
            f"Cache done: pages_found={stats['pages_found']} pages_read={stats['pages_read']} "
            f"dumped={stats['dumped']} skipped_existing={stats['skipped_existing']} "
            f"skipped_invalid={stats['skipped_invalid']} total_manifest={stats['total_manifest']}"
        )
    elif args.raw_dir is None:
        print(f"error: cache directory not found: {cache_dir}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
