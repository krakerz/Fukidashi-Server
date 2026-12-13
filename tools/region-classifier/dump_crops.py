#!/usr/bin/env python3
"""Dump 1.5x context-padded manga region crops from FukidashiServer cache."""

from __future__ import annotations

import argparse
import json
import sys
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
    args = parser.parse_args()

    cache_dir = args.cache_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()

    if not cache_dir.is_dir():
        print(f"error: cache directory not found: {cache_dir}", file=sys.stderr)
        return 1

    stats = dump_crops(
        cache_dir=cache_dir,
        out_dir=out_dir,
        limit=args.limit,
        resize_to=args.resize if args.resize > 0 else None,
    )
    print(
        f"Done: pages_found={stats['pages_found']} pages_read={stats['pages_read']} "
        f"dumped={stats['dumped']} skipped_existing={stats['skipped_existing']} "
        f"skipped_invalid={stats['skipped_invalid']} total_manifest={stats['total_manifest']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
