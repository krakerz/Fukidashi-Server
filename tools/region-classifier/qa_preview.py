#!/usr/bin/env python3
"""Render side-by-side raw vs OCR + 4-head classifier previews for manga pages."""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def multipart_translate(
    server: str,
    fname: str,
    data: bytes,
    render_json: str | None = None,
    timeout: int = 120,
) -> dict[str, Any]:
    boundary = "----FukidashiQaPreviewBoundary7MA4YWxkTrZu0gW"
    ext = Path(fname).suffix.lower()
    ctype = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }.get(ext, "application/octet-stream")
    parts: list[bytes] = [
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{fname}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode()
        + data
        + b"\r\n"
    ]
    if render_json:
        parts.append(
            (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="render"\r\n'
                "Content-Type: application/json\r\n\r\n"
                f"{render_json}\r\n"
            ).encode()
        )
    parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(parts)
    req = urllib.request.Request(
        f"{server.rstrip('/')}/v1/images/translate?wait=30&rendered=1",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"POST /v1/images/translate failed ({exc.code}): {err_body}") from exc


def fetch_rendered_image(server: str, image_id: str, timeout: int = 120) -> bytes:
    url = f"{server.rstrip('/')}/v1/images/{image_id}/rendered?wait=30&format=jpeg"
    for _ in range(10):
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return resp.read()
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for rendered image {image_id}")


def multipart_ocr(server: str, fname: str, data: bytes, timeout: int = 120) -> dict[str, Any]:
    boundary = "----FukidashiQaPreviewBoundary7MA4YWxkTrZu0gW"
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


def collect_pages(source: Path) -> list[tuple[str, Path, str | None]]:
    """Collect (label, file_path, archive_member_or_none) from a file or directory tree."""
    items: list[tuple[str, Path, str | None]] = []

    def add_archive(arc_path: Path, rel_label: Path) -> None:
        try:
            with zipfile.ZipFile(arc_path, "r") as zf:
                for name in sorted(zf.namelist()):
                    if not name.endswith("/") and Path(name).suffix.lower() in IMAGE_EXTS:
                        items.append((f"{rel_label}/{Path(name).name}", arc_path, name))
        except zipfile.BadZipFile:
            print(f"warn: skipping bad archive {arc_path}", file=sys.stderr)

    if source.is_file():
        suf = source.suffix.lower()
        if suf in IMAGE_EXTS:
            items.append((source.name, source, None))
        elif suf in {".cbz", ".zip"}:
            add_archive(source, Path(source.name))
        return items

    for root, dirs, files in os.walk(source, followlinks=True):
        dirs.sort()
        root_path = Path(root)
        for fname in sorted(files):
            path = root_path / fname
            suf = path.suffix.lower()
            if suf in IMAGE_EXTS:
                items.append((str(path.relative_to(source)), path, None))
            elif suf in {".cbz", ".zip"}:
                add_archive(path, path.relative_to(source))
    return items


def read_page_bytes(path: Path, member: str | None) -> tuple[str, bytes]:
    if member is None:
        return path.name, path.read_bytes()
    with zipfile.ZipFile(path, "r") as zf:
        return Path(member).name, zf.read(member)


def draw_annotated(img: Image.Image, regions: list[dict[str, Any]]) -> Image.Image:
    ann = img.copy().convert("RGB")
    draw = ImageDraw.Draw(ann)
    font = ImageFont.load_default()
    for r in regions:
        rid = r.get("id", "?")
        box = r.get("box")
        bubble = r.get("bubble")
        outline = r.get("outline")
        lobes = r.get("lobes") or []
        role = r.get("role") or "-"
        style = r.get("style") or "-"
        split = r.get("split") or "-"
        placement = r.get("placement") or "-"

        if outline:
            draw.rectangle(outline, outline=(0, 200, 220), width=2)
        if bubble:
            draw.rectangle(bubble, outline=(0, 200, 70), width=3)
        for lb in lobes:
            if lb.get("bubble"):
                draw.rectangle(lb["bubble"], outline=(210, 0, 210), width=2)
        if box:
            color = {
                "inside_bubble": (40, 120, 255),
                "leaked_or_clipped": (240, 40, 40),
                "borderless": (255, 140, 0),
            }.get(placement, (130, 130, 130))
            draw.rectangle(box, outline=color, width=3)
            label = f"#{rid} {role}/{style} | {split} | {placement}"
            tx, ty = box[0], max(0, box[1] - 14)
            tb = draw.textbbox((tx, ty), label, font=font)
            draw.rectangle([tb[0] - 2, tb[1] - 1, tb[2] + 2, tb[3] + 1], fill=(0, 0, 0))
            draw.text((tx, ty), label, fill=(255, 255, 255), font=font)
    return ann


def resolve_bin(explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"fukidashi-server binary not found: {explicit}")
        return explicit
    for cand in (
        Path("target/release/fukidashi-server"),
        Path("target/debug/fukidashi-server"),
        shutil.which("fukidashi-server") and Path(shutil.which("fukidashi-server")),
    ):
        if cand and Path(cand).is_file():
            return Path(cand).resolve()
    raise FileNotFoundError("Could not find fukidashi-server binary; pass --fukidashi-bin")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run OCR + 4-head classifier on random or sequential pages and save raw-vs-result previews."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Image file, .cbz/.zip archive, or directory (searched recursively)",
    )
    parser.add_argument("--count", type=int, default=30, help="Number of pages to preview (default: 30; 0 = all)")
    parser.add_argument(
        "--order",
        choices=("random", "sequential"),
        default="random",
        help="Sampling order: random or sequential (default: random)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed when --order random")
    parser.add_argument("--out-dir", type=Path, default=Path("tools/region-classifier/qa_out"), help="Output directory")
    parser.add_argument("--classifier-model", type=Path, default=None, help="Optional classifier ONNX path")
    parser.add_argument(
        "--mode",
        choices=("render", "ocr"),
        default="render",
        help="Preview mode: render (translated+typeset page) or ocr (annotated boxes) (default: render)",
    )
    parser.add_argument("--lang", type=str, default=None, help="Target language override for render mode (e.g. en)")
    parser.add_argument("--no-inpaint", action="store_true", help="Disable --inpaint when auto-starting server")
    parser.add_argument("--server", type=str, default=None, help="Running server URL (else starts local fukidashi-server)")
    parser.add_argument("--fukidashi-bin", type=Path, default=None, help="Path to fukidashi-server binary")
    parser.add_argument("--no-grid", action="store_true", help="Skip generating overview grid.jpg")
    args = parser.parse_args()

    source = args.source.expanduser().resolve()
    if not source.exists():
        print(f"error: source not found: {source}", file=sys.stderr)
        return 1
    if not (source.is_file() or source.is_dir()):
        print(f"error: source must be a file or directory: {source}", file=sys.stderr)
        return 1

    all_pages = collect_pages(source)
    if not all_pages:
        print(f"error: no images or .cbz/.zip pages found at {source}", file=sys.stderr)
        return 1

    n = len(all_pages) if args.count <= 0 else min(args.count, len(all_pages))
    seed: int | None = None
    if args.order == "random":
        seed = args.seed if args.seed is not None else random.SystemRandom().randrange(0, 2**32)
        rng = random.Random(seed)
        selected = rng.sample(all_pages, n)
        print(f"Sampling {n}/{len(all_pages)} pages (order=random, seed={seed})", flush=True)
    else:
        selected = all_pages[:n]
        print(f"Sampling {n}/{len(all_pages)} pages (order=sequential)", flush=True)

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    proc: subprocess.Popen[bytes] | None = None
    tmpdir_obj: tempfile.TemporaryDirectory[str] | None = None
    server_url = args.server
    try:
        if server_url is None:
            bin_path = resolve_bin(args.fukidashi_bin.expanduser().resolve() if args.fukidashi_bin else None)
            port = free_port()
            server_url = f"http://127.0.0.1:{port}"
            tmpdir_obj = tempfile.TemporaryDirectory(prefix="fukidashi-qa-preview-")
            cmd = [str(bin_path), "--listen", f"127.0.0.1:{port}", "--cache-dir", tmpdir_obj.name]
            if args.mode != "render" or args.no_inpaint:
                cmd.append("--no-inpaint")
            cls_path = args.classifier_model.expanduser().resolve() if args.classifier_model else Path("assets/models/region-classifier.onnx").resolve()
            if cls_path.is_file():
                cmd += ["--classifier-model", str(cls_path)]
            cmd.append("serve")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for _ in range(120):
                if proc.poll() is not None:
                    out = proc.stdout.read().decode("utf-8", errors="replace") if proc.stdout else ""
                    print(f"error: server exited early: {out}", file=sys.stderr)
                    return 1
                try:
                    with urllib.request.urlopen(f"{server_url}/v1/health", timeout=2) as resp:
                        if resp.status == 200:
                            break
                except Exception:
                    time.sleep(0.5)
            else:
                print("error: server did not become healthy in time", file=sys.stderr)
                return 1

        role_c, style_c, split_c, place_c = Counter(), Counter(), Counter(), Counter()
        total_regions = 0
        total_lobes = 0
        thumbs: list[Image.Image] = []

        render_json = json.dumps({"target_lang": args.lang}) if args.lang else None
        for idx, (label, path, member) in enumerate(selected, start=1):
            fname, data = read_page_bytes(path, member)
            raw_img = Image.open(io.BytesIO(data)).convert("RGB")
            if args.mode == "render":
                res = multipart_translate(server_url, fname, data, render_json=render_json)
                image_id = res.get("image_id")
                if not image_id:
                    raise RuntimeError(f"Missing image_id in /v1/images/translate response: {res}")
                rendered_bytes = fetch_rendered_image(server_url, image_id)
                translated_img = Image.open(io.BytesIO(rendered_bytes)).convert("RGB")
                regions = res.get("regions") or []
                box_img = draw_annotated(raw_img, regions)
                panels = [raw_img, box_img, translated_img]
                ms = res.get("ms")
            else:
                res = multipart_ocr(server_url, fname, data)
                regions = res.get("regions", [])
                box_img = draw_annotated(raw_img, regions)
                panels = [raw_img, box_img]
                ms = res.get("ms")

            total_regions += len(regions)
            for r in regions:
                role_c[r.get("role") or "none"] += 1
                style_c[r.get("style") or "none"] += 1
                split_c[r.get("split") or "none"] += 1
                place_c[r.get("placement") or "none"] += 1
                if r.get("lobes"):
                    total_lobes += len(r["lobes"])

            gap = 8
            combo_w = sum(p.width for p in panels) + gap * (len(panels) - 1)
            combo_h = max(p.height for p in panels)
            combo = Image.new("RGB", (combo_w, combo_h), (30, 30, 30))
            x_off = 0
            for p in panels:
                combo.paste(p, (x_off, 0))
                x_off += p.width + gap
            safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in Path(label).stem)[:48]
            combo.save(out_dir / f"{idx:03d}_{safe_stem}.jpg", quality=88)

            if not args.no_grid:
                tw = 780 if len(panels) == 3 else 520
                th = max(1, int(combo.height * (tw / combo.width)))
                thumbs.append(combo.resize((tw, th), Image.Resampling.BILINEAR))

            splits = [f"#{r['id']}:{r['split']}" for r in regions if r.get("split") in ("split_v", "split_h")]
            leaked = [f"#{r['id']}" for r in regions if r.get("placement") == "leaked_or_clipped"]
            borderless = [f"#{r['id']}" for r in regions if r.get("placement") == "borderless"]
            sfx = [f"#{r['id']}" for r in regions if r.get("role") == "sfx"]
            print(
                f"[{idx:02d}/{n}] {label} | regions={len(regions)} ms={ms} | "
                f"sfx={sfx} split={splits} leaked={leaked} borderless={borderless}",
                flush=True,
            )

        if not args.no_grid and thumbs:
            cols = 3
            cell_w = thumbs[0].width
            cell_h = max(t.height for t in thumbs)
            rows = (len(thumbs) + cols - 1) // cols
            grid = Image.new("RGB", (cols * cell_w + (cols - 1) * 6, rows * cell_h + (rows - 1) * 6), (20, 20, 20))
            for i, thumb in enumerate(thumbs):
                r_idx, c_idx = divmod(i, cols)
                grid.paste(thumb, (c_idx * (cell_w + 6), r_idx * (cell_h + 6)))
            grid.save(out_dir / "grid.jpg", quality=85)

        print("\n=== Summary ===")
        order_info = f"{args.order}, seed={seed}" if seed is not None else args.order
        print(f"Pages: {n} ({order_info}) | Total regions: {total_regions} | Total lobes: {total_lobes}")
        print("Role:     ", dict(role_c))
        print("Style:    ", dict(style_c))
        print("Split:    ", dict(split_c))
        print("Placement:", dict(place_c))
        print(f"Saved previews to: {out_dir}")
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if tmpdir_obj is not None:
            tmpdir_obj.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
