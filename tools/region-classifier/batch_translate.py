#!/usr/bin/env python3
"""Batch-translate manga/manhwa pages or .cbz/.zip archives and save only the translated images."""

from __future__ import annotations

import argparse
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
from pathlib import Path
from typing import Any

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
    boundary = "----FukidashiBatchTranslateBoundary7MA4YWxkTrZu0gW"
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


def fetch_rendered_image(server: str, image_id: str, fmt: str, timeout: int = 120) -> bytes:
    url = f"{server.rstrip('/')}/v1/images/{image_id}/rendered?wait=30&format={fmt}"
    for _ in range(20):
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return resp.read()
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for rendered image {image_id}")


def collect_pages(source: Path) -> list[tuple[Path, Path, str | None]]:
    """Collect (relative_out_path, file_path, archive_member_or_none)."""
    items: list[tuple[Path, Path, str | None]] = []

    def add_archive(arc_path: Path, rel_arc: Path) -> None:
        try:
            with zipfile.ZipFile(arc_path, "r") as zf:
                for name in sorted(zf.namelist()):
                    if not name.endswith("/") and Path(name).suffix.lower() in IMAGE_EXTS:
                        items.append((rel_arc.with_suffix("") / name, arc_path, name))
        except zipfile.BadZipFile:
            print(f"warn: skipping bad archive {arc_path}", file=sys.stderr)

    if source.is_file():
        suf = source.suffix.lower()
        if suf in IMAGE_EXTS:
            items.append((Path(source.name), source, None))
        elif suf in {".cbz", ".zip"}:
            add_archive(source, Path(source.name))
        return items

    for root, dirs, files in os.walk(source, followlinks=True):
        dirs.sort()
        root_path = Path(root)
        for fname in sorted(files):
            path = root_path / fname
            rel = path.relative_to(source)
            suf = path.suffix.lower()
            if suf in IMAGE_EXTS:
                items.append((rel, path, None))
            elif suf in {".cbz", ".zip"}:
                add_archive(path, rel)
    return items


def read_page_bytes(path: Path, member: str | None) -> tuple[str, bytes]:
    if member is None:
        return path.name, path.read_bytes()
    with zipfile.ZipFile(path, "r") as zf:
        return Path(member).name, zf.read(member)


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
        description="Batch-translate manga/manhwa pages and save only the translated images."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Image file, .cbz/.zip archive, or directory (searched recursively)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("batch_out"), help="Output directory (default: batch_out)")
    parser.add_argument("--count", type=int, default=0, help="Max pages to translate (default: 0 = all)")
    parser.add_argument(
        "--order",
        choices=("sequential", "random"),
        default="sequential",
        help="Page order: sequential or random (default: sequential)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed when --order random")
    parser.add_argument("--lang", type=str, default=None, help="Target language override (e.g. en)")
    parser.add_argument("--format", choices=("jpeg", "png", "webp"), default="jpeg", help="Output image format")
    parser.add_argument("--skip-existing", action="store_true", help="Skip pages whose output file already exists")
    parser.add_argument("--no-inpaint", action="store_true", help="Disable inpainting when auto-starting server")
    parser.add_argument("--server", type=str, default=None, help="Running server URL (else starts local fukidashi-server)")
    parser.add_argument("--fukidashi-bin", type=Path, default=None, help="Path to fukidashi-server binary")
    parser.add_argument("--classifier-model", type=Path, default=None, help="Optional classifier ONNX path")
    args = parser.parse_args()

    source = args.source.expanduser().resolve()
    if not source.exists():
        print(f"error: source not found: {source}", file=sys.stderr)
        return 1

    all_pages = collect_pages(source)
    if not all_pages:
        print(f"error: no images or .cbz/.zip pages found at {source}", file=sys.stderr)
        return 1

    n = len(all_pages) if args.count <= 0 else min(args.count, len(all_pages))
    if args.order == "random":
        seed = args.seed if args.seed is not None else random.SystemRandom().randrange(0, 2**32)
        selected = random.Random(seed).sample(all_pages, n)
        print(f"Translating {n}/{len(all_pages)} pages (order=random, seed={seed})", flush=True)
    else:
        selected = all_pages[:n]
        print(f"Translating {n}/{len(all_pages)} pages (order=sequential)", flush=True)

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ext = ".jpg" if args.format == "jpeg" else f".{args.format}"

    proc: subprocess.Popen[bytes] | None = None
    tmpdir_obj: tempfile.TemporaryDirectory[str] | None = None
    server_url = args.server
    try:
        if server_url is None:
            bin_path = resolve_bin(args.fukidashi_bin.expanduser().resolve() if args.fukidashi_bin else None)
            port = free_port()
            server_url = f"http://127.0.0.1:{port}"
            tmpdir_obj = tempfile.TemporaryDirectory(prefix="fukidashi-batch-translate-")
            cmd = [str(bin_path), "--listen", f"127.0.0.1:{port}", "--cache-dir", tmpdir_obj.name]
            if args.no_inpaint:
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

        render_json = json.dumps({"target_lang": args.lang}) if args.lang else None
        written = 0
        skipped = 0
        for idx, (rel_path, src_path, member) in enumerate(selected, start=1):
            dest = (out_dir / rel_path).with_suffix(out_ext)
            if args.skip_existing and dest.exists():
                skipped += 1
                print(f"[{idx:03d}/{n}] skip (exists): {rel_path}", flush=True)
                continue

            fname, data = read_page_bytes(src_path, member)
            res = multipart_translate(server_url, fname, data, render_json=render_json)
            image_id = res.get("image_id")
            if not image_id:
                raise RuntimeError(f"Missing image_id in /v1/images/translate response: {res}")
            rendered_bytes = fetch_rendered_image(server_url, image_id, args.format)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(rendered_bytes)
            written += 1
            regions = res.get("regions") or []
            print(f"[{idx:03d}/{n}] {rel_path} -> {dest.relative_to(out_dir)} (regions={len(regions)})", flush=True)

        print(f"\nDone: {written} translated, {skipped} skipped -> {out_dir}")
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
