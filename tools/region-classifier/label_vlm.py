#!/usr/bin/env python3
"""Auto-label manga region crops using an OpenAI-compatible VLM endpoint."""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROLES = ("dialogue", "narration", "sfx", "sign", "system_ui", "credit")
STYLES = ("regular", "shout", "thought", "narration", "brush_sfx", "whisper", "handwritten")
SPLITS = ("single", "split_v", "split_h")
PLACEMENTS = ("inside_bubble", "leaked_or_clipped", "borderless")

SYSTEM_PROMPT = """You classify manga/manhwa text region crops (shown with 1.5x surrounding context).
Return ONLY a single strict JSON object with keys:
- "role": one of "dialogue", "narration", "sfx", "sign", "system_ui", "credit"
  * dialogue: character speech, thought, or whisper inside/near a speech or thought bubble
  * narration: narrator/caption box (usually rectangular box or borderless narrator text)
  * sfx: sound effect / onomatopoeia drawn on the artwork
  * sign: environmental text (shop signs, posters, labels, clocks, plaques, chapter titles)
  * system_ui: ornate RPG/isekai status window, skill popup, quest/stat/location UI box
  * credit: scanlation credit/recruitment banner, site watermark/URL (e.g. ASURASCANS.COM), page number
- "style": one of "regular", "shout", "thought", "narration", "brush_sfx", "whisper", "handwritten"
  * regular: normal speech bubble / standard dialogue lettering
  * shout: spiky/jagged bubble, bold/large emphatic lettering, screaming
  * thought: cloudy/dashed/spiky-halo thought bubble or internal monologue
  * narration: caption box / narrator / system UI style
  * brush_sfx: stylized, hand-drawn, or brush-stroke SFX / expressive lettering
  * whisper: wavy/dashed bubble, tiny quiet/muttered text inside an oversized bubble
  * handwritten: casual/handwritten small floating aside, chuckles/murmurs outside a bubble
- "split": one of "single", "split_v", "split_h"
  * single: one cohesive text block / single bubble
  * split_v: 2+ side-by-side (left/right) distinct bubbles or vertical columns merged together
  * split_h: 2+ stacked (top/bottom) distinct bubbles merged together
- "placement": one of "inside_bubble", "leaked_or_clipped", "borderless"
  * inside_bubble: text sits cleanly inside a closed speech/thought/caption bubble
  * leaked_or_clipped: text strokes cross/touch the bubble border or bubble bounds appear clipped
  * borderless: text has no enclosing bubble (free narration, SFX, or sign)
- "confidence": float in [0.0, 1.0]

Output strict JSON only, no markdown or explanation."""


def extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        obj = json.loads(match.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not parse JSON object from VLM response: {raw[:200]!r}")


def call_vlm(
    base_url: str,
    model: str,
    api_key: str,
    crop_path: Path,
    meta: dict[str, Any],
    timeout: float = 120.0,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    b64_png = base64.b64encode(crop_path.read_bytes()).decode("ascii")
    user_hint = (
        f"OCR text: {meta.get('text', '')!r}\n"
        f"has_bubble: {meta.get('has_bubble', False)}, vertical: {meta.get('vertical', False)}\n"
        "Classify this crop."
    )

    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_hint},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64_png}"},
                    },
                ],
            },
        ],
    }

    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "fukidashi-region-classifier/1.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    choice = body["choices"][0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    if not content.strip():
        reason = choice.get("finish_reason")
        rc_len = len(msg.get("reasoning_content") or "")
        raise ValueError(
            f"Empty VLM content (finish_reason={reason!r}, reasoning_chars={rc_len}; try higher --max-tokens)"
        )
    parsed = extract_json_object(content)

    role = parsed.get("role")
    style = parsed.get("style")
    split = parsed.get("split", "single")
    placement = parsed.get("placement", "inside_bubble")
    conf_raw = parsed.get("confidence", 0.0)

    # Normalize common VLM slips where a style/placement value is put in "role".
    if role in ("shout", "thought", "whisper", "handwritten"):
        if style not in STYLES or style == "regular":
            style = role
        role = "dialogue"
    elif role == "brush_sfx":
        if style not in STYLES or style == "regular":
            style = "brush_sfx"
        role = "sfx"
    elif role == "borderless":
        if placement not in PLACEMENTS or placement == "inside_bubble":
            placement = "borderless"
        role = "sfx" if style == "brush_sfx" else ("narration" if style == "narration" else "dialogue")

    if role not in ROLES:
        raise ValueError(f"Invalid role {role!r} (expected one of {ROLES})")
    if style not in STYLES:
        raise ValueError(f"Invalid style {style!r} (expected one of {STYLES})")
    if split not in SPLITS:
        raise ValueError(f"Invalid split {split!r} (expected one of {SPLITS})")
    if placement not in PLACEMENTS:
        raise ValueError(f"Invalid placement {placement!r} (expected one of {PLACEMENTS})")

    conf = max(0.0, min(1.0, float(conf_raw)))
    return {
        "role": role,
        "style": style,
        "split": split,
        "placement": placement,
        "confidence": conf,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, dict):
                    records.append(rec)
            except json.JSONDecodeError:
                continue
    return records


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Auto-label manga region crops with an OpenAI-compatible VLM."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Path to manifest.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="Output labels.jsonl path")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:1234/v1",
        help="OpenAI-compatible base URL (default: http://127.0.0.1:1234/v1)",
    )
    parser.add_argument("--model", default="qwen2.5-vl-7b", help="Model name")
    parser.add_argument(
        "--api-key",
        default="",
        help="API key (overrides --api-key-file / VLM_API_KEY / LM_API_TOKEN / OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--api-key-file",
        type=Path,
        help="File containing the API key (trimmed)",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Env var holding API key (also checks VLM_API_KEY and LM_API_TOKEN)",
    )
    parser.add_argument("--concurrency", type=int, default=4, help="Worker threads (default: 4)")
    parser.add_argument("--limit", type=int, default=0, help="Max new samples to label (0 = all)")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout in seconds (default: 120)")
    parser.add_argument("--retries", type=int, default=2, help="Retries on timeout or transient HTTP errors (default: 2)")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Max completion tokens (default: 2048; high enough for thinking models)",
    )
    args = parser.parse_args()

    manifest_path = args.manifest.expanduser().resolve()
    out_path = args.out.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not manifest_path.is_file():
        print(f"error: manifest not found: {manifest_path}", file=sys.stderr)
        return 1

    manifest_rows = load_jsonl(manifest_path)
    existing_rows = load_jsonl(out_path)
    done_ids = {r["id"] for r in existing_rows if isinstance(r.get("id"), str)}

    pending: list[dict[str, Any]] = []
    for row in manifest_rows:
        rid = row.get("id")
        if isinstance(rid, str) and rid not in done_ids:
            pending.append(row)
            if args.limit > 0 and len(pending) >= args.limit:
                break

    print(
        f"Manifest: {len(manifest_rows)} | Already labeled: {len(done_ids)} | Pending: {len(pending)}"
    )

    file_key = ""
    if args.api_key_file is not None:
        raw_text = args.api_key_file.expanduser().read_text(encoding="utf-8")
        lines = [
            ln.strip()
            for ln in raw_text.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        env_map: dict[str, str] = {}
        for ln in lines:
            if ln.startswith("export "):
                ln = ln[7:].strip()
            if "=" in ln:
                k, v = ln.split("=", 1)
                env_map[k.strip()] = v.strip().strip("'\"")
        if env_map:
            for cand in ("VLM_API_KEY", "LM_API_TOKEN", "LM_STUDIO_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY", "API_KEY"):
                if env_map.get(cand):
                    file_key = env_map[cand]
                    break
            if not file_key:
                for k, v in env_map.items():
                    if v and (k.endswith("_API_KEY") or k.endswith("_TOKEN") or k.endswith("_KEY")):
                        file_key = v
                        break
        elif lines:
            file_key = lines[0]
    api_key = (
        args.api_key
        or file_key
        or os.environ.get("VLM_API_KEY", "")
        or os.environ.get("LM_API_TOKEN", "")
        or os.environ.get(args.api_key_env, "")
    )
    manifest_dir = manifest_path.parent
    write_lock = threading.Lock()
    role_counts: Counter[str] = Counter(
        r["role"] for r in existing_rows if r.get("role") in ROLES
    )
    style_counts: Counter[str] = Counter(
        r["style"] for r in existing_rows if r.get("style") in STYLES
    )
    labeled_now = 0
    failed_now = 0

    def process_one(row: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str | None]:
        crop_rel = row.get("crop", "")
        crop_path = (manifest_dir / crop_rel).resolve()
        if not crop_path.is_file():
            return (str(row.get("id")), None, f"missing crop file: {crop_path}")
        max_attempts = max(1, args.retries + 1)
        last_err = "unknown error"
        for attempt in range(max_attempts):
            try:
                label = call_vlm(
                    base_url=args.base_url,
                    model=args.model,
                    api_key=api_key,
                    crop_path=crop_path,
                    meta=row,
                    timeout=args.timeout,
                    max_tokens=args.max_tokens,
                )
                merged = {**row, **label}
                return (str(row["id"]), merged, None)
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace").strip().replace("\n", " ")[:300]
                except Exception:
                    pass
                last_err = f"{exc}: {err_body}" if err_body else str(exc)
                if exc.code not in (408, 429, 500, 502, 503, 504) or attempt + 1 >= max_attempts:
                    return (str(row.get("id")), None, last_err)
            except (urllib.error.URLError, TimeoutError) as exc:
                last_err = str(exc)
                if attempt + 1 >= max_attempts:
                    return (str(row.get("id")), None, last_err)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                return (str(row.get("id")), None, str(exc))
            time.sleep(min(2.0 ** attempt, 5.0))
        return (str(row.get("id")), None, last_err)

    def fmt_eta(sec: float) -> str:
        if sec <= 0 or sec > 86400 * 7:
            return "--:--"
        m, s = divmod(int(sec), 60)
        h, m = divmod(m, 60)
        return f"{h}h{m:02d}m{s:02d}s" if h else f"{m:02d}m{s:02d}s"

    is_tty = sys.stdout.isatty()
    start_t = time.monotonic()

    def draw_bar(done: int, total: int, ok: int, fail: int) -> None:
        pct = (done / total * 100.0) if total else 100.0
        elapsed = max(0.001, time.monotonic() - start_t)
        rate = done / elapsed
        eta = fmt_eta((total - done) / rate) if done > 0 and rate > 0 else "--:--"
        width = 24
        filled = int(width * done / total) if total else width
        bar = "#" * filled + "-" * (width - filled)
        line = f"[{bar}] {done:4d}/{total} ({pct:5.1f}%) ok={ok} fail={fail} | {rate:.2f}/s | ETA {eta}"
        if is_tty:
            print(f"\r{line}\x1b[K", end="", flush=True)
        elif done == total or done % 5 == 0:
            print(line, flush=True)

    aborted = False
    if pending:
        draw_bar(0, len(pending), 0, 0)
        with out_path.open("a", encoding="utf-8") as out_fh:
            with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
                futures = [pool.submit(process_one, row) for row in pending]
                for idx, fut in enumerate(as_completed(futures), start=1):
                    rid, merged, err = fut.result()
                    if err is not None or merged is None:
                        failed_now += 1
                        if is_tty:
                            print("\r\x1b[K", end="", flush=True)
                        print(f"[{idx}/{len(pending)}] fail {rid}: {err}", file=sys.stderr, flush=True)
                        draw_bar(idx, len(pending), labeled_now, failed_now)
                        if labeled_now == 0 and failed_now >= 10:
                            if is_tty:
                                print()
                            print(
                                "error: first 10 requests all failed; aborting early (check --base-url, --model, and --api-key).",
                                file=sys.stderr,
                            )
                            aborted = True
                            for pending_fut in futures:
                                pending_fut.cancel()
                            break
                        continue
                    with write_lock:
                        out_fh.write(json.dumps(merged, ensure_ascii=False) + "\n")
                        out_fh.flush()
                    labeled_now += 1
                    role_counts[merged["role"]] += 1
                    style_counts[merged["style"]] += 1
                    draw_bar(idx, len(pending), labeled_now, failed_now)
        if is_tty and not aborted:
            print()

    print(f"Finished: newly_labeled={labeled_now} failed={failed_now}")
    print("Role distribution:", dict(role_counts))
    print("Style distribution:", dict(style_counts))
    return 1 if aborted or (pending and labeled_now == 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
