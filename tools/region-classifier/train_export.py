#!/usr/bin/env python3
"""Train a dual-head manga region classifier and export to ONNX (opset 17)."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode

ROLES = ("dialogue", "narration", "sfx", "sign", "system_ui", "credit")
STYLES = ("regular", "shout", "thought", "narration", "brush_sfx", "whisper", "handwritten")
SPLITS = ("single", "split_v", "split_h")
PLACEMENTS = ("inside_bubble", "leaked_or_clipped", "borderless")
ROLE_TO_IDX = {name: idx for idx, name in enumerate(ROLES)}
STYLE_TO_IDX = {name: idx for idx, name in enumerate(STYLES)}
SPLIT_TO_IDX = {name: idx for idx, name in enumerate(SPLITS)}
PLACEMENT_TO_IDX = {name: idx for idx, name in enumerate(PLACEMENTS)}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 160


class MultiHeadClassifier(nn.Module):
    """Backbone with 4 linear heads for role, style, split, and placement."""

    def __init__(self, backbone_name: str, pretrained: bool) -> None:
        super().__init__()
        if backbone_name == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.mobilenet_v3_small(weights=weights)
            in_features = net.classifier[3].in_features
            net.classifier[3] = nn.Identity()
            self.backbone = net
        elif backbone_name == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.resnet18(weights=weights)
            in_features = net.fc.in_features
            net.fc = nn.Identity()
            self.backbone = net
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.role_head = nn.Linear(in_features, len(ROLES))
        self.style_head = nn.Linear(in_features, len(STYLES))
        self.split_head = nn.Linear(in_features, len(SPLITS))
        self.placement_head = nn.Linear(in_features, len(PLACEMENTS))

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)
        return (
            self.role_head(feat),
            self.style_head(feat),
            self.split_head(feat),
            self.placement_head(feat),
        )


DualHeadClassifier = MultiHeadClassifier


class RegionDataset(Dataset):
    def __init__(
        self,
        samples: list[dict[str, Any]],
        base_dir: Path,
        transform: transforms.Compose,
    ) -> None:
        self.samples = samples
        self.base_dir = base_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int, int, int]:
        rec = self.samples[idx]
        crop_path = (self.base_dir / rec["crop"]).resolve()
        with Image.open(crop_path) as im:
            img = im.convert("RGB")
        tensor = self.transform(img)
        split = rec.get("split", "single")
        placement = rec.get("placement", "inside_bubble")
        return (
            tensor,
            ROLE_TO_IDX[rec["role"]],
            STYLE_TO_IDX[rec["style"]],
            SPLIT_TO_IDX.get(split, 0),
            PLACEMENT_TO_IDX.get(placement, 0),
        )


def load_labeled_samples(labels_path: Path, min_conf: float) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    base_dir = labels_path.parent
    with labels_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            role = rec.get("role")
            style = rec.get("style")
            conf = float(rec.get("confidence", 0.0))
            crop_rel = rec.get("crop")
            if role not in ROLE_TO_IDX or style not in STYLE_TO_IDX:
                continue
            if conf < min_conf or not isinstance(crop_rel, str):
                continue
            if not (base_dir / crop_rel).is_file():
                continue
            samples.append(rec)
    return samples


def stratified_split(
    samples: list[dict[str, Any]],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in samples:
        by_role[s["role"]].append(s)

    train_set: list[dict[str, Any]] = []
    val_set: list[dict[str, Any]] = []
    for role_samples in by_role.values():
        rng.shuffle(role_samples)
        n_val = max(1, int(round(len(role_samples) * val_ratio))) if len(role_samples) > 1 else 0
        val_set.extend(role_samples[:n_val])
        train_set.extend(role_samples[n_val:])

    rng.shuffle(train_set)
    rng.shuffle(val_set)
    return train_set, val_set


def compute_metrics(preds: list[int], targets: list[int], num_classes: int) -> tuple[float, float]:
    if not targets:
        return 0.0, 0.0
    correct = sum(p == t for p, t in zip(preds, targets))
    acc = correct / len(targets)

    f1_sum = 0.0
    present = 0
    for c in range(num_classes):
        tp = sum(1 for p, t in zip(preds, targets) if p == c and t == c)
        fp = sum(1 for p, t in zip(preds, targets) if p == c and t != c)
        fn = sum(1 for p, t in zip(preds, targets) if p != c and t == c)
        if tp + fp + fn == 0:
            continue
        present += 1
        denom = 2 * tp + fp + fn
        f1_sum += (2 * tp / denom) if denom > 0 else 0.0
    macro_f1 = f1_sum / present if present > 0 else 0.0
    return acc, macro_f1


def train_model(args: argparse.Namespace) -> tuple[DualHeadClassifier, torch.device]:
    labels_path = args.labels.expanduser().resolve()
    if not labels_path.is_file():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    samples = load_labeled_samples(labels_path, args.min_conf)
    if len(samples) < 10:
        raise ValueError(f"Need at least 10 valid samples after filtering (got {len(samples)})")

    train_samples, val_samples = stratified_split(samples, val_ratio=0.15, seed=42)
    print(f"Loaded {len(samples)} samples (train={len(train_samples)}, val={len(val_samples)})")

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                INPUT_SIZE,
                scale=(0.85, 1.0),
                ratio=(0.85, 1.15),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.RandomGrayscale(p=0.2),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((INPUT_SIZE, INPUT_SIZE), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    base_dir = labels_path.parent
    train_ds = RegionDataset(train_samples, base_dir, train_tf)
    val_ds = RegionDataset(val_samples, base_dir, val_tf)

    role_counts = Counter(s["role"] for s in train_samples)
    sample_weights = [1.0 / role_counts[s["role"]] for s in train_samples]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_samples), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualHeadClassifier(args.backbone, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, role_y, style_y, split_y, place_y in train_loader:
            imgs = imgs.to(device)
            role_y = role_y.to(device)
            style_y = style_y.to(device)
            split_y = split_y.to(device)
            place_y = place_y.to(device)

            optimizer.zero_grad()
            role_logits, style_logits, split_logits, place_logits = model(imgs)
            loss = (
                criterion(role_logits, role_y)
                + criterion(style_logits, style_y)
                + 0.5 * criterion(split_logits, split_y)
                + 0.5 * criterion(place_logits, place_y)
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * imgs.size(0)
        scheduler.step()

        model.eval()
        role_preds: list[int] = []
        role_targets: list[int] = []
        style_preds: list[int] = []
        style_targets: list[int] = []
        split_preds: list[int] = []
        split_targets: list[int] = []
        place_preds: list[int] = []
        place_targets: list[int] = []
        with torch.no_grad():
            for imgs, role_y, style_y, split_y, place_y in val_loader:
                role_logits, style_logits, split_logits, place_logits = model(imgs.to(device))
                role_preds.extend(role_logits.argmax(dim=1).cpu().tolist())
                role_targets.extend(role_y.tolist())
                style_preds.extend(style_logits.argmax(dim=1).cpu().tolist())
                style_targets.extend(style_y.tolist())
                split_preds.extend(split_logits.argmax(dim=1).cpu().tolist())
                split_targets.extend(split_y.tolist())
                place_preds.extend(place_logits.argmax(dim=1).cpu().tolist())
                place_targets.extend(place_y.tolist())

        r_acc, r_f1 = compute_metrics(role_preds, role_targets, len(ROLES))
        s_acc, s_f1 = compute_metrics(style_preds, style_targets, len(STYLES))
        sp_acc, sp_f1 = compute_metrics(split_preds, split_targets, len(SPLITS))
        pl_acc, pl_f1 = compute_metrics(place_preds, place_targets, len(PLACEMENTS))
        avg_loss = total_loss / max(1, len(train_ds))
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | loss={avg_loss:.4f} | "
            f"role acc={r_acc:.3f} f1={r_f1:.3f} | style acc={s_acc:.3f} f1={s_f1:.3f} | "
            f"split acc={sp_acc:.3f} | place acc={pl_acc:.3f}"
        )

        score = 0.4 * r_f1 + 0.4 * s_f1 + 0.1 * sp_f1 + 0.1 * pl_f1
        if score >= best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, device


def export_onnx(
    model: DualHeadClassifier,
    out_path: Path,
    fp16_weights: bool,
) -> None:
    model_cpu = model.to("cpu").eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path = Path(f"{out_path}.data")
    sidecar_path.unlink(missing_ok=True)
    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)

    torch.onnx.export(
        model_cpu,
        dummy,
        str(out_path),
        opset_version=18,
        external_data=False,
        input_names=["input"],
        output_names=["role_logits", "style_logits", "split_logits", "placement_logits"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch")}},
    )

    try:
        import onnx
        import onnxsim

        onnx_model = onnx.load(str(out_path))
        simplified, ok = onnxsim.simplify(onnx_model)
        if ok:
            onnx.save(simplified, str(out_path), save_as_external_data=False)
            print("Applied onnxsim simplification.")
    except ImportError:
        pass

    if fp16_weights:
        try:
            import onnx
            from onnxconverter_common import float16

            onnx_model = onnx.load(str(out_path))
            fp16_model = float16.convert_float_to_float16(onnx_model, keep_io_types=True)
            onnx.save(fp16_model, str(out_path), save_as_external_data=False)
            print("Converted weights to float16 (keep_io_types=True).")
        except ImportError as exc:
            raise RuntimeError(
                "--fp16-weights requires 'onnx' and 'onnxconverter-common' packages."
            ) from exc

    sidecar_path.unlink(missing_ok=True)

    try:
        import numpy as np
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        for batch in (1, 3):
            test_in = torch.randn(batch, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)
            with torch.no_grad():
                pt_role, pt_style, pt_split, pt_place = model_cpu(test_in)
            ort_role, ort_style, ort_split, ort_place = sess.run(
                ["role_logits", "style_logits", "split_logits", "placement_logits"],
                {"input": test_in.numpy()},
            )
            assert ort_role.shape == (batch, len(ROLES)), f"Bad role shape: {ort_role.shape}"
            assert ort_style.shape == (batch, len(STYLES)), f"Bad style shape: {ort_style.shape}"
            assert ort_split.shape == (batch, len(SPLITS)), f"Bad split shape: {ort_split.shape}"
            assert ort_place.shape == (batch, len(PLACEMENTS)), f"Bad placement shape: {ort_place.shape}"
            atol = 2e-2 if fp16_weights else 1e-4
            max_err_r = float(np.max(np.abs(pt_role.numpy() - ort_role)))
            max_err_s = float(np.max(np.abs(pt_style.numpy() - ort_style)))
            max_err_sp = float(np.max(np.abs(pt_split.numpy() - ort_split)))
            max_err_pl = float(np.max(np.abs(pt_place.numpy() - ort_place)))
            print(
                f"ORT parity (batch={batch}): role={ort_role.shape} ({max_err_r:.2e}), "
                f"style={ort_style.shape} ({max_err_s:.2e}), "
                f"split={ort_split.shape} ({max_err_sp:.2e}), "
                f"placement={ort_place.shape} ({max_err_pl:.2e})"
            )
            if max(max_err_r, max_err_s, max_err_sp, max_err_pl) > atol:
                print(f"warn: ORT parity error exceeds {atol}", file=sys.stderr)
    except ImportError:
        print("note: onnxruntime not installed; skipping ORT parity check.")

    size_mb = out_path.stat().st_size / (1024 * 1024)
    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"Exported {out_path} ({size_mb:.2f} MB) sha256={sha256}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train dual-head manga region classifier and export to ONNX."
    )
    parser.add_argument("--labels", type=Path, help="Path to labels.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="Output ONNX file path")
    parser.add_argument(
        "--backbone",
        choices=("mobilenet_v3_small", "resnet18"),
        default="mobilenet_v3_small",
        help="Model backbone (default: mobilenet_v3_small)",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-conf", type=float, default=0.7)
    parser.add_argument("--fp16-weights", action="store_true", help="Convert weights to fp16")
    parser.add_argument(
        "--export-untrained-smoke",
        action="store_true",
        help="Export an untrained model for smoke-testing the ONNX contract",
    )
    args = parser.parse_args()

    out_path = args.out.expanduser().resolve()

    if args.export_untrained_smoke:
        model = DualHeadClassifier(args.backbone, pretrained=False)
        export_onnx(model, out_path, fp16_weights=args.fp16_weights)
        return 0

    if args.labels is None:
        print("error: --labels is required unless --export-untrained-smoke is set", file=sys.stderr)
        return 1

    model, _ = train_model(args)
    export_onnx(model, out_path, fp16_weights=args.fp16_weights)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
