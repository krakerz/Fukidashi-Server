# Region Classifier Training & Export Toolkit

Train a lightweight dual-head CNN (`mobilenet_v3_small` or `resnet18`) to classify manga text regions into:
- **role**: `dialogue`, `narration`, `sfx`, `sign`
- **style**: `regular`, `shout`, `thought`, `narration`, `brush_sfx`

## Quickstart (one command)

`train.sh` creates a local `.venv` (using `uv` with Python 3.12 when available, CPU PyTorch by default) and runs the pipeline end-to-end:

```bash
# Smoke-test ONNX export + ORT parity (no dataset or VLM needed):
./tools/region-classifier/train.sh --smoke

# Full pipeline (dump cached crops -> VLM label -> train -> export ONNX):
./tools/region-classifier/train.sh \
  --base-url http://127.0.0.1:1234/v1 \
  --model qwen2.5-vl-7b \
  --api-key "$VLM_API_KEY"   # optional for local servers; also reads VLM_API_KEY / OPENAI_API_KEY

# Re-train with different hyperparams or fp16 weights without re-dumping/re-labeling:
./tools/region-classifier/train.sh --skip-dump --skip-label --epochs 20 --fp16
```

Pass `--torch-backend rocm` on AMD ROCm Linux or `--torch-backend default` for PyPI/CUDA PyTorch.

## Manual Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 3-Step Workflow

### 1. Dump 1.5x context-padded crops from FukidashiServer cache

```bash
python3 dump_crops.py \
  --cache-dir ~/.cache/fukidashi-server \
  --out-dir ./dataset \
  --limit 5000
```

### 2. Auto-label crops with an OpenAI-compatible VLM

```bash
python3 label_vlm.py \
  --manifest ./dataset/manifest.jsonl \
  --out ./dataset/labels.jsonl \
  --base-url http://127.0.0.1:1234/v1 \
  --model qwen2.5-vl-7b \
  --concurrency 4
```

Both `dump_crops.py` and `label_vlm.py` are resumable if interrupted.

### 3. Train and export `region-classifier.onnx`

```bash
python3 train_export.py \
  --labels ./dataset/labels.jsonl \
  --out region-classifier.onnx \
  --backbone mobilenet_v3_small \
  --epochs 15
```

Then run FukidashiServer with the exported model:

```bash
fukidashi-server --classifier-model region-classifier.onnx
```
