# Unsloth VLM POC

Proof-of-concept demonstrating that [Unsloth](https://github.com/unslothai/unsloth) accelerates training and inference for Vision-Language Models compared to standard HuggingFace implementations.

## Key Results

### Training benchmark

> Single GPU training on H100 80GB. Dataset: `unsloth/LaTeX_OCR` (~100k samples).

| Experiment | Model | Training Time | Peak VRAM |
|------------|-------|---------------|----------|
| unsloth_lora | Qwen3-VL-2B | 2h 37m | ~9GB |
| unsloth_full | Qwen3-VL-2B | 3h 31m | ~27GB |
| unsloth_lora_8b | Qwen3-VL-8B | 3h 10m | ~25GB |
| hf_lora | Qwen3-VL-2B | ~75h | ~50GB |
| hf_full | Qwen3-VL-2B | ~75h | ~62GB |
| hf_lora_8b | Qwen3-VL-8B | ~80h | ~63GB |

**~20x training speedup** due to Unsloth's customized data collator and kernel optimizations.


### Inference Benchmark

> 100 MMMU samples, Qwen3-VL-2B full fine-tuned checkpoint.

| Backend | Tokens/sec | Total Time | Peak VRAM |
|---------|------------|------------|-----------|
| HuggingFace | 5.9 | 57m 32s | ~5.3GB |
| Unsloth | 27.4 | 11m 06s | ~5.3GB |

**~5x inference speedup** with Unsloth's `FastVisionModel.for_inference()`.

## Setup

```bash
# Create virtual environment with uv
uv venv --python 3.11
uv sync --all-gropus
source .venv/bin/activate

# Set wandb API key
echo "WANDB_API_KEY=your_key_here" > .env
```

## Quick Start

### 1. Run Training

```bash
# with lora
python scripts/train_unsloth.py --config configs/unsloth_lora.yaml
python scripts/train_hf.py --config configs/hf_lora.yaml

# full fine-tuning
python scripts/train_unsloth.py --config configs/unsloth_full.yaml
python scripts/train_hf.py --config configs/hf_full.yaml

# with 8b model and lora
python scripts/train_unsloth.py --config configs/unsloth_lora_8b.yaml
python scripts/train_hf.py --config configs/hf_lora_8b.yaml

```

### 2. Benchmark Inference

```bash
# Load Unsloth-trained model with HF API (no Unsloth optimizations)
python scripts/benchmark_inference_hf.py --checkpoints checkpoints/unsloth_full/final
# Load Unsloth-trained model with Unsloth API (with optimizations)
python scripts/benchmark_inference_unsloth.py --checkpoints checkpoints/unsloth_full/final
```

### 3. Generate Visualizations

```bash
python scripts/visualize_results.py --results_dir results --output_dir outputs
```

## Configuration

All experiments inherit from `configs/base.yaml`:

| Config | use_unsloth | use_lora | pre-trained model |
|--------|-------------|----------|---------------------|
| `unsloth_lora.yaml` | ✓ | ✓ | unsloth/Qwen3-VL-2B-Instruct |
| `unsloth_full.yaml` | ✓ | ✗ | unsloth/Qwen3-VL-2B-Instruct |
| `hf_lora.yaml` | ✗ | ✓ | Qwen/Qwen3-VL-2B-Instruct |
| `hf_full.yaml` | ✗ | ✗ | Qwen/Qwen3-VL-2B-Instruct |
| `unsloth_lora_8b.yaml` | ✓ | ✓ | unsloth/Qwen3-VL-8B-Instruct |
| `hf_lora_8b.yaml` | ✗ | ✓ | Qwen/Qwen3-VL-8B-Instruct |

### Key Settings

- **Model**: Qwen/Qwen3-VL-2B-Instruct (or 8B variant)
- **Dataset**: unsloth/LaTeX_OCR
- **Mixed Precision**: bf16 compute, fp32 master weights
- **Flash Attention**: Enabled

## Project Structure

```
poc_unsloth/
├── configs/
│   ├── base.yaml           # Shared settings
│   ├── unsloth_lora.yaml
│   ├── unsloth_full.yaml
│   ├── hf_lora.yaml
│   └── hf_full.yaml
├── docs/
│   └── UNSLOTH_CAVEATS.md  # Known issues & gotchas
├── src/poc_unsloth/
│   ├── config.py           # Config loading
│   └── data.py             # LaTeX OCR dataset handling
├── scripts/
│   ├── train_unsloth.py    # Unsloth training script
│   ├── train_hf.py         # Standard HF training script
│   ├── benchmark_inference.py
│   └── visualize_results.py
├── checkpoints/                # Checkpoints
└── results/                # Benchmark figures
```

> [!TIP]
> See [`docs/UNSLOTH_CAVEATS.md`](docs/UNSLOTH_CAVEATS.md) for known issues with Unsloth (caching, import side-effects, etc.).

## Requirements

- Python 3.11
- CUDA-capable GPU with ≥40GB VRAM (for LoRA variants)
- Full fine-tuning requires ≥70GB VRAM
