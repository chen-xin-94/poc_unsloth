# Unsloth Caveats

> [!IMPORTANT]
> These caveats are based on testing with `unsloth==2026.1.2` and may change in future versions.

## Model & Cache Behavior

- **Automatic cache usage**: Unsloth caches converted models locally. If you request `Qwen/Qwen3-VL-2B-Instruct` but `unsloth/Qwen3-VL-2B-Instruct` exists in your cache, it will use the cached Unsloth version. Clear cached directories if you need a fresh conversion.

## Import Side-Effects

- **Aggressive patching**: `import unsloth` patches not just models but also core APIs (e.g., `torch`, `transformers`). Code that works without Unsloth may break after importing it, even if you don't use Unsloth's models directly.
- **Best practice**: Keep Unsloth scripts isolated (e.g., `train_unsloth.py`) and avoid importing Unsloth in baseline HuggingFace scripts.

## Full Fine-Tuning Flag

- **Explicit `full_finetuning` required**: When using `FastVisionModel.from_pretrained`, you must explicitly set `full_finetuning=True` if not using LoRA. Otherwise, neither full fine-tuning nor LoRA will be applied.

```python
model, tokenizer = FastVisionModel.from_pretrained(
    model_name,
    full_finetuning=not use_lora,  # Required for FFT
)
```
