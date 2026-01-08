# Unsloth vs HuggingFace Training Comparison

This document summarizes the configurations and expected impacts for the VLM Proof-of-Concept.

## 1. Training Configuration Comparison

| Setting | Unsloth (`train_unsloth.py`) | HuggingFace (`train_hf.py`) |
|---------|------------------------------|------------------------------|
| **Model Loading** | `FastVisionModel.from_pretrained(load_in_4bit=False)` | `AutoModelForImageTextToText(dtype=torch.bfloat16)` |
| **Attention** | Flash Attention 2 (explicitly set) | Flash Attention 2 (explicitly set) |
| **Precision** | `bf16=True, fp16=False` | `bf16=True, fp16=False` |
| **Optimizer** | `adamw_torch` (Standard) | `adamw_torch` (Standard) |
| **Gradient Checkpointing** | `use_gradient_checkpointing="unsloth"` (Optimized) | `model.gradient_checkpointing_enable()` (Standard) |
| **Data Collator** | `UnslothVisionDataCollator` (Optimized) | TRL's Default |
| **max_length** | `None` (No truncation) | `None` (No truncation) |
| **remove_unused_columns** | `False` | `False` |

## 2. Technical Impact Analysis

| Aspect | Unsloth Mode | HuggingFace Mode | Speed Impact |
|--------|--------------|-------------------|--------------|
| **Kernels** | Custom CUDA kernels for Attention, RoPE, Cross Entropy | Standard PyTorch/Transformers implementations | **High** (Unsloth is faster) |
| **Memory** | Smart gradient offloading and optimized checkpointing | Standard gradient checkpointing (if enabled) | **Medium** (Unsloth saves VRAM) |
| **Data Handling** | Batched vision processing via custom collator | Standard TRL vision processing | **Low** |
| **Optimizer** | `adamw_torch` (standard) | `adamw_torch` (standard) | **Identical** |

## Conclusion
Both modes are now aligned to use **pure bf16** without any quantization or 8-bit optimizers. The observed speedup with Unsloth is purely due to its optimized CUDA kernels and memory-efficient training path.
