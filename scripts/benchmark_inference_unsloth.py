"""Inference benchmark script using MMMU dataset (Unsloth backend).

Benchmarks inference speed on trained VLM checkpoints using MMMU
validation samples with correct vision message format.

Uses Unsloth's FastVisionModel for optimized inference.

Note: This script is kept separate from the HF version because Unsloth
aggressively patches torch/transformers on import. See docs/UNSLOTH_CAVEATS.md.

Usage:
    python scripts/benchmark_inference_unsloth.py --checkpoints checkpointsunsloth_lora/final --num_samples 100
"""

# ruff: noqa: I001
# unsloth imports must be put on top (before trl imports)
from unsloth import FastVisionModel

import argparse
import json
from pathlib import Path
import time

from datasets import load_dataset
import torch
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Benchmark inference speed (Unsloth backend)")
    parser.add_argument(
        "--checkpoints",
        type=str,
        nargs="+",
        required=True,
        help="Paths to model checkpoints",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="Number of samples to benchmark",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results",
        help="Output directory for results",
    )
    return parser.parse_args()


def load_mmmu_samples(num_samples: int) -> list[dict]:
    """Load MMMU validation samples with correct vision format.

    Returns samples formatted for VLM inference with proper content structure.
    """
    # MMMU subjects
    subjects = [
        "Accounting",
        "Agriculture",
        "Architecture_and_Engineering",
        "Art",
        "Art_Theory",
        "Basic_Medical_Science",
        "Biology",
        "Chemistry",
        "Clinical_Medicine",
        "Computer_Science",
        "Design",
        "Diagnostics_and_Laboratory_Medicine",
        "Economics",
        "Electronics",
        "Energy_and_Power",
        "Finance",
        "Geography",
        "History",
        "Literature",
        "Manage",
        "Marketing",
        "Materials",
        "Math",
        "Mechanical_Engineering",
        "Music",
        "Pharmacy",
        "Physics",
        "Psychology",
        "Public_Health",
        "Sociology",
    ]

    samples = []

    for subject in subjects:
        if len(samples) >= num_samples:
            break

        try:
            dataset = load_dataset("MMMU/MMMU", subject, split="validation")

            for example in dataset:
                if len(samples) >= num_samples:
                    break

                # Get first available image
                image = None
                for j in range(1, 8):
                    key = f"image_{j}"
                    if key in example and example[key] is not None:
                        image = example[key]
                        break

                if image is None:
                    continue

                # Build question with options
                question = example["question"]
                if example.get("options"):
                    options_text = "\n".join([f"{chr(65 + i)}. {opt}" for i, opt in enumerate(example["options"])])
                    question = f"{question}\n\nOptions:\n{options_text}"

                # Create properly formatted message (content as list of dicts)
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": question},
                        ],
                    }
                ]

                samples.append(
                    {
                        "messages": messages,
                        "image": image,
                        "answer": example["answer"],
                        "subject": subject,
                    }
                )

        except Exception as e:
            print(f"Skipping {subject}: {e}")

    return samples


def benchmark_checkpoint(
    checkpoint_path: str,
    samples: list[dict],
    max_new_tokens: int,
) -> dict:
    """Benchmark inference using Unsloth optimized API.

    Returns:
        Dictionary with timing and throughput metrics.
    """
    print(f"\nBenchmarking (Unsloth): {checkpoint_path}")

    # Load model with Unsloth
    start_load = time.time()
    model, tokenizer = FastVisionModel.from_pretrained(
        checkpoint_path,
        load_in_4bit=False,
    )
    load_time = time.time() - start_load

    # Enable optimized inference mode
    FastVisionModel.for_inference(model)

    total_input_tokens = 0
    total_output_tokens = 0
    total_time = 0

    with torch.no_grad():
        for sample in tqdm(samples, desc="Running inference (Unsloth)"):
            # Prepare input using tokenizer with chat template
            input_text = tokenizer.apply_chat_template(
                sample["messages"],
                add_generation_prompt=True,
            )
            inputs = tokenizer(
                sample["image"],
                input_text,
                add_special_tokens=False,
                return_tensors="pt",
                truncation=False,
            ).to("cuda")

            # Generate with timing
            start = time.time()
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                use_cache=True,
            )
            gen_time = time.time() - start

            # Calculate tokens
            input_len = inputs["input_ids"].shape[1]
            output_len = outputs.shape[1]
            new_tokens = output_len - input_len

            total_input_tokens += input_len
            total_output_tokens += new_tokens
            total_time += gen_time

    # Calculate metrics
    tokens_per_sec = total_output_tokens / total_time if total_time > 0 else 0
    peak_memory = torch.cuda.max_memory_allocated() / 1024 / 1024 if torch.cuda.is_available() else 0

    results = {
        "checkpoint": checkpoint_path,
        "backend": "unsloth",
        "num_samples": len(samples),
        "total_input_tokens": int(total_input_tokens),
        "total_output_tokens": int(total_output_tokens),
        "total_time_seconds": total_time,
        "tokens_per_second": tokens_per_sec,
        "avg_time_per_token_ms": (1000 / tokens_per_sec) if tokens_per_sec > 0 else 0,
        "model_load_time_seconds": load_time,
        "peak_memory_mb": peak_memory,
    }

    print(f"  Tokens/sec: {tokens_per_sec:.2f}")
    print(f"  Peak memory: {peak_memory:.0f} MB")

    # Cleanup
    del model
    torch.cuda.empty_cache()

    return results


def main() -> None:
    """Main benchmark function."""
    args = parse_args()

    # Load test samples
    print(f"Loading {args.num_samples} MMMU test samples...")
    samples = load_mmmu_samples(args.num_samples)
    print(f"Loaded {len(samples)} samples with images")

    # Benchmark each checkpoint
    all_results = []
    for checkpoint in args.checkpoints:
        if Path(checkpoint).exists():
            results = benchmark_checkpoint(checkpoint, samples, args.max_new_tokens)
            all_results.append(results)
        else:
            print(f"Checkpoint not found: {checkpoint}")

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_file = output_dir / "inference_benchmark_unsloth.json"
    with results_file.open("w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nResults saved to {results_file}")

    # Print comparison table
    print("\n=== Inference Benchmark Results (Unsloth) ===")
    print(f"{'Checkpoint':<40} {'Tokens/sec':>12} {'Memory (MB)':>12}")
    print("-" * 66)
    for r in all_results:
        name = Path(r["checkpoint"]).parent.name
        print(f"{name:<40} {r['tokens_per_second']:>12.2f} {r['peak_memory_mb']:>12.0f}")


if __name__ == "__main__":
    main()
