"""MMMU inference script with speed, accuracy, and generated texts (Unsloth backend).

Runs inference on MMMU validation samples, measuring:
- Speed (tokens/sec, latency)
- Accuracy (comparing predictions to ground truth)
- Generated texts (saved per sample)

Usage:
    python scripts/inference_mmmu_unsloth.py --model checkpoints/unsloth_full/final --num_samples 10
    python scripts/inference_mmmu_unsloth.py --model Qwen/Qwen3-VL-8B-Instruct --num_samples 10
"""

# ruff: noqa: I001
# unsloth imports must be put on top (before trl imports)
from unsloth import FastVisionModel

import argparse
import json
from pathlib import Path
import re
import time

from datasets import load_dataset
import torch
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="MMMU inference with metrics (Unsloth backend)")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model path (local checkpoint) or HuggingFace repo ID",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=10,
        help="Number of samples to evaluate",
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
        default="results/mmmu",
        help="Output directory for results",
    )
    return parser.parse_args()


def get_model_name(model_path: str) -> str:
    """Extract a clean model name for output files."""
    # If it's a local path, use parent folder name
    if Path(model_path).exists():
        return Path(model_path).parent.name
    # If it's a HF repo ID, use the model name part
    return model_path.replace("/", "_")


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
                options = example.get("options", [])
                if options:
                    options_text = "\n".join([f"{chr(65 + i)}. {opt}" for i, opt in enumerate(options)])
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
                        "id": len(samples),
                        "messages": messages,
                        "image": image,
                        "question": question,
                        "answer": example["answer"],
                        "options": options,
                        "subject": subject,
                    }
                )

        except Exception as e:
            print(f"Skipping {subject}: {e}")

    return samples


def extract_answer(text: str) -> str:
    """Extract the answer letter from generated text."""
    # Look for patterns like "A", "The answer is A", "Answer: A", etc.
    text = text.strip().upper()

    # Direct letter match at start
    if text and text[0] in "ABCDEFGH":
        return text[0]

    # Pattern matching
    patterns = [
        r"(?:THE\s+)?ANSWER\s*(?:IS|:)\s*([A-H])",
        r"OPTION\s*([A-H])",
        r"\(([A-H])\)",
        r"^([A-H])[\.\)\s]",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1)

    return text[:1] if text else ""


def run_inference(
    model_path: str,
    samples: list[dict],
    max_new_tokens: int,
) -> dict:
    """Run inference and collect speed, accuracy, and generated texts.

    Returns:
        Dictionary with metrics and sample outputs.
    """
    print(f"\nRunning inference (Unsloth): {model_path}")

    # Load model with Unsloth
    start_load = time.time()
    model, tokenizer = FastVisionModel.from_pretrained(
        model_path,
        load_in_4bit=False,
    )
    load_time = time.time() - start_load

    # Enable optimized inference mode
    FastVisionModel.for_inference(model)

    total_input_tokens = 0
    total_output_tokens = 0
    total_time = 0
    correct = 0
    sample_outputs = []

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

            # Decode generated text
            input_len = inputs["input_ids"].shape[1]
            generated_ids = outputs[0, input_len:]
            generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

            # Calculate tokens
            output_len = outputs.shape[1]
            new_tokens = output_len - input_len

            total_input_tokens += input_len
            total_output_tokens += new_tokens
            total_time += gen_time

            # Check accuracy
            predicted_answer = extract_answer(generated_text)
            ground_truth = sample["answer"].strip().upper()
            is_correct = predicted_answer == ground_truth
            if is_correct:
                correct += 1

            # Store sample output
            sample_outputs.append(
                {
                    "id": sample["id"],
                    "subject": sample["subject"],
                    "question": sample["question"][:200] + "..."
                    if len(sample["question"]) > 200
                    else sample["question"],
                    "ground_truth": ground_truth,
                    "predicted": predicted_answer,
                    "generated_text": generated_text,
                    "is_correct": is_correct,
                    "generation_time_sec": gen_time,
                    "output_tokens": new_tokens,
                }
            )

    # Calculate metrics
    tokens_per_sec = total_output_tokens / total_time if total_time > 0 else 0
    accuracy = correct / len(samples) if samples else 0
    peak_memory = torch.cuda.max_memory_allocated() / 1024 / 1024 if torch.cuda.is_available() else 0

    results = {
        "model": model_path,
        "backend": "unsloth",
        "num_samples": len(samples),
        "metrics": {
            "accuracy": accuracy,
            "correct": correct,
            "total": len(samples),
            "tokens_per_second": tokens_per_sec,
            "avg_time_per_token_ms": (1000 / tokens_per_sec) if tokens_per_sec > 0 else 0,
            "total_time_seconds": total_time,
            "total_input_tokens": int(total_input_tokens),
            "total_output_tokens": int(total_output_tokens),
            "model_load_time_seconds": load_time,
            "peak_memory_mb": peak_memory,
        },
        "samples": sample_outputs,
    }

    print(f"  Accuracy: {accuracy:.1%} ({correct}/{len(samples)})")
    print(f"  Tokens/sec: {tokens_per_sec:.2f}")
    print(f"  Peak memory: {peak_memory:.0f} MB")

    # Cleanup
    del model
    torch.cuda.empty_cache()

    return results


def main() -> None:
    """Main inference function."""
    args = parse_args()

    # Load test samples
    print(f"Loading {args.num_samples} MMMU test samples...")
    samples = load_mmmu_samples(args.num_samples)
    print(f"Loaded {len(samples)} samples with images")

    # Run inference
    results = run_inference(args.model, samples, args.max_new_tokens)

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = get_model_name(args.model)
    results_file = output_dir / f"mmmu_inference_unsloth_{model_name}.json"
    with results_file.open("w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {results_file}")

    # Print summary
    print("\n=== MMMU Inference Results (Unsloth) ===")
    m = results["metrics"]
    print(f"Accuracy:    {m['accuracy']:.1%} ({m['correct']}/{m['total']})")
    print(f"Tokens/sec:  {m['tokens_per_second']:.2f}")
    print(f"Peak memory: {m['peak_memory_mb']:.0f} MB")

    # Show sample outputs
    print("\n--- Sample Outputs ---")
    for s in results["samples"][:5]:
        status = "✓" if s["is_correct"] else "✗"
        print(f"\n[{s['id']}] {s['subject']} {status}")
        print(f"  GT: {s['ground_truth']}, Pred: {s['predicted']}")
        print(f"  Generated: {s['generated_text'][:100]}...")


if __name__ == "__main__":
    main()
