"""LaTeX OCR sample generation script (HuggingFace backend).

Generates LaTeX representation samples from the LaTeX_OCR dataset.

Usage:
    python scripts/generate_ocr_samples_hf.py --model checkpoints/unsloth_full/final --num_samples 5
    python scripts/generate_ocr_samples_hf.py --model Qwen/Qwen3-VL-2B-Instruct --num_samples 5
"""

import argparse
import json
from pathlib import Path
import time

from datasets import load_dataset
import torch
from tqdm import tqdm
from transformers import AutoModelForImageTextToText
from transformers import AutoProcessor


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Generate LaTeX OCR samples (HF backend)")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model path (local checkpoint) or HuggingFace repo ID",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=5,
        help="Number of samples to generate",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Maximum tokens to generate",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/ocr",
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


def generate_sample(
    model,
    processor,
    image,
    instruction: str,
    max_new_tokens: int,
) -> tuple[str, float, int, int]:
    """Generate text for a single sample.

    Returns:
        Tuple of (generated_text, generation_time_seconds, input_tokens, output_tokens)
    """
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": instruction},
            ],
        }
    ]

    input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(
        text=input_text,
        images=[image],
        return_tensors="pt",
    ).to(model.device)

    input_len = inputs["input_ids"].shape[1]

    start = time.time()
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=1.5,
        min_p=0.1,
        do_sample=True,
    )
    gen_time = time.time() - start

    # Decode only the generated portion
    output_len = outputs.shape[1]
    new_tokens = output_len - input_len
    generated_ids = outputs[0, input_len:]
    generated_text = processor.decode(generated_ids, skip_special_tokens=True)

    return generated_text, gen_time, input_len, new_tokens


def run_generation(
    model_path: str,
    num_samples: int,
    max_new_tokens: int,
    output_dir: Path,
) -> dict:
    """Run sample generation.

    Returns:
        Dictionary with samples and metadata.
    """
    instruction = "Write the LaTeX representation for this image."

    # Load LaTeX_OCR dataset
    print("Loading LaTeX_OCR dataset...")
    dataset = load_dataset("unsloth/LaTeX_OCR", split="train")
    print(f"Dataset size: {len(dataset)}")

    # Select samples
    indices = list(range(min(num_samples, len(dataset))))
    samples_data = [dataset[i] for i in indices]

    # Create images directory
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "model": model_path,
        "backend": "hf",
        "num_samples": len(samples_data),
        "instruction": instruction,
        "samples": [],
    }

    # Load model
    print(f"\nLoading model: {model_path}")
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_path)
    model.eval()

    total_input_tokens = 0
    total_output_tokens = 0
    total_time = 0.0

    print("Generating samples...")
    with torch.no_grad():
        for i, sample in enumerate(tqdm(samples_data, desc="Generating")):
            text, gen_time, input_tokens, output_tokens = generate_sample(
                model, processor, sample["image"], instruction, max_new_tokens
            )

            total_input_tokens += input_tokens
            total_output_tokens += output_tokens
            total_time += gen_time

            # Save image
            image_filename = f"sample_{i}.png"
            image_path = images_dir / image_filename
            sample["image"].save(image_path)

            results["samples"].append(
                {
                    "id": i,
                    "image_path": str(image_path),
                    "ground_truth_latex": sample["text"],
                    "prediction": text,
                    "generation_time_sec": gen_time,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                }
            )

    # Add global metrics
    tokens_per_sec = total_output_tokens / total_time if total_time > 0 else 0
    results["metrics"] = {
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_time_seconds": total_time,
        "tokens_per_second": tokens_per_sec,
    }

    del model
    torch.cuda.empty_cache()

    return results


def main() -> None:
    """Main function."""
    args = parse_args()

    results = run_generation(
        args.model,
        args.num_samples,
        args.max_new_tokens,
        Path(args.output_dir),
    )

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = get_model_name(args.model)
    results_file = output_dir / f"ocr_samples_hf_{model_name}.json"
    with results_file.open("w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {results_file}")

    # Print sample comparisons
    print("\n=== LaTeX OCR Samples ===")
    for s in results["samples"]:
        print(f"\n--- Sample {s['id']} ---")
        print(f"Image: {s['image_path']}")
        print(f"Ground Truth: {s['ground_truth_latex'][:100]}...")
        print(f"Prediction:   {s['prediction'][:100]}...")


if __name__ == "__main__":
    main()
