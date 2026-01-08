"""Training script for Unsloth VLM mode.

Uses FastVisionModel with UnslothVisionDataCollator for faster training.
Data format is identical to train_hf.py for fair comparison.

Usage:
    python scripts/train_unsloth.py --config configs/unsloth_lora.yaml
"""

# ruff: noqa: I001
# unsloth imports must be put on top (before trl imports)
import os
from dotenv import load_dotenv

load_dotenv()  # Load .env before any other imports

from unsloth import FastVisionModel
from unsloth.trainer import UnslothVisionDataCollator

import argparse
from pathlib import Path
import time

import torch
from trl import SFTConfig
from trl import SFTTrainer

from poc_unsloth.config import Config
from poc_unsloth.data import load_dataset_unsloth


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train VLM with Unsloth")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file",
    )
    return parser.parse_args()


def main() -> None:
    """Main training function."""
    args = parse_args()
    config = Config.from_yaml(args.config)

    print("=== Unsloth VLM Training ===")
    print(f"Model: {config.model.name}")
    print(f"Use LoRA: {config.experiment.use_lora}")

    # Create output directory
    output_dir = Path(config.output.output_dir) / config.experiment.name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set WandB environment variables
    if "wandb" in config.output.report_to:
        os.environ["WANDB_PROJECT"] = config.wandb.project
        if config.wandb.entity:
            os.environ["WANDB_ENTITY"] = config.wandb.entity

    # Load model with Unsloth
    # If not using LoRA, explicitly enable full fine-tuning
    print("\nLoading model with FastVisionModel...")
    start_load = time.time()
    model, tokenizer = FastVisionModel.from_pretrained(
        config.model.name,
        load_in_4bit=False,  # bf16 mode per user request
        use_gradient_checkpointing="unsloth",
        full_finetuning=not config.experiment.use_lora,
    )
    load_time = time.time() - start_load
    print(f"Model loaded in {load_time:.2f}s")

    # Apply LoRA if configured
    if config.experiment.use_lora:
        print(f"\nApplying LoRA with r={config.lora.r}...")
        model = FastVisionModel.get_peft_model(
            model,
            finetune_vision_layers=True,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            r=config.lora.r,
            lora_alpha=config.lora.lora_alpha,
            lora_dropout=config.lora.lora_dropout,
            bias=config.lora.bias,
            random_state=42,
            use_rslora=False,
            loftq_config=None,
        )

    # Load dataset - SAME FORMAT as HuggingFace script
    print("\nLoading dataset...")
    dataset = load_dataset_unsloth(max_samples=config.data.max_train_samples)
    print(f"Loaded {len(dataset)} samples")

    # Set up trainer
    FastVisionModel.for_training(model)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=dataset,
        args=SFTConfig(
            run_name=f"{config.model.name.split('/')[-1]}_{config.experiment.name}",
            output_dir=str(output_dir),
            per_device_train_batch_size=config.training.per_device_train_batch_size,
            gradient_accumulation_steps=config.training.gradient_accumulation_steps,
            warmup_ratio=config.training.warmup_ratio,
            num_train_epochs=config.training.num_epochs,
            learning_rate=config.training.learning_rate,
            logging_steps=config.training.logging_steps,
            optim="adamw_torch",  # Same as HF - no optimizer quantization
            weight_decay=config.training.weight_decay,
            lr_scheduler_type=config.training.lr_scheduler_type,
            seed=42,
            bf16=config.training.bf16,
            fp16=config.training.fp16,
            max_grad_norm=config.training.max_grad_norm,
            save_strategy=config.training.save_strategy,
            save_steps=config.training.save_steps,
            save_total_limit=config.training.save_total_limit,
            report_to=config.output.report_to,
            # CRITICAL for vision finetuning with Unsloth:
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=None,  # Same as HF - no truncation
            dataloader_num_workers=8,
            dataloader_pin_memory=True,
        ),
    )

    # Train
    print("\nStarting training...")
    start_train = time.time()
    trainer_stats = trainer.train()
    train_time = time.time() - start_train

    # Log results
    print("\n=== Training Complete ===")
    print(f"Training time: {train_time:.2f}s")
    print(f"Final loss: {trainer_stats.training_loss:.4f}")

    # Save final model
    final_dir = output_dir / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Model saved to {final_dir}")

    # Save timing info
    samples_per_second = len(dataset) / train_time if train_time > 0 else 0
    timing_file = output_dir / "timing.txt"
    with timing_file.open("w") as f:
        f.write(f"load_time_seconds: {load_time:.2f}\n")
        f.write(f"train_time_seconds: {train_time:.2f}\n")
        f.write(f"samples_per_second: {samples_per_second:.2f}\n")
        f.write(f"final_loss: {trainer_stats.training_loss:.4f}\n")
        f.write(f"peak_memory_mb: {torch.cuda.max_memory_allocated() / 1024 / 1024:.0f}\n")
        f.write(f"use_unsloth: {config.experiment.use_unsloth}\n")
        f.write(f"use_lora: {config.experiment.use_lora}\n")


if __name__ == "__main__":
    main()
