"""Configuration management for Unsloth VLM POC.

Handles loading YAML configs with inheritance support.
"""

from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base dict."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_yaml_with_inheritance(config_path: str | Path) -> dict[str, Any]:
    """Load YAML config with _base_ inheritance support.

    Args:
        config_path: Path to the config file.

    Returns:
        Merged configuration dictionary.
    """
    config_path = Path(config_path)

    with config_path.open() as f:
        config = yaml.safe_load(f)

    if config is None:
        config = {}

    # Handle inheritance
    if "_base_" in config:
        base_path = config_path.parent / config.pop("_base_")
        base_config = load_yaml_with_inheritance(base_path)
        config = _deep_merge(base_config, config)

    return config


@dataclass
class ModelConfig:
    """Model configuration."""

    name: str = "Qwen/Qwen3-VL-8B-Instruct"
    attn_implementation: str = "flash_attention_2"
    max_length: int = 2048


@dataclass
class TrainingConfig:
    """Training hyperparameters."""

    num_epochs: int = 3
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    lr_scheduler_type: str = "cosine"
    bf16: bool = True
    fp16: bool = False
    max_grad_norm: float = 1.0
    logging_steps: int = 10
    eval_strategy: str = "steps"
    eval_steps: int = 100
    save_strategy: str = "steps"
    save_steps: int = 500
    save_total_limit: int = 2


@dataclass
class LoraConfig:
    """LoRA configuration."""

    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class DataConfig:
    """Dataset configuration."""

    dataset_name: str = "HuggingFaceH4/llava-instruct-mix-vsft"
    splits: list[str] = field(default_factory=lambda: ["train"])
    max_train_samples: int | None = None


@dataclass
class ExperimentConfig:
    """Experiment flags."""

    name: str = "default"
    use_unsloth: bool = False
    use_lora: bool = True


@dataclass
class OutputConfig:
    """Output configuration."""

    output_dir: str = "checkpoints"
    report_to: str | list[str] = field(default_factory=lambda: ["wandb"])

    def __post_init__(self):
        """Normalize report_to configuration."""
        # Handle case where yaml parses "none" as string but user might want list
        # or if user provides ["none"] as list, normalize to "none" for transformers
        if self.report_to == ["none"]:
            self.report_to = "none"

        # If it's a string "none", explicitly keep it as "none"
        if isinstance(self.report_to, str) and self.report_to.lower() == "none":
            self.report_to = "none"


@dataclass
class WandbConfig:
    """Weights & Biases configuration."""

    project: str = "poc-unsloth-vlm"
    entity: str | None = None


@dataclass
class Config:
    """Complete configuration."""

    model: ModelConfig
    training: TrainingConfig
    lora: LoraConfig
    data: DataConfig
    experiment: ExperimentConfig
    wandb: WandbConfig
    output: OutputConfig

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> "Config":
        """Load configuration from YAML file.

        Args:
            config_path: Path to config file.

        Returns:
            Config instance.
        """
        raw = load_yaml_with_inheritance(config_path)

        return cls(
            model=ModelConfig(**raw.get("model", {})),
            training=TrainingConfig(**raw.get("training", {})),
            lora=LoraConfig(**raw.get("lora", {})),
            data=DataConfig(**raw.get("data", {})),
            experiment=ExperimentConfig(**raw.get("experiment", {})),
            wandb=WandbConfig(**raw.get("wandb", {})),
            output=OutputConfig(**raw.get("output", {})),
        )
