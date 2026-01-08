"""Data loading and preprocessing for VLM training.

Uses unsloth/LaTeX_OCR dataset with correct format for each training mode:
- Unsloth: Images embedded in message content (per notebook)
- HuggingFace: Separate 'images' column (TRL standard)
"""

from typing import Any

from datasets import Dataset
from datasets import load_dataset


def convert_for_unsloth(sample: dict[str, Any]) -> dict[str, Any]:
    """Convert dataset sample for Unsloth training.

    Unsloth's UnslothVisionDataCollator expects images embedded in content:
    {"type": "image", "image": <PIL Image>}

    Returns dict with 'messages' key only (no separate 'images' column).
    """
    instruction = "Write the LaTeX representation for this image."

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": instruction},
                {"type": "image", "image": sample["image"]},  # Embedded PIL image
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": sample["text"]},
            ],
        },
    ]
    return {"messages": conversation}


def convert_for_trl(sample: dict[str, Any]) -> dict[str, Any]:
    """Convert dataset sample for TRL/HuggingFace training.

    TRL expects:
    - messages: with image placeholder {"type": "image"}
    - images: separate column with list of PIL images

    Returns dict with 'messages' and 'images' keys.
    """
    instruction = "Write the LaTeX representation for this image."

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},  # Placeholder only
                {"type": "text", "text": instruction},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": sample["text"]},
            ],
        },
    ]
    return {
        "messages": messages,
        "images": [sample["image"]],  # Separate column
    }


def load_dataset_unsloth(max_samples: int | None = None) -> list[dict]:
    """Load dataset for Unsloth training.

    Returns list of dicts (not HF Dataset) with embedded images in messages.
    This is the format used in the official Unsloth notebook.
    """
    dataset = load_dataset("unsloth/LaTeX_OCR", split="train")

    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    return [convert_for_unsloth(sample) for sample in dataset]


def load_dataset_hf(max_samples: int | None = None) -> Dataset:
    """Load dataset for HuggingFace/TRL training.

    Returns HF Dataset with separate 'images' column.
    This is the standard TRL VLM format.
    """
    dataset = load_dataset("unsloth/LaTeX_OCR", split="train")

    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    converted = [convert_for_trl(sample) for sample in dataset]
    return Dataset.from_list(converted)
