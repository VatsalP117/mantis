"""Robust Qwen3.5 processor loader that works both with and without torchvision.

On Colab (where torchvision is preinstalled), `AutoProcessor.from_pretrained("Qwen/Qwen3.5-0.8B")`
works directly. On lightweight macOS/CI installs without torchvision, Hugging Face's
`AutoProcessor` fails only because of `Qwen3VLVideoProcessor`. `Qwen35LiteProcessor`
provides the exact same `apply_chat_template(...)` + `__call__(text=..., images=..., ...)`
interface using `AutoTokenizer` + `Qwen2VLImageProcessorPil` with zero video dependencies.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, Qwen2VLImageProcessorPil


class Qwen35LiteProcessor:
    """Image + text processor wrapper matching Qwen3.5 AutoProcessor without video/torchvision."""

    def __init__(
        self,
        tokenizer: Any,
        image_processor: Qwen2VLImageProcessorPil,
        *,
        image_token: str = "<|image_pad|>",
    ) -> None:
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.image_token = image_token
        self.image_token_id = int(tokenizer.convert_tokens_to_ids(image_token))
        self.merge_size = int(getattr(image_processor, "merge_size", 2))

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> Any:
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )

    def __call__(
        self,
        *,
        text: Sequence[str],
        images: Sequence[Image.Image],
        padding: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        if len(text) != len(images):
            raise ValueError(f"Expected equal text ({len(text)}) and images ({len(images)}) counts")

        pixel_chunks: list[torch.Tensor] = []
        grid_chunks: list[torch.Tensor] = []
        expanded_texts: list[str] = []

        merge_area = self.merge_size * self.merge_size
        for prompt, img in zip(text, images):
            img_out = self.image_processor(images=img, return_tensors="pt")
            pv = img_out["pixel_values"]
            thw = img_out["image_grid_thw"]
            n_vis = int(thw[0].prod().item()) // merge_area
            if self.image_token not in prompt:
                raise ValueError(f"Prompt missing image placeholder {self.image_token!r}")
            expanded_texts.append(prompt.replace(self.image_token, self.image_token * n_vis, 1))
            pixel_chunks.append(pv)
            grid_chunks.append(thw)

        tok_out = self.tokenizer(
            expanded_texts,
            padding=padding,
            return_tensors=return_tensors,
        )
        input_ids = tok_out["input_ids"]
        mm_token_type_ids = (input_ids == self.image_token_id).to(dtype=torch.int32)
        return {
            "input_ids": input_ids,
            "attention_mask": tok_out["attention_mask"],
            "pixel_values": torch.cat(pixel_chunks, dim=0),
            "image_grid_thw": torch.cat(grid_chunks, dim=0),
            "mm_token_type_ids": mm_token_type_ids,
        }


def load_qwen35_processor(model_id: str = "Qwen/Qwen3.5-0.8B") -> Any:
    """Load HF Qwen3.5 AutoProcessor, falling back cleanly if torchvision is unavailable."""
    try:
        return AutoProcessor.from_pretrained(model_id)
    except (ImportError, ValueError) as exc:
        if isinstance(exc, ValueError) and "torchvision" not in str(exc).lower():
            raise
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        image_processor = Qwen2VLImageProcessorPil.from_pretrained(model_id)
        return Qwen35LiteProcessor(tokenizer=tokenizer, image_processor=image_processor)
