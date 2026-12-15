"""PyTorch Dataset and collator bridging Phase 3 Parquet shards to MantisPointerModel.

Works in two modes:
1. Full Qwen3.5 mode (Colab Phase 4): pass Hugging Face `AutoProcessor.from_pretrained("Qwen/Qwen3.5-0.8B")`
   to produce exact chat-template `input_ids`, `attention_mask`, `pixel_values`,
   `image_grid_thw`, and `mm_token_type_ids`.
2. Lightweight mode (local unit tests / compact Qwen3.5 config): uses
   `Qwen2VLImageProcessorPil` + deterministic lightweight word encoding so tests run
   with zero model downloads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import Qwen2VLImageProcessorPil

from mantis.data.schema import GroundingRecord, decode_pil_image, read_parquet_shard


class ParquetGroundingDataset(Dataset[dict[str, Any]]):
    """Map-style PyTorch Dataset backed by one or more Phase 3 Parquet shards."""

    def __init__(self, shard_paths: Sequence[str | Path]) -> None:
        if not shard_paths:
            raise ValueError("shard_paths must contain at least one Parquet shard")
        self.records: list[GroundingRecord] = []
        for path in shard_paths:
            self.records.extend(read_parquet_shard(path, load_image_bytes=True))
        if not self.records:
            raise ValueError("Loaded 0 grounding records from provided shards")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        rec = self.records[index]
        if rec.image_bytes is None:
            raise ValueError(f"Record {rec.sample_id} is missing embedded image_bytes")
        image = decode_pil_image(rec.image_bytes)
        return {
            "sample_id": rec.sample_id,
            "image": image,
            "instruction": rec.instruction,
            "bbox_norm": rec.bbox_norm,
            "point_norm": rec.point_norm,
            "image_size": (image.width, image.height),
            "record": rec,
        }


def _default_hash_tokenizer(text: str, vocab_limit: int) -> list[int]:
    tokens = [2]
    for word in text.lower().split():
        h = 10 + (sum(ord(c) * (idx + 1) for idx, c in enumerate(word)) % (vocab_limit - 20))
        tokens.append(h)
    tokens.append(3)
    return tokens


class MantisDataCollator:
    """Collate grounding samples into a ready-to-train MantisPointerModel batch."""

    def __init__(
        self,
        *,
        processor: Any | None = None,
        image_processor: Qwen2VLImageProcessorPil | None = None,
        image_token_id: int = 248056,
        vision_start_token_id: int = 248053,
        vision_end_token_id: int = 248054,
        spatial_merge_size: int = 2,
        vocab_size: int = 512,
        pad_token_id: int = 0,
        prompt_prefix: str = "Locate the UI element for this instruction: ",
        text_encoder: Callable[[str], list[int]] | None = None,
    ) -> None:
        self.processor = processor
        self.image_token_id = image_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id
        self.spatial_merge_size = spatial_merge_size
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.prompt_prefix = prompt_prefix
        self.text_encoder = text_encoder

        if processor is None:
            self.image_processor = image_processor or Qwen2VLImageProcessorPil(
                patch_size=16,
                temporal_patch_size=2,
                merge_size=spatial_merge_size,
                size={"shortest_edge": 64 * 64, "longest_edge": 1440 * 900},
            )
        else:
            self.image_processor = None

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        images: list[Image.Image] = [item["image"] for item in batch]
        instructions: list[str] = [item["instruction"] for item in batch]
        bboxes = torch.tensor([item["bbox_norm"] for item in batch], dtype=torch.float32)
        points = torch.tensor([item["point_norm"] for item in batch], dtype=torch.float32)
        image_sizes = [item["image_size"] for item in batch]
        sample_ids = [item["sample_id"] for item in batch]

        if self.processor is not None:
            # Real Hugging Face Qwen3.5 AutoProcessor path for Colab Phase 4
            texts: list[str] = []
            for instr in instructions:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": f"{self.prompt_prefix}{instr}"},
                        ],
                    }
                ]
                try:
                    rendered = self.processor.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                except TypeError:
                    rendered = self.processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                texts.append(rendered)
            encoded = self.processor(
                text=texts,
                images=images,
                padding=True,
                return_tensors="pt",
            )
            image_grid_thw = encoded["image_grid_thw"]
            grid_hws = [
                (
                    int(image_grid_thw[b, 1].item()) // self.spatial_merge_size,
                    int(image_grid_thw[b, 2].item()) // self.spatial_merge_size,
                )
                for b in range(len(batch))
            ]
            out: dict[str, Any] = {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "pixel_values": encoded["pixel_values"],
                "image_grid_thw": image_grid_thw,
                "grid_hws": grid_hws,
                "target_bboxes": bboxes,
                "target_points": points,
                "image_sizes": image_sizes,
                "sample_ids": sample_ids,
            }
            if "mm_token_type_ids" in encoded:
                out["mm_token_type_ids"] = encoded["mm_token_type_ids"]
            return out

        # Lightweight local path (zero HF tokenizer download required)
        assert self.image_processor is not None
        pixel_chunks: list[torch.Tensor] = []
        grid_thws: list[torch.Tensor] = []
        seqs: list[list[int]] = []
        grid_hws = []

        for img, instr in zip(images, instructions):
            proc = self.image_processor(images=img, return_tensors="pt")
            pv = proc["pixel_values"]
            g_thw = proc["image_grid_thw"]
            gh = int(g_thw[0, 1].item()) // self.spatial_merge_size
            gw = int(g_thw[0, 2].item()) // self.spatial_merge_size
            n_vis = gh * gw

            if self.text_encoder is not None:
                text_ids = self.text_encoder(instr)
            else:
                text_ids = _default_hash_tokenizer(instr, self.vocab_size - 10)

            seq = (
                [self.vision_start_token_id]
                + [self.image_token_id] * n_vis
                + [self.vision_end_token_id]
                + text_ids
            )
            pixel_chunks.append(pv)
            grid_thws.append(g_thw)
            seqs.append(seq)
            grid_hws.append((gh, gw))

        max_len = max(len(s) for s in seqs)
        input_ids = torch.full((len(batch), max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for b, seq in enumerate(seqs):
            input_ids[b, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attention_mask[b, : len(seq)] = 1

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": torch.cat(pixel_chunks, dim=0),
            "image_grid_thw": torch.cat(grid_thws, dim=0),
            "grid_hws": grid_hws,
            "target_bboxes": bboxes,
            "target_points": points,
            "image_sizes": image_sizes,
            "sample_ids": sample_ids,
        }
