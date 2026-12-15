"""MantisPointerModel: Qwen3.5 backbone (no lm_head) + CrossAttentionPointerHead.

Uses Hugging Face's Qwen3_5Model directly so we never allocate or compute the
~248k-vocab lm_head logits during training or inference. Extracts visual patch
hidden states and the final instruction-conditioned query hidden state cleanly
across variable-aspect-ratio batches with 3D M-RoPE intact.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from transformers import Qwen3_5Config, Qwen3_5Model

from mantis.model.pointer_head import CrossAttentionPointerHead, PointerHeadOutput


def build_tiny_qwen3_5_config(
    *,
    vocab_size: int = 512,
    hidden_size: int = 128,
    num_hidden_layers: int = 4,
    vision_depth: int = 2,
    vision_hidden_size: int = 128,
    patch_size: int = 16,
    spatial_merge_size: int = 2,
) -> Qwen3_5Config:
    """Build a compact Qwen3_5Config preserving exact architectural invariants.

    Keeps the exact Qwen3.5-0.8B vision geometry (patch_size=16, spatial_merge_size=2
    -> 32 px/token), hybrid linear_attention + full_attention layer schedule, and
    3D multimodal RoPE so local M4 sanity checks test the real backbone codepath
    at 0 Colab credits.
    """
    return Qwen3_5Config(
        image_token_id=vocab_size - 4,
        video_token_id=vocab_size - 3,
        vision_start_token_id=vocab_size - 2,
        vision_end_token_id=vocab_size - 1,
        text_config={
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": hidden_size // 4,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": hidden_size // 4,
            "linear_value_head_dim": hidden_size // 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "max_position_embeddings": 2048,
            "use_cache": False,
        },
        vision_config={
            "depth": vision_depth,
            "hidden_size": vision_hidden_size,
            "intermediate_size": vision_hidden_size * 2,
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": patch_size,
            "spatial_merge_size": spatial_merge_size,
            "temporal_patch_size": 2,
            "out_hidden_size": hidden_size,
            "num_position_embeddings": 256,
        },
    )


class MantisPointerModel(nn.Module):
    """End-to-end Mantis single-pass visual pointer model on Qwen3.5."""

    def __init__(
        self,
        backbone: Qwen3_5Model,
        *,
        proj_dim: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.config = backbone.config
        self.hidden_size = int(backbone.config.text_config.hidden_size)
        self.image_token_id = int(backbone.config.image_token_id)
        self.spatial_merge_size = int(backbone.config.vision_config.spatial_merge_size)
        self.pointer_head = CrossAttentionPointerHead(
            hidden_size=self.hidden_size,
            proj_dim=proj_dim,
            dropout=dropout,
        )

    @classmethod
    def from_pretrained_backbone(
        cls,
        model_id: str = "Qwen/Qwen3.5-0.8B",
        *,
        proj_dim: int = 256,
        dropout: float = 0.0,
        **from_pretrained_kwargs: Any,
    ) -> "MantisPointerModel":
        """Load pretrained Qwen3.5 backbone (without lm_head) and attach pointer head."""
        backbone = Qwen3_5Model.from_pretrained(model_id, **from_pretrained_kwargs)
        return cls(backbone=backbone, proj_dim=proj_dim, dropout=dropout)

    def freeze_backbone(self) -> None:
        """Freeze all backbone weights (vision + LLM) for pointer-head-only training."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self, *, unfreeze_vision: bool = True, unfreeze_llm: bool = True) -> None:
        """Selectively unfreeze vision encoder and/or language model backbone."""
        for param in self.backbone.visual.parameters():
            param.requires_grad = unfreeze_vision
        for param in self.backbone.language_model.parameters():
            param.requires_grad = unfreeze_llm

    def extract_visual_and_query_states(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        image_grid_thw: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        query_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
        """Slice visual patch states and final query state per sample with autograd intact.

        Supports variable-resolution images in the same batch as well as either
        left-padded or right-padded token sequences.
        """
        batch_size, seq_len, hidden_dim = hidden_states.shape
        if image_grid_thw.ndim != 2 or image_grid_thw.shape[0] != batch_size:
            raise ValueError(
                f"Expected one image per batch item: image_grid_thw shape "
                f"{tuple(image_grid_thw.shape)} for batch_size={batch_size}"
            )

        grid_hws: list[tuple[int, int]] = []
        vis_slices: list[torch.Tensor] = []
        qry_slices: list[torch.Tensor] = []

        for b in range(batch_size):
            vis_pos = (input_ids[b] == self.image_token_id).nonzero(as_tuple=False).squeeze(-1)
            gh = int(image_grid_thw[b, 1].item()) // self.spatial_merge_size
            gw = int(image_grid_thw[b, 2].item()) // self.spatial_merge_size
            expected_n = gh * gw
            if int(vis_pos.numel()) != expected_n:
                raise ValueError(
                    f"Sample {b}: found {int(vis_pos.numel())} image tokens in input_ids "
                    f"but image_grid_thw implies {gh}x{gw}={expected_n} merged visual patches"
                )
            grid_hws.append((gh, gw))
            vis_slices.append(hidden_states[b, vis_pos])

            if query_positions is not None:
                q_idx = int(query_positions[b].item())
            elif attention_mask is not None:
                valid = (attention_mask[b] > 0).nonzero(as_tuple=False).squeeze(-1)
                if valid.numel() == 0:
                    raise ValueError(f"Sample {b} has an all-zero attention_mask")
                q_idx = int(valid[-1].item())
            else:
                q_idx = seq_len - 1
            qry_slices.append(hidden_states[b, q_idx])

        n_max = max(v.shape[0] for v in vis_slices)
        visual_hidden = hidden_states.new_zeros((batch_size, n_max, hidden_dim))
        visual_mask = torch.zeros((batch_size, n_max), device=hidden_states.device, dtype=torch.bool)

        for b, v in enumerate(vis_slices):
            n_b = v.shape[0]
            visual_hidden[b, :n_b] = v
            visual_mask[b, :n_b] = True

        query_hidden = torch.stack(qry_slices, dim=0)
        return visual_hidden, query_hidden, visual_mask, grid_hws

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        query_positions: torch.Tensor | None = None,
        local_window_radius: int = 1,
    ) -> PointerHeadOutput:
        """Run single-pass backbone prefill + cross-attention pointer head."""
        if mm_token_type_ids is None:
            # Qwen3.5 requires mm_token_type_ids (1 at image tokens, 0 elsewhere) for 3D M-RoPE
            mm_token_type_ids = (input_ids == self.image_token_id).to(dtype=torch.int32)

        backbone_trainable = any(p.requires_grad for p in self.backbone.parameters())
        if backbone_trainable:
            backbone_out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                use_cache=False,
            )
            hidden_states = backbone_out.last_hidden_state
        else:
            with torch.no_grad():
                backbone_out = self.backbone(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    mm_token_type_ids=mm_token_type_ids,
                    use_cache=False,
                )
            hidden_states = backbone_out.last_hidden_state.detach()

        visual_hidden, query_hidden, visual_mask, grid_hws = self.extract_visual_and_query_states(
            hidden_states=hidden_states,
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            query_positions=query_positions,
        )

        return self.pointer_head(
            visual_hidden=visual_hidden,
            query_hidden=query_hidden,
            grid_hws=grid_hws,
            visual_mask=visual_mask,
            local_window_radius=local_window_radius,
        )

    def save_pointer_head(self, save_dir: str | Path) -> Path:
        """Save pointer head weights (safetensors) + JSON metadata for Colab/MLX transfer."""
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tensors = {k: v.detach().cpu().contiguous() for k, v in self.pointer_head.state_dict().items()}
        save_safetensors(tensors, str(out_dir / "pointer_head.safetensors"))
        meta = {
            "hidden_size": self.pointer_head.hidden_size,
            "proj_dim": self.pointer_head.proj_dim,
            "dropout": self.pointer_head.dropout_p,
            "backbone_model_type": getattr(self.config, "model_type", "qwen3_5"),
        }
        (out_dir / "pointer_head_config.json").write_text(json.dumps(meta, indent=2) + "\n")
        return out_dir

    def load_pointer_head(self, load_dir: str | Path) -> None:
        """Load pointer head weights from a directory saved by save_pointer_head."""
        in_dir = Path(load_dir)
        state = load_safetensors(str(in_dir / "pointer_head.safetensors"))
        self.pointer_head.load_state_dict(state, strict=True)
