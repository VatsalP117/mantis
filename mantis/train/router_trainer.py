"""Phase 10 — Pure-PyTorch Trainer & Held-Out Evaluator for Mantis Semantic AX Router.

Trains a text-only `Qwen3_5ForCausalLM` (`0.8B` text decoder, tied `lm_head`, zero vision tower)
with assistant-token-only causal cross-entropy loss (`labels = -100` on prompt tokens) on
`Screen2AX-Tree` + `UiPad` + synthetic everyday macOS + `oasst1` replay.

Evaluates on frozen held-out `eval_uipad_test.jsonl` using exact single-token logit softmax
matching `MantisMLXRouter` 1-to-1:
- `router_acc` (overall + per-route breakdown across `click/press/type/scroll/open/answer/decline/ask`)
- `decide_acc` (overall + `none` rejection accuracy)
- `verify_acc` (`yes/no`)
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
from safetensors.torch import save_file as save_safetensors
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from mantis.runner.ax_serializer import (
    CODE_TO_ROUTE,
    ELEMENT_IDS,
    NONE_ELEMENT_ID,
    ROUTE_CODES,
    VERIFY_LABELS,
)


@dataclass
class RouterTrainConfig:
    """Hyperparameters and paths for Phase 10 / 12 Semantic AX Router fine-tuning (`0.8B` / `2B`)."""

    model_id: str = "Qwen/Qwen3.5-0.8B"
    train_jsonl: Path = Path("data/phase10_router/train.jsonl")
    eval_jsonl: Path = Path("data/phase10_router/eval_uipad_test.jsonl")
    output_dir: Path = Path("artifacts/phase10/mantis_router_run")
    max_seq_len: int = 1024
    max_steps: int = 900
    eval_every: int = 150
    batch_size: int = 8
    grad_accum: int = 4  # effective batch size = 32
    lr: float = 2e-4
    min_lr: float = 1e-5
    warmup_steps: int = 50
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    use_lora: bool = True
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    bf16: bool = True
    seed: int = 42
    max_eval_rows: int = 0  # 0 = evaluate all rows
    pilot_gate_step: int = 150
    pilot_min_gain_pp: float = 10.0
    save_merged_checkpoint: bool = True
    save_every: int = 50
    resume_from: Path | None = None


LORA_TARGET_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
)


class LoRALinear(nn.Module):
    """Lightweight pure-PyTorch LoRA adapter over a frozen `nn.Linear` (zero `peft` dependency)."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(max(1, self.rank))
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        in_f, out_f = base.in_features, base.out_features
        self.lora_A = nn.Parameter(torch.empty((self.rank, in_f), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, self.rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_f = self.dropout(x).to(dtype=self.lora_A.dtype)
        delta = nn.functional.linear(nn.functional.linear(x_f, self.lora_A), self.lora_B)
        return out + (delta * self.scaling).to(dtype=out.dtype)

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        delta = (self.lora_B @ self.lora_A) * self.scaling
        return (self.base.weight.detach().float() + delta.detach().float()).to(
            dtype=self.base.weight.dtype
        )


def apply_lora_to_router(
    model: Qwen3_5ForCausalLM,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
) -> tuple[int, int]:
    """Freeze base weights and wrap all attention/GatedDeltaNet/MLP projections with `LoRALinear`."""
    for p in model.parameters():
        p.requires_grad = False

    wrapped = 0
    for name, module in list(model.model.named_modules()):
        leaf = name.split(".")[-1]
        if isinstance(module, nn.Linear) and leaf in LORA_TARGET_LEAF_NAMES:
            parent_name = ".".join(name.split(".")[:-1])
            parent = model.model.get_submodule(parent_name) if parent_name else model.model
            setattr(
                parent,
                leaf,
                LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout),
            )
            wrapped += 1

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return wrapped, trainable


@torch.no_grad()
def save_lora_adapters(
    model: Qwen3_5ForCausalLM,
    tokenizer: Any,
    save_dir: Path,
    *,
    base_model_id: str = "Qwen/Qwen3.5-2B",
    route_codes: Sequence[str] = ROUTE_CODES,
    trainer_state: dict[str, Any] | None = None,
) -> Path:
    """Save ONLY the compact (~22–45 MB fp16) LoRA adapter tensors + metadata for fast transfer."""
    save_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    rank = 16
    alpha = 32.0
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            rank = mod.rank
            alpha = mod.alpha
            tensors[f"{name}.lora_A"] = mod.lora_A.detach().to(torch.float16).cpu().contiguous()
            tensors[f"{name}.lora_B"] = mod.lora_B.detach().to(torch.float16).cpu().contiguous()
    if not tensors:
        raise ValueError("No LoRALinear modules found on model")
    out_file = save_dir / "lora_adapters.safetensors"
    tmp_file = save_dir / "lora_adapters.tmp.safetensors"
    save_safetensors(tensors, str(tmp_file))
    tmp_file.replace(out_file)
    codes_list = list(route_codes)
    supports_done = "f" in codes_list
    meta = {
        "format": "mantis_router_lora_v2" if supports_done else "mantis_router_lora_v1",
        "schema_version": "v2" if supports_done else "v1",
        "supports_done": supports_done,
        "route_codes": codes_list,
        "base_model_id": base_model_id,
        "rank": rank,
        "alpha": alpha,
        "scaling": alpha / float(max(1, rank)),
        "num_tensors": len(tensors),
    }
    (save_dir / "lora_config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if trainer_state is not None:
        (save_dir / "trainer_state.json").write_text(
            json.dumps(trainer_state, indent=2) + "\n", encoding="utf-8"
        )
    tokenizer.save_pretrained(save_dir)
    return out_file


@torch.no_grad()
def load_lora_adapters(
    model: Qwen3_5ForCausalLM,
    lora_dir_or_parent: str | Path,
) -> tuple[int, dict[str, Any]]:
    """Restore LoRA adapter weights (and optional `trainer_state.json`) onto a LoRA-wrapped model."""
    from safetensors.torch import load_file as load_safetensors

    root = Path(lora_dir_or_parent)
    lora_dir = None
    for cand in (root, root / "latest_lora", root / "best_lora"):
        if (cand / "lora_adapters.safetensors").is_file():
            lora_dir = cand
            break
    if lora_dir is None:
        raise FileNotFoundError(f"No lora_adapters.safetensors found under {root}")

    tensors = load_safetensors(str(lora_dir / "lora_adapters.safetensors"))
    loaded = 0
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            ka = f"{name}.lora_A"
            kb = f"{name}.lora_B"
            if ka not in tensors or kb not in tensors:
                raise KeyError(f"Missing LoRA tensors {ka}/{kb} in {lora_dir}")
            mod.lora_A.data.copy_(tensors[ka].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.data.copy_(tensors[kb].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
            loaded += 1

    state_path = lora_dir / "trainer_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    return loaded, state


@torch.no_grad()
def save_merged_router_checkpoint(
    model: Qwen3_5ForCausalLM,
    tokenizer: Any,
    save_dir: Path,
) -> None:
    """Save a standard `Qwen3_5ForCausalLM` checkpoint with LoRA weights cleanly merged into base."""
    save_dir.mkdir(parents=True, exist_ok=True)
    has_lora = any(isinstance(m, LoRALinear) for m in model.modules())
    if not has_lora:
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        return

    merged_sd: dict[str, torch.Tensor] = {}
    lora_prefixes: set[str] = set()
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            lora_prefixes.add(name)
            merged_sd[f"{name}.weight"] = mod.merged_weight().detach().cpu().contiguous()
            if mod.base.bias is not None:
                merged_sd[f"{name}.bias"] = mod.base.bias.detach().cpu().contiguous()

    for k, v in model.state_dict().items():
        if any(k.startswith(f"{pref}.") for pref in lora_prefixes):
            continue
        if k == "lm_head.weight" and bool(getattr(model.config, "tie_word_embeddings", True)):
            continue
        merged_sd[k] = v.detach().cpu().contiguous()

    save_safetensors(merged_sd, str(save_dir / "model.safetensors"))
    model.config.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Groups sequences of similar length into micro-batches to cut padding waste ~2.5x."""

    def __init__(
        self,
        lengths: Sequence[int],
        *,
        batch_size: int,
        mega_factor: int = 32,
        seed: int = 42,
    ) -> None:
        self.lengths = list(lengths)
        self.batch_size = max(1, int(batch_size))
        self.mega_size = self.batch_size * max(1, int(mega_factor))
        self.seed = int(seed)
        self._epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        batches: list[list[int]] = []
        for start in range(0, len(indices), self.mega_size):
            chunk = indices[start : start + self.mega_size]
            chunk.sort(key=lambda i: self.lengths[i])
            for b_start in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b_start : b_start + self.batch_size])
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def build_tiny_router_text_config(
    *,
    vocab_size: int = 248320,
    hidden_size: int = 128,
    num_hidden_layers: int = 4,
) -> Qwen3_5TextConfig:
    """Compact `Qwen3_5TextConfig` for 0-CU local CPU/MPS training & export sanity checks."""
    return Qwen3_5TextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden_size // 4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=hidden_size // 4,
        linear_value_head_dim=hidden_size // 4,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
        rope_parameters={
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "type": "default",
        },
    )


def load_qwen3_5_text_causal_lm(
    model_id_or_path: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> Qwen3_5ForCausalLM:
    """Load text-only `Qwen3_5ForCausalLM` with minimal host RAM (~3.8 GB for 2B in fp16/bf16).

    For multimodal `Qwen/Qwen3.5-*` VLM checkpoints, streams ONLY `model.language_model.*`
    tensors directly from safetensors onto a `meta`-initialized `Qwen3_5ForCausalLM`
    (skipping `model.visual.*` and `mtp.*` completely and avoiding a duplicate fp32 copy
    that OOM-kills 12.7 GB Colab T4 VMs).
    """
    import gc

    from safetensors import safe_open

    cfg = AutoConfig.from_pretrained(str(model_id_or_path))
    if getattr(cfg, "model_type", "") == "qwen3_5_text":
        return Qwen3_5ForCausalLM.from_pretrained(
            str(model_id_or_path),
            dtype=dtype,
            low_cpu_mem_usage=True,
        )

    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is None:
        raise ValueError(f"Expected qwen3_5_text or VLM config with text_config, got {type(cfg)}")
    text_cfg.tie_word_embeddings = bool(
        getattr(cfg, "tie_word_embeddings", getattr(text_cfg, "tie_word_embeddings", True))
    )

    src_path = Path(model_id_or_path)
    if src_path.is_dir():
        ckpt_dir = src_path
    else:
        from huggingface_hub import snapshot_download

        ckpt_dir = Path(
            snapshot_download(
                str(model_id_or_path),
                allow_patterns=["*.safetensors", "*.json"],
            )
        )

    shards = sorted(ckpt_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in {ckpt_dir}")

    lang_sd: dict[str, torch.Tensor] = {}
    lm_head_weight: torch.Tensor | None = None
    for sf in shards:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.visual.") or k.startswith("visual.") or k.startswith("mtp."):
                    continue
                if k.startswith("model.language_model."):
                    lang_sd[k[len("model.language_model.") :]] = f.get_tensor(k).to(dtype=dtype)
                elif k.startswith("language_model."):
                    lang_sd[k[len("language_model.") :]] = f.get_tensor(k).to(dtype=dtype)
                elif k == "lm_head.weight" and not text_cfg.tie_word_embeddings:
                    lm_head_weight = f.get_tensor(k).to(dtype=dtype)

    if not lang_sd:
        raise RuntimeError(f"No language_model weights found in safetensors under {ckpt_dir}")

    with torch.device("meta"):
        causal_lm = Qwen3_5ForCausalLM(text_cfg)

    missing, unexpected = causal_lm.model.load_state_dict(lang_sd, strict=True, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"Unexpected mismatch loading language_model: {missing=} {unexpected=}")

    # Re-materialize non-persistent rotary buffers on CPU (meta-init leaves inv_freq on meta)
    rotary_cls = type(causal_lm.model.rotary_emb)
    causal_lm.model.rotary_emb = rotary_cls(config=text_cfg)

    if not text_cfg.tie_word_embeddings and lm_head_weight is not None:
        causal_lm.lm_head.load_state_dict({"weight": lm_head_weight}, strict=True, assign=True)
    else:
        causal_lm.lm_head.weight = causal_lm.model.embed_tokens.weight
        causal_lm.tie_weights()

    meta_params = [n for n, p in causal_lm.named_parameters() if p.is_meta]
    meta_bufs = [n for n, b in causal_lm.named_buffers() if b.is_meta]
    if meta_params or meta_bufs:
        raise RuntimeError(f"Unmaterialized meta tensors remain: params={meta_params} bufs={meta_bufs}")

    del lang_sd
    gc.collect()
    return causal_lm


class RouterJsonlDataset(Dataset):
    """Tokenizes `(prefix + suffix, target)` rows with assistant-only loss masking."""

    def __init__(
        self,
        rows: Sequence[dict[str, Any]],
        tokenizer: Any,
        *,
        max_seq_len: int = 1024,
    ) -> None:
        self.rows = list(rows)
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.eos_id = int(im_end) if isinstance(im_end, int) and im_end >= 0 else int(tokenizer.eos_token_id)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        row = self.rows[idx]
        prompt_text = f"{row['prefix']}{row['suffix']}"
        target_text = str(row["target"])

        prompt_ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        target_ids = self.tokenizer.encode(target_text, add_special_tokens=False) + [self.eos_id]

        # If prompt is too long, keep the tail of the prompt (most important: request + task) + head
        max_prompt = max(64, self.max_seq_len - len(target_ids))
        if len(prompt_ids) > max_prompt:
            # Keep system/app head (48 toks) + suffix tail so request/task is NEVER truncated
            head_keep = min(48, max_prompt // 4)
            tail_keep = max_prompt - head_keep
            prompt_ids = prompt_ids[:head_keep] + prompt_ids[-tail_keep:]

        input_ids = prompt_ids + target_ids
        labels = ([-100] * len(prompt_ids)) + target_ids
        return {"input_ids": input_ids, "labels": labels}


def collate_router_batch(
    batch: Sequence[dict[str, list[int]]],
    *,
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    max_len = max(len(item["input_ids"]) for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        seq = item["input_ids"]
        lab = item["labels"]
        n = len(seq)
        input_ids[i, :n] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(lab, dtype=torch.long)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def load_jsonl_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


@torch.no_grad()
def evaluate_router_model(
    model: Qwen3_5ForCausalLM,
    tokenizer: Any,
    eval_rows: Sequence[dict[str, Any]],
    *,
    device: torch.device,
    max_seq_len: int = 1024,
    batch_size: int = 8,
    max_rows: int = 0,
) -> dict[str, Any]:
    """Evaluate exact 1-token logit accuracy across Router, Decide (incl. none), and Verify."""
    model.eval()
    rows = list(eval_rows[:max_rows]) if max_rows > 0 else list(eval_rows)
    if not rows:
        return {"composite_score": 0.0, "n": 0}

    def _tok1(lbl: str) -> int:
        ids = tokenizer.encode(lbl, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Expected 1 token for {lbl!r}, got {ids}")
        return int(ids[0])

    route_toks = {c: _tok1(c) for c in ROUTE_CODES}
    elem_toks = {eid: _tok1(eid) for eid in (*ELEMENT_IDS, NONE_ELEMENT_ID)}
    verify_toks = {v: _tok1(v) for v in VERIFY_LABELS}

    # Filter to 1-token scoring tasks (`router`, `decide`, `verify`) and sort by length to cut padding!
    scored_rows = [r for r in rows if r.get("task") in ("router", "decide", "verify")]
    scored_rows.sort(key=lambda r: len(r.get("prefix", "")) + len(r.get("suffix", "")))
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)

    router_hits, router_total = 0, 0
    route_per_class: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    decide_hits, decide_total = 0, 0
    decide_none_hits, decide_none_total = 0, 0
    verify_hits, verify_total = 0, 0

    for start in range(0, len(scored_rows), batch_size):
        chunk = scored_rows[start : start + batch_size]
        encoded = []
        for r in chunk:
            ids = tokenizer.encode(f"{r['prefix']}{r['suffix']}", add_special_tokens=False)
            if len(ids) > max_seq_len:
                head_keep = min(48, max_seq_len // 4)
                ids = ids[:head_keep] + ids[-(max_seq_len - head_keep) :]
            encoded.append(ids)

        max_l = max(len(x) for x in encoded)
        bsz = len(encoded)
        inp = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
        last_pos = []
        for i, ids in enumerate(encoded):
            n = len(ids)
            inp[i, :n] = torch.tensor(ids, dtype=torch.long, device=device)
            mask[i, :n] = 1
            last_pos.append(n - 1)

        if device.type == "cuda":
            ev_dtype = (
                torch.bfloat16
                if torch.cuda.get_device_capability(0)[0] >= 8
                else torch.float16
            )
            with torch.autocast(device_type="cuda", dtype=ev_dtype):
                hidden = model.model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
                batch_idx = torch.arange(bsz, device=device)
                last_h = hidden[batch_idx, torch.tensor(last_pos, device=device)]
                last_logits = model.lm_head(last_h)  # [B, V] (~8 MB instead of 4 GB!)
        else:
            hidden = model.model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state
            batch_idx = torch.arange(bsz, device=device)
            last_h = hidden[batch_idx, torch.tensor(last_pos, device=device)]
            last_logits = model.lm_head(last_h)

        for i, r in enumerate(chunk):
            vec = last_logits[i].float()
            task = r["task"]
            gt = str(r["target"])
            if task == "router":
                cand = route_toks
                pred = max(cand.keys(), key=lambda k: float(vec[cand[k]].item()))
                ok = int(pred == gt)
                router_hits += ok
                router_total += 1
                rname = CODE_TO_ROUTE.get(gt, gt)
                route_per_class[rname][0] += ok
                route_per_class[rname][1] += 1
            elif task == "decide":
                active = list(r.get("active_ids") or ELEMENT_IDS)
                if NONE_ELEMENT_ID not in active:
                    active.append(NONE_ELEMENT_ID)
                cand = {k: elem_toks[k] for k in active if k in elem_toks}
                pred = max(cand.keys(), key=lambda k: float(vec[cand[k]].item()))
                ok = int(pred == gt)
                decide_hits += ok
                decide_total += 1
                if gt == NONE_ELEMENT_ID:
                    decide_none_hits += ok
                    decide_none_total += 1
            elif task == "verify":
                cand = verify_toks
                pred = max(cand.keys(), key=lambda k: float(vec[cand[k]].item()))
                verify_hits += int(pred == gt)
                verify_total += 1

    router_acc = round(100.0 * router_hits / max(1, router_total), 2) if router_total else 0.0
    decide_acc = round(100.0 * decide_hits / max(1, decide_total), 2) if decide_total else 0.0
    none_acc = (
        round(100.0 * decide_none_hits / max(1, decide_none_total), 2)
        if decide_none_total
        else 0.0
    )
    verify_acc = round(100.0 * verify_hits / max(1, verify_total), 2) if verify_total else 0.0
    done_hits, done_total = route_per_class.get("done", [0, 0])
    done_acc = round(100.0 * done_hits / max(1, done_total), 2) if done_total else 0.0
    parts = [v for v, n in ((router_acc, router_total), (decide_acc, decide_total), (verify_acc, verify_total)) if n > 0]
    composite = round(sum(parts) / max(1, len(parts)), 2)

    return {
        "n_scored": len(scored_rows),
        "router_acc": router_acc,
        "router_n": router_total,
        "router_by_class": {
            k: {"acc": round(100.0 * h / max(1, t), 1), "hits": h, "n": t}
            for k, (h, t) in sorted(route_per_class.items())
        },
        "done_acc": done_acc,
        "done_n": done_total,
        "decide_acc": decide_acc,
        "decide_n": decide_total,
        "decide_none_acc": none_acc,
        "decide_none_n": decide_none_total,
        "verify_acc": verify_acc,
        "verify_n": verify_total,
        "composite_score": composite,
    }


def _cosine_lr(step: int, *, total_steps: int, warmup_steps: int, lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def train_router(
    cfg: RouterTrainConfig,
    *,
    model: Qwen3_5ForCausalLM | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Run causal SFT with periodic held-out 1-token eval & best checkpoint saving."""
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        # Turing T4 (sm_75) lacks native bf16 tensor cores; require Ampere+ (sm_80+) for bf16
        bf16_ok = bool(cfg.bf16 and torch.cuda.get_device_capability(0)[0] >= 8)
        amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
        use_amp = True
        use_scaler = not bf16_ok
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        bf16_ok = False
        amp_dtype = torch.float32
        use_amp = False
        use_scaler = False
        vram_gb = 0.0
    else:
        device = torch.device("cpu")
        bf16_ok = False
        amp_dtype = torch.float32
        use_amp = False
        use_scaler = False
        vram_gb = 0.0

    # Auto-fit microbatch for T4 (<18 GB) or L4 (<28 GB on 2B+) while preserving effective batch size
    eff_bs = cfg.batch_size * cfg.grad_accum
    micro_bs = cfg.batch_size
    grad_accum = cfg.grad_accum
    is_2b_or_larger = "2b" in str(cfg.model_id).lower() or "4b" in str(cfg.model_id).lower()
    target_micro = micro_bs
    if device.type == "cuda":
        if is_2b_or_larger and vram_gb < 18.0 and micro_bs > 2:
            target_micro = 2
        elif (vram_gb < 18.0 or (is_2b_or_larger and vram_gb < 28.0)) and micro_bs > 4:
            target_micro = 4
    if target_micro < micro_bs:
        micro_bs = target_micro
        grad_accum = max(1, (eff_bs + micro_bs - 1) // micro_bs)
        print(
            f"[trainer] Auto-scaled microbatch for {vram_gb:.1f} GB GPU ({cfg.model_id}): "
            f"batch_size={micro_bs}, grad_accum={grad_accum} (eff_bs={micro_bs * grad_accum}), "
            f"amp_dtype={amp_dtype}",
            flush=True,
        )

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dir = out_dir / "best"

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    if model is None:
        if cfg.use_lora:
            # LoRA freezes base weights in compact bf16 (Ampere/Ada+) or fp16 (T4)
            load_dtype = amp_dtype if device.type == "cuda" else torch.float32
        else:
            load_dtype = torch.bfloat16 if (device.type == "cuda" and bf16_ok) else torch.float32
        model = load_qwen3_5_text_causal_lm(cfg.model_id, dtype=load_dtype)

    if cfg.use_lora:
        wrapped, n_trainable = apply_lora_to_router(
            model,
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
            dropout=cfg.lora_dropout,
        )
        print(
            f"[trainer] Applied LoRA (r={cfg.lora_rank}, alpha={cfg.lora_alpha}) to "
            f"{wrapped} projections -> {n_trainable / 1e6:.2f}M trainable params",
            flush=True,
        )

    start_step = 0
    best_score = -1.0
    best_step = 0
    resumed_baseline_score: float | None = None
    if cfg.use_lora and cfg.resume_from is not None:
        n_loaded, r_state = load_lora_adapters(model, cfg.resume_from)
        start_step = int(r_state.get("step", 0))
        best_score = float(r_state.get("best_score", -1.0))
        best_step = int(r_state.get("best_step", start_step))
        if "baseline_score" in r_state:
            resumed_baseline_score = float(r_state["baseline_score"])
        print(
            f"[trainer] Resumed {n_loaded} LoRA projections from {cfg.resume_from} "
            f"(start_step={start_step}, best_step={best_step}, best_score={best_score:.2f})",
            flush=True,
        )

    model.to(device)
    if device.type == "cuda":
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            if hasattr(model.config, "use_cache"):
                model.config.use_cache = False
        if cfg.use_lora and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    train_rows = load_jsonl_rows(cfg.train_jsonl)
    eval_rows = load_jsonl_rows(cfg.eval_jsonl) if Path(cfg.eval_jsonl).is_file() else []
    train_ds = RouterJsonlDataset(train_rows, tokenizer, max_seq_len=cfg.max_seq_len)

    eval_bs = 4 if (device.type == "cuda" and is_2b_or_larger and vram_gb < 18.0) else 8

    # Zero-shot baseline eval at step 0 (skipped when resuming past step 0)
    if start_step == 0 and eval_rows:
        step0_eval = evaluate_router_model(
            model,
            tokenizer,
            eval_rows,
            device=device,
            max_seq_len=cfg.max_seq_len,
            batch_size=eval_bs,
            max_rows=cfg.max_eval_rows,
        )
        print(f"[step 0 baseline] {json.dumps(step0_eval)}", flush=True)
    else:
        step0_eval = {"composite_score": resumed_baseline_score or 0.0, "resumed": start_step > 0}
        if start_step > 0:
            print(
                f"[trainer] Skipping step-0 baseline eval on resume from step {start_step} "
                f"(baseline_score={step0_eval['composite_score']:.2f})",
                flush=True,
            )

    baseline_score = float(step0_eval.get("composite_score", 0.0))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    history: list[dict[str, Any]] = [{"step": start_step, "eval": step0_eval}]
    metrics_path = out_dir / "metrics.jsonl"

    def _append_metric(rec: dict[str, Any]) -> None:
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

    if start_step == 0:
        _append_metric({"step": 0, "eval": step0_eval})

    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    approx_lens = [
        min(cfg.max_seq_len, (len(r["prefix"]) + len(r["suffix"]) + len(str(r["target"]))) // 4 + 8)
        for r in train_rows
    ]
    batch_sampler = LengthBucketBatchSampler(
        approx_lens, batch_size=micro_bs, mega_factor=32, seed=cfg.seed + start_step
    )
    loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        collate_fn=lambda b: collate_router_batch(b, pad_token_id=pad_id),
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    data_iter = iter(loader)
    t_start = time.perf_counter()
    running_loss = 0.0
    loss_count = 0

    for step in range(start_step + 1, cfg.max_steps + 1):
        cur_lr = _cosine_lr(
            step - 1,
            total_steps=cfg.max_steps,
            warmup_steps=cfg.warmup_steps,
            lr=cfg.lr,
            min_lr=cfg.min_lr,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        step_loss = 0.0
        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            inp = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labs = batch["labels"].to(device)

            def _sparse_assistant_loss() -> torch.Tensor:
                hidden = model.model(
                    input_ids=inp, attention_mask=mask, use_cache=False
                ).last_hidden_state
                shift_h = hidden[:, :-1, :]
                shift_y = labs[:, 1:]
                active = shift_y != -100
                if not bool(active.any()):
                    return hidden.sum() * 0.0
                active_logits = model.lm_head(shift_h[active])
                return nn.functional.cross_entropy(active_logits.float(), shift_y[active])

            if use_amp:
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    loss = _sparse_assistant_loss() / float(grad_accum)
            else:
                loss = _sparse_assistant_loss() / float(grad_accum)

            if scaler is not None and use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.item())

        if scaler is not None and use_scaler:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        running_loss += step_loss
        loss_count += 1

        if step % 25 == 0 or step == start_step + 1 or step == cfg.max_steps:
            avg_loss = round(running_loss / max(1, loss_count), 4)
            elapsed = round(time.perf_counter() - t_start, 1)
            print(
                f"[step {step}/{cfg.max_steps}] loss={avg_loss:.4f} lr={cur_lr:.2e} elapsed={elapsed}s",
                flush=True,
            )
            _append_metric({"step": step, "loss": avg_loss, "lr": cur_lr, "elapsed_s": elapsed})
            running_loss = 0.0
            loss_count = 0

        if cfg.use_lora and cfg.save_every > 0 and (step % cfg.save_every == 0 or step == cfg.max_steps):
            save_lora_adapters(
                model,
                tokenizer,
                out_dir / "latest_lora",
                base_model_id=cfg.model_id,
                trainer_state={
                    "step": step,
                    "max_steps": cfg.max_steps,
                    "best_step": best_step,
                    "best_score": best_score,
                    "baseline_score": baseline_score,
                },
            )
            print(f"[ckpt] Saved latest_lora at step {step}/{cfg.max_steps}", flush=True)

        if eval_rows and (step % cfg.eval_every == 0 or step == cfg.max_steps):
            ev = evaluate_router_model(
                model,
                tokenizer,
                eval_rows,
                device=device,
                max_seq_len=cfg.max_seq_len,
                batch_size=eval_bs,
                max_rows=cfg.max_eval_rows,
            )
            print(f"[step {step} eval] {json.dumps(ev)}", flush=True)
            rec = {"step": step, "eval": ev}
            history.append(rec)
            _append_metric(rec)
            if ev["composite_score"] >= best_score:
                best_score = ev["composite_score"]
                best_step = step
                if cfg.use_lora:
                    save_lora_adapters(
                        model,
                        tokenizer,
                        out_dir / "best_lora",
                        base_model_id=cfg.model_id,
                        trainer_state={
                            "step": step,
                            "max_steps": cfg.max_steps,
                            "best_step": best_step,
                            "best_score": best_score,
                            "baseline_score": baseline_score,
                        },
                    )
                if cfg.save_merged_checkpoint or not cfg.use_lora:
                    save_merged_router_checkpoint(model, tokenizer, best_dir)
            if (
                cfg.pilot_gate_step > 0
                and step == cfg.pilot_gate_step
                and cfg.max_steps > cfg.pilot_gate_step
                and (ev["composite_score"] - baseline_score) < cfg.pilot_min_gain_pp
            ):
                print(
                    f"[pilot gate ABORT] step={step} score={ev['composite_score']:.2f} "
                    f"vs baseline={baseline_score:.2f} "
                    f"(< +{cfg.pilot_min_gain_pp} pp gain); stopping early to protect CUs.",
                    flush=True,
                )
                break
            model.train()

    best_lora_dir = out_dir / "best_lora"
    latest_lora_dir = out_dir / "latest_lora"
    has_saved_best = (
        best_lora_dir.is_dir()
        if (cfg.use_lora and not cfg.save_merged_checkpoint)
        else best_dir.is_dir()
    )
    if not has_saved_best:
        if cfg.use_lora:
            save_lora_adapters(
                model,
                tokenizer,
                best_lora_dir,
                base_model_id=cfg.model_id,
                trainer_state={
                    "step": cfg.max_steps,
                    "max_steps": cfg.max_steps,
                    "best_step": cfg.max_steps,
                    "best_score": best_score,
                    "baseline_score": baseline_score,
                },
            )
        if cfg.save_merged_checkpoint or not cfg.use_lora:
            save_merged_router_checkpoint(model, tokenizer, best_dir)
        best_step = cfg.max_steps

    summary = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        "device": str(device),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "resumed_from_step": start_step,
        "baseline_eval": step0_eval,
        "best_step": best_step,
        "best_composite_score": best_score,
        "best_dir": str(best_dir) if best_dir.is_dir() else str(best_lora_dir),
        "best_lora_dir": str(best_lora_dir) if best_lora_dir.is_dir() else None,
        "latest_lora_dir": str(latest_lora_dir) if latest_lora_dir.is_dir() else None,
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
