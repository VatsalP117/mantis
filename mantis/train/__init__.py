"""Phase 4 training, evaluation, and Spatial RLVR/GRPO refinement for Mantis."""

from mantis.train.config import HardwareProfile, TrainConfig, build_preset_config, resolve_hardware_profile
from mantis.train.eval_bridge import build_model_predictor, evaluate_model_on_records
from mantis.train.processor_utils import Qwen35LiteProcessor, load_qwen35_processor
from mantis.train.rlvr import SpatialGRPOConfig, SpatialGRPOOutput, compute_spatial_grpo_loss, run_spatial_grpo_refinement
from mantis.train.trainer import MantisTrainer, TrainSummary

__all__ = [
    "HardwareProfile",
    "MantisTrainer",
    "Qwen35LiteProcessor",
    "SpatialGRPOConfig",
    "SpatialGRPOOutput",
    "TrainConfig",
    "TrainSummary",
    "build_model_predictor",
    "build_preset_config",
    "compute_spatial_grpo_loss",
    "evaluate_model_on_records",
    "load_qwen35_processor",
    "resolve_hardware_profile",
    "run_spatial_grpo_refinement",
]
