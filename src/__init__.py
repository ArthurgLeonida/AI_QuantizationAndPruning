"""
Source package for AI Quantization and Pruning project.

This package contains modules for:
- Data loading and preprocessing
- Model training and evaluation
- Model optimization (quantization and pruning)
- Metric computation
- Tokenization utilities
"""

from .data_loader import load_and_prepare_data, get_subsetted_datasets
from .model_trainer import train_qa_model
from .model_evaluator import evaluate_fine_tuned_model
from .model_optimizer import (
    quantize_PTQ_model,
    quantize_QAT_model,
    prune_PTUP_model,
    measure_model_size,
    benchmark_inference_speed,
    calculate_sparsity,
)
from .metric_utils import compute_squad_metrics
from .tokenizer_utils import get_tokenizer, prepare_squad_features

__all__ = [
    "load_and_prepare_data",
    "get_subsetted_datasets",
    "train_qa_model",
    "evaluate_fine_tuned_model",
    "quantize_PTQ_model",
    "quantize_QAT_model",
    "prune_PTUP_model",
    "measure_model_size",
    "benchmark_inference_speed",
    "calculate_sparsity",
    "compute_squad_metrics",
    "get_tokenizer",
    "prepare_squad_features",
]
