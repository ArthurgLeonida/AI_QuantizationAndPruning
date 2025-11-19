import os
from typing import Callable, Optional, Dict, Any
from datasets import Dataset
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    AutoConfig,
    PreTrainedTokenizer,
)
import torch
from functools import partial

def evaluate_fine_tuned_model(
    model_path: str,
    tokenizer_path: str,
    eval_dataset: Dataset,
    original_eval_examples: Dataset,
    compute_metrics_fn: Callable,
    per_device_eval_batch_size: int = 16,
    fp16: bool = False,
    output_dir: str = "./eval_results",
    no_answer_threshold: float = 0.0,
    is_quantized: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Loads a fine-tuned or quantized Question Answering model and evaluates its performance.
    
    Args:
        model_path: Path to the directory containing the saved model.
        tokenizer_path: Path to the directory containing the tokenizer.
        eval_dataset: The processed evaluation dataset.
        original_eval_examples: The original (unprocessed) evaluation examples.
        compute_metrics_fn: Function to compute evaluation metrics.
        per_device_eval_batch_size: Batch size for evaluation.
        fp16: Whether to use mixed precision.
        output_dir: Directory for evaluation outputs.
        no_answer_threshold: Threshold for no-answer predictions.
        is_quantized: Whether the model is quantized.
        
    Returns:
        Dictionary of evaluation metrics, or None if evaluation fails.
        
    Raises:
        FileNotFoundError: If model_path or tokenizer_path doesn't exist.
        RuntimeError: If model loading or evaluation fails.
    """
    if not os.path.isdir(model_path):
        raise FileNotFoundError(f"Model path not found: {model_path}")
    if not os.path.isdir(tokenizer_path):
        raise FileNotFoundError(f"Tokenizer path not found: {tokenizer_path}")

    try:
        print(f"\nLoading model from: {model_path}")
        
        if is_quantized:
            # Load the entire quantized model object directly from the .pth file.
            quantized_model_file = os.path.join(model_path, "quantized_model.pth")
            if not os.path.isfile(quantized_model_file):
                raise FileNotFoundError(f"Quantized model file not found: {quantized_model_file}")
            
            model = torch.load(quantized_model_file, map_location=torch.device("cpu"), weights_only=False)
            model.eval()
            model.to(torch.device("cpu")) # dynamic quantization is CPU-optimized
            print("Quantized model object loaded successfully.")
        else:
            # --- Loading for Full-Precision (Non-Quantized) Models ---
            print("Loading full-precision model...")
            model = AutoModelForQuestionAnswering.from_pretrained(model_path)
            model.eval()
            print("Full-precision model loaded successfully.")

        print(f"Loading tokenizer from: {tokenizer_path}")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        print("Tokenizer loaded successfully.")

        print("\nSetting up Evaluation Arguments...")
        eval_args = TrainingArguments(
            output_dir=output_dir,
            per_device_eval_batch_size=per_device_eval_batch_size,
            fp16=fp16,
            report_to="tensorboard",
            no_cuda=is_quantized,
        )

        print("\nInitializing Trainer for evaluation...")
        trainer = Trainer(
            model=model,
            args=eval_args,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            compute_metrics=partial(
                compute_metrics_fn,
                original_examples=original_eval_examples,
                tokenized_features=eval_dataset,
                tokenizer=tokenizer,
                no_answer_threshold=no_answer_threshold
            ),
        )
        print("Trainer initialized for evaluation.")

        print("\nStarting model evaluation...")
        metrics = trainer.evaluate()
        print("\nEvaluation Metrics:")
        print(metrics)

        return metrics
    
    except Exception as e:
        print(f"Error during evaluation: {e}")
        return None