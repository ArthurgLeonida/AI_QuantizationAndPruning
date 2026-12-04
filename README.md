# Evaluating the Impact of Quantization and Pruning on DistilBERT for Question Answering

This project investigates the application and impact of model optimization techniques, specifically **Post-Training Dynamic Quantization (PTQ)**, **Quantization-Aware Training (QAT)** and **Post-Training Unstructured Pruning (PTUP)**, on a DistilBERT model. The model is fine-tuned for Question Answering (QA) on the SQuAD v2.0 dataset, with a focus on understanding the trade-offs between model performance, size, and inference speed.

## Project Paper

You can find the detailed paper (unpublished) discussing the methodology, experiments, and results of this project here:

[**Read the Paper (PDF)**](paper/QuantizationAndPruning_Paper.pdf)

The paper was revised in December 2026 with redrawn figures, a reorganized structure, and a per-question-type analysis (answerable vs. unanswerable) of each compression method. Earlier versions remain available on the [Releases](https://github.com/ArthurgLeonida/AI_QuantizationAndPruning/releases) page.

### Building the paper

The LaTeX sources are in [`paper/`](paper/): `main.tex`, one file per section in `paper/sections/`, and every figure drawn in TikZ/PGFPlots in `paper/figures/`. The training curves are plotted from CSV files in `paper/figures/data/`, exported from the logged trainer state by `paper/scripts/export_training_logs.py`. To compile:

```bash
cd paper
latexmk -pdf main.tex
```

## Features

* **Efficient Data Pipeline:** Leverages Hugging Face's `datasets` library for robust and efficient data loading, tokenization, label alignment, multiprocessing, and local caching of processed data.
* **Modular Code Structure:** Project is organized into distinct modules (`src/`, `config.py`) for clarity, maintainability, and reusability.
* **Baseline Model Training & Evaluation:** Fine-tunes a DistilBERT baseline model on SQuAD v2.0 using `transformers.Trainer`, providing comprehensive evaluation metrics (F1, EM, HasAns/NoAns breakdown).
* **Post-Training Dynamic Quantization (PTQ):** Implements dynamic quantization to reduce model size and observe its impact on performance and inference speed.
* **Quantization-Aware Training (QAT):** Fine-tunes the baseline with simulated INT8 quantization before converting it to an integer model.
* **Post-Training Unstructured Pruning (PTUP):** Applies unstructured pruning to introduce sparsity in the model and assess its effects on performance, size, and speed.
* **Automated Benchmarking:** Includes dedicated functions for precise measurement of model size and inference speed.

## Prerequisites

To set up and run this project, you will need to have the following installed:

* **Python:** Version `3.11.9` (highly recommended to use this specific version for compatibility with project libraries).

## Environment Setup and Dependency Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/ArthurgLeonida/AI_QuantizationAndPruning.git
    cd AI_QuantizationAndPruning
    ```

2.  **Create and Activate the Virtual Environment:**
    It is crucial to create an isolated virtual environment for this project to prevent dependency conflicts.

    * Create the virtual environment (this will create a folder named `venv` inside your project):
        ```bash
        python -m venv venv
        ```

    * Activate the virtual environment:
        * In **PowerShell**:
            ```bash
            .\venv\Scripts\Activate.ps1
            ```
        * In **Git Bash / Command Prompt (CMD)**:
            ```bash
            source venv/Scripts/activate
            ```
        *(You will know the environment is active when `(venv)` appears at the beginning of your command prompt line.)*

3.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```
    *(Note: Ensure you install the CUDA-enabled PyTorch version compatible with your GPU for optimal performance, as per instructions at PyTorch.org.)*

4.  **Configure `config.py`:**
    Review and adjust hyperparameters and paths in `config.py` as needed (e.g., `NUM_TRAIN_EPOCHS`, `SUBSET_SIZE`, `PRUNING_AMOUNT`).

## Usage

To run the full project pipeline (data preparation, baseline training, and optimization evaluations):

```bash
python main.py
