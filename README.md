# German RAG Pairs Reranker Training Script

A GPU-optimized training script for training cross-encoder rerankers using German RAG (Retrieval-Augmented Generation) pairs dataset. This script is designed to train high-performance reranking models for German language applications.

## Overview

This script trains a cross-encoder reranker model using the German RAG pairs dataset from Hugging Face. It includes hard negative mining, GPU optimization, and comprehensive evaluation metrics. The trained model can be used for improving document retrieval and ranking in German language applications.

## Features

- GPU-optimized training with CUDA support
- Automatic hard negative mining for improved training
- Support for multiple model architectures (ModernBERT-large by default)
- Comprehensive evaluation using multiple datasets
- Automatic model saving and Hugging Face Hub integration
- Configurable training parameters
- Mixed precision training (FP16/BF16) for faster training

## Requirements

- Python 3.8+
- PyTorch with CUDA support
- Transformers library
- Sentence Transformers
- Datasets library
- Hugging Face Hub access

## Installation

```bash
pip install torch transformers sentence-transformers datasets
```

## Usage

### Basic Training

Run the script with default settings:

```bash
python train_reranker_triples_gpu.py
```

### Custom Configuration

Specify custom parameters:

```bash
python train_reranker_triples_gpu.py \
  --output_dir ./models/custom_german_reranker_gpu \
  --model_name answerdotai/ModernBERT-large \
  --batch_size 64 \
  --epochs 3 \
  --max_samples 100000 \
  --learning_rate 2e-5
```

### Command Line Arguments

- `--output_dir`: Output directory for saving the trained model (default: `models/reranker-ModernBERT-large-german-rag-pairs-gpu`)
- `--model_name`: Model name to use for training (default: `answerdotai/ModernBERT-large`)
- `--batch_size`: Training batch size (default: 64 for GPU)
- `--epochs`: Number of training epochs (default: 2)
- `--max_samples`: Maximum number of samples to use for training (default: 200000 for GPU)
- `--learning_rate`: Learning rate (default: 2e-5)
- `--eval_steps`: Evaluation steps (default: 1000)
- `--save_steps`: Save steps (default: 1000)
- `--gradient_accumulation_steps`: Gradient accumulation steps (default: 1)
- `--num_negatives`: Number of hard negatives per positive pair (default: 5)
- `--warmup_ratio`: Warmup ratio (default: 0.1)

## Dataset

The script uses the German RAG pairs dataset (`avemio/German-RAG-EMBEDDING-PAIRS-HESSIAN-AI`) from Hugging Face. This dataset contains query-context pairs specifically designed for German language retrieval tasks.

## Training Process

1. **Data Loading**: Loads the German RAG pairs dataset from Hugging Face
2. **Hard Negative Mining**: Uses sentence embeddings to find challenging negative examples
3. **Model Initialization**: Initializes a cross-encoder model with the specified architecture
4. **Training**: Trains the model using binary cross-entropy loss with positive weight balancing
5. **Evaluation**: Evaluates the model on multiple datasets including German RAG pairs and English benchmarks
6. **Model Saving**: Saves the trained model locally and optionally to Hugging Face Hub

## GPU Optimization

The script includes several GPU optimizations:

- Automatic CUDA detection and configuration
- Mixed precision training (FP16/BF16) when supported
- Optimized data loading with prefetching
- Pinned memory for faster GPU transfer
- Configurable batch sizes for different GPU memory capacities

## Output

The trained model is saved in the specified output directory with the following structure:

```
output_dir/
├── final/           # Final trained model
├── checkpoint-*/    # Training checkpoints
└── training_args.bin # Training configuration
```

## Evaluation Metrics

The script evaluates the model using:

- German RAG pairs development set (NDCG@10)
- English benchmarks (MS MARCO, NFCorpus, Natural Questions)
- Automatic metric tracking and best model selection

## Model Card

The trained model includes a model card with:

- Language: German
- License: Apache 2.0
- Training dataset: German RAG Pairs
- Architecture: Cross-encoder for reranking

## Troubleshooting

### GPU Memory Issues

If you encounter GPU memory errors:

1. Reduce the batch size: `--batch_size 32`
2. Reduce the maximum samples: `--max_samples 100000`
3. Use gradient accumulation: `--gradient_accumulation_steps 2`

### CUDA Compatibility

Ensure you have compatible CUDA drivers and PyTorch installation:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### Hugging Face Hub Upload

To upload the model to Hugging Face Hub:

1. Login to Hugging Face: `huggingface-cli login`
2. The script will automatically attempt to upload the model
3. If automatic upload fails, manually upload using the saved model

## License

This project is licensed under the Apache 2.0 License.

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests. 