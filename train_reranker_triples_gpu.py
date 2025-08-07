import logging
import traceback
import argparse
import os

import torch
from datasets import load_dataset, Dataset

from sentence_transformers import SentenceTransformer
from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderModelCardData
from sentence_transformers.cross_encoder.evaluation import (
    CrossEncoderNanoBEIREvaluator,
    CrossEncoderRerankingEvaluator,
)
from sentence_transformers.cross_encoder.losses.BinaryCrossEntropyLoss import BinaryCrossEntropyLoss
from sentence_transformers.cross_encoder.trainer import CrossEncoderTrainer
from sentence_transformers.cross_encoder.training_args import CrossEncoderTrainingArguments
from sentence_transformers.evaluation.SequentialEvaluator import SequentialEvaluator
from sentence_transformers.util import mine_hard_negatives

# Set the log level to INFO to get more information
logging.basicConfig(format="%(asctime)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S", level=logging.INFO)

# Print usage information
def print_usage_examples():
    """Print usage examples for the script."""
    print("\n" + "="*80)
    print("🚀 German RAG Pairs Reranker Training Script (GPU Optimized)")
    print("="*80)
    print("\n📋 Usage Examples:")
    print("\n1. Basic GPU training with default settings:")
    print("   python train_reranker_triples_gpu.py")
    print("\n2. Custom output directory:")
    print("   python train_reranker_triples_gpu.py --output_dir ./my_models/german_reranker_gpu")
    print("\n3. Custom model and batch size:")
    print("   python train_reranker_triples_gpu.py --model_name answerdotai/ModernBERT-large --batch_size 32")
    print("\n4. Full custom configuration:")
    print("   python train_reranker_triples_gpu.py \\")
    print("     --output_dir ./models/custom_german_reranker_gpu \\")
    print("     --model_name answerdotai/ModernBERT-large \\")
    print("     --batch_size 64 \\")
    print("     --epochs 3 \\")
    print("     --max_samples 100000 \\")
    print("     --learning_rate 2e-5")
    print("\n5. Show all available options:")
    print("   python train_reranker_triples_gpu.py --help")
    print("\n" + "="*80 + "\n")


def load_german_rag_dataset():
    """Load the German RAG pairs dataset directly from Hugging Face."""
    logging.info("Loading German RAG pairs dataset from Hugging Face...")
    
    # Load the dataset directly from Hugging Face
    dataset = load_dataset("avemio/German-RAG-EMBEDDING-PAIRS-HESSIAN-AI", split="train")
    
    logging.info(f"Loaded {len(dataset)} pairs from German RAG dataset")
    logging.info(f"Dataset columns: {dataset.column_names}")
    
    # Show sample data
    logging.info("Sample data:")
    for i in range(min(2, len(dataset))):
        sample = dataset[i]
        logging.info(f"Sample {i+1}:")
        logging.info(f"  Query: {sample['query'][:100]}...")
        logging.info(f"  Context: {sample['context'][:100]}...")
    
    return dataset


def convert_pairs_to_training_format(pairs_dataset):
    """Convert pairs format to training format with labeled pairs."""
    logging.info("Converting pairs to training format...")
    
    training_data = []
    
    # Convert dataset to list for iteration
    pairs_list = list(pairs_dataset)
    
    for pair in pairs_list:
        # Add positive pair (query-context pairs are positive)
        training_data.append({
            "question": pair["query"],
            "answer": pair["context"],
            "label": 1  # Positive pair
        })
    
    logging.info(f"Created {len(training_data)} training pairs")
    return Dataset.from_list(training_data)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train a cross-encoder reranker using German RAG pairs dataset (GPU Optimized)")
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models/reranker-ModernBERT-large-german-rag-pairs-gpu",
        help="Output directory for saving the trained model (default: models/reranker-ModernBERT-large-german-rag-pairs-gpu)"
    )
    
    parser.add_argument(
        "--model_name",
        type=str,
        default="answerdotai/ModernBERT-large",
        help="Model name to use for training (default: answerdotai/ModernBERT-large)"
    )
    
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Training batch size (default: 64 for GPU)"
    )
    
    parser.add_argument(
        "--epochs",
        type=int,
        default=2,
        help="Number of training epochs (default: 2)"
    )
    
    parser.add_argument(
        "--max_samples",
        type=int,
        default=200000,
        help="Maximum number of samples to use for training (default: 200000 for GPU)"
    )
    
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-5,
        help="Learning rate (default: 2e-5)"
    )
    
    parser.add_argument(
        "--eval_steps",
        type=int,
        default=1000,
        help="Evaluation steps (default: 1000)"
    )
    
    parser.add_argument(
        "--save_steps",
        type=int,
        default=1000,
        help="Save steps (default: 1000)"
    )
    
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Gradient accumulation steps (default: 1)"
    )
    
    parser.add_argument(
        "--num_negatives",
        type=int,
        default=5,
        help="Number of hard negatives per positive pair (default: 5)"
    )
    
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.1,
        help="Warmup ratio (default: 0.1)"
    )
    
    return parser.parse_args()


def main():
    # Print usage examples
    print_usage_examples()
    
    # Parse command line arguments
    args = parse_arguments()
    
    model_name = args.model_name
    train_batch_size = args.batch_size
    num_epochs = args.epochs
    max_samples = args.max_samples
    learning_rate = args.learning_rate
    eval_steps = args.eval_steps
    save_steps = args.save_steps
    gradient_accumulation_steps = args.gradient_accumulation_steps
    num_negatives = args.num_negatives
    warmup_ratio = args.warmup_ratio

    # Check GPU availability
    if torch.cuda.is_available():
        device = "cuda"
        gpu_name = torch.cuda.get_device_name()
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        logging.info(f"🚀 Training on CUDA GPU: {gpu_name}")
        logging.info(f"   GPU Memory: {gpu_memory:.1f} GB")
        logging.info(f"   CUDA Version: {torch.version.cuda}")
        
        # Set CUDA optimization flags
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
    else:
        device = "cpu"
        logging.warning("❌ No CUDA GPU available, falling back to CPU")
        logging.warning("   For optimal performance, use a CUDA-compatible GPU")

    # 1a. Load a model to finetune with 1b. (Optional) model card data
    model = CrossEncoder(
        model_name,
        model_card_data=CrossEncoderModelCardData(
            language="en",
            license="apache-2.0",
            model_name="ModernBERT-large trained on German RAG Pairs (GPU)",
        ),
        device=device,  # Force the device
    )
    print("Model max length:", model.max_length)
    print("Model num labels:", model.num_labels)

    # 2a. Load the German RAG pairs dataset directly from Hugging Face
    logging.info("Loading German RAG pairs dataset from Hugging Face")
    try:
        full_dataset = load_german_rag_dataset()
        
        # Select a subset for faster training (optional)
        if len(full_dataset) > max_samples:
            full_dataset = full_dataset.select(range(max_samples))
            logging.info(f"Selected subset of {max_samples:,} pairs for faster training")
        
        # Adjust test size based on dataset size
        test_size = min(5_000, len(full_dataset) // 10)  # Use 10% or 5000, whichever is smaller
        dataset_dict = full_dataset.train_test_split(test_size=test_size, seed=12)
        train_dataset = dataset_dict["train"]
        eval_dataset = dataset_dict["test"]
        logging.info(f"Train dataset: {train_dataset}")
        logging.info(f"Eval dataset: {eval_dataset}")
    except Exception as e:
        logging.error(f"Error loading German RAG dataset: {e}")
        return

    # 2b. Create training data with hard negatives using custom approach
    logging.info("Creating training data with hard negatives...")
    embedding_model = SentenceTransformer("mixedbread-ai/deepset-mxbai-embed-de-large-v1", device=device)
    
    # Convert to list for processing
    train_data_list = list(train_dataset)
    
    # Create training pairs with hard negatives
    training_pairs = []
    
    # Get all contexts for negative mining
    all_contexts = [item["context"] for item in train_data_list]
    
    # Create embeddings for all contexts
    logging.info("Creating embeddings for similarity search...")
    context_embeddings = embedding_model.encode(all_contexts, batch_size=16, show_progress_bar=True)
    
    # For each query-context pair, find hard negatives
    for i, item in enumerate(train_data_list):
        query = item["query"]
        positive_context = item["context"]
        
        # Add positive pair
        training_pairs.append({
            "question": query,
            "answer": positive_context,
            "label": 1  # Positive pair
        })
        
        # Find hard negatives using similarity search
        positive_embedding = context_embeddings[i]
        
        # Calculate similarities with all other contexts
        similarities = []
        for j, other_context in enumerate(all_contexts):
            if i != j:  # Don't use the same context
                similarity = torch.cosine_similarity(
                    torch.tensor(positive_embedding).unsqueeze(0),
                    torch.tensor(context_embeddings[j]).unsqueeze(0)
                ).item()
                similarities.append((similarity, j))
        
        # Sort by similarity (highest first) and take top candidates
        similarities.sort(key=lambda x: x[0], reverse=True)
        
        # Select hard negatives (similar but not too similar)
        hard_negatives = []
        for similarity, idx in similarities:
            if similarity < 0.8 and len(hard_negatives) < num_negatives:
                hard_negatives.append(idx)
        
        # Add hard negative pairs
        for neg_idx in hard_negatives:
            training_pairs.append({
                "question": query,
                "answer": all_contexts[neg_idx],
                "label": 0  # Negative pair
            })
    
    hard_train_dataset = Dataset.from_list(training_pairs)
    
    logging.info(f"Hard negative mining completed. Dataset size: {len(hard_train_dataset)}")
    logging.info(f"Sample hard negative data: {hard_train_dataset[0] if len(hard_train_dataset) > 0 else 'No data'}")
    
    # Convert eval dataset to training format (no hard negatives needed for eval)
    eval_training_data = convert_pairs_to_training_format(eval_dataset)

    # 3. Define our training loss with pos_weight for hard negatives
    # pos_weight is recommended to be set as the ratio between positives to negatives
    pos_weight = torch.tensor(float(num_negatives))  # Dynamic based on num_negatives
    loss = BinaryCrossEntropyLoss(model=model, pos_weight=pos_weight)

    # 4a. Define evaluators. We use the CrossEncoderNanoBEIREvaluator, which is a light-weight evaluator for English reranking
    nano_beir_evaluator = CrossEncoderNanoBEIREvaluator(
        dataset_names=["msmarco", "nfcorpus", "nq"],
        batch_size=train_batch_size,
    )

    # 4b. Create evaluation data from pairs with multiple documents
    logging.info("Creating evaluation data from pairs...")
    eval_samples = []
    
    # Convert eval_dataset to list for iteration
    eval_list = list(eval_dataset)
    
    # Use first 100 pairs for evaluation (or all if less than 100)
    for i, pair in enumerate(eval_list[:min(100, len(eval_list))]):
        # Get the positive context
        positive_context = pair["context"]
        
        # Get some random negative contexts from other pairs
        negative_contexts = []
        for j in range(min(5, len(eval_list))):  # Get up to 5 negative contexts
            if i != j:
                negative_contexts.append(eval_list[j]["context"])
        
        # Create documents list with positive and negatives
        documents = [positive_context] + negative_contexts
        
        eval_samples.append({
            "query": pair["query"],
            "positive": [positive_context],
            "documents": documents,  # Multiple documents for ranking
        })
    
    reranking_evaluator = CrossEncoderRerankingEvaluator(
        samples=eval_samples,
        batch_size=train_batch_size,
        name="german-rag-pairs-dev",
        always_rerank_positives=False,
    )

    # 4c. Combine the evaluators & run the base model on them
    evaluator = SequentialEvaluator([reranking_evaluator, nano_beir_evaluator])
    logging.info("Running initial evaluation...")
    evaluator(model)

    # 5. Define the training arguments
    short_model_name = model_name if "/" not in model_name else model_name.split("/")[-1]
    run_name = f"reranker-{short_model_name}-german-rag-pairs-gpu"
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    logging.info(f"Output directory: {args.output_dir}")
    
    # Set precision based on device
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device == "cuda" and not use_bf16
    
    if use_bf16:
        logging.info("Using BF16 precision for faster training")
    elif use_fp16:
        logging.info("Using FP16 precision for faster training")
    else:
        logging.info("Using FP32 precision")
    
    training_args = CrossEncoderTrainingArguments(
        # Required parameter:
        output_dir=args.output_dir,
        # Optional training parameters:
        num_train_epochs=num_epochs,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=train_batch_size,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        fp16=use_fp16,  # Use FP16 if CUDA and no BF16 support
        bf16=use_bf16,  # Use BF16 if CUDA supports it
        dataloader_num_workers=8,  # More workers for GPU
        dataloader_pin_memory=True,  # Pin memory for faster GPU transfer
        gradient_accumulation_steps=gradient_accumulation_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_german-rag-pairs-dev_ndcg@10",
        # Optional tracking/debugging parameters:
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=3,  # Keep more checkpoints
        logging_steps=100,  # More frequent logging
        logging_first_step=True,
        run_name=run_name,  # Will be used in W&B if `wandb` is installed
        seed=42,
        # GPU optimizations
        dataloader_prefetch_factor=2,  # Prefetch data for GPU
        remove_unused_columns=False,  # Keep all columns
        # Note: Removed deepspeed and fsdp settings to avoid compatibility issues
    )

    # 6. Create the trainer & start training
    trainer = CrossEncoderTrainer(
        model=model,
        args=training_args,
        train_dataset=hard_train_dataset,
        loss=loss,
        evaluator=evaluator,
    )
    logging.info("🚀 Starting GPU-optimized training...")
    trainer.train()

    # 7. Evaluate the final model, useful to include these in the model card
    logging.info("Running final evaluation...")
    evaluator(model)

    # 8. Save the final model
    final_output_dir = os.path.join(args.output_dir, "final")
    model.save_pretrained(final_output_dir)
    logging.info(f"✅ Model saved to {final_output_dir}")

    # 9. (Optional) save the model to the Hugging Face Hub!
    # It is recommended to run `huggingface-cli login` to log into your Hugging Face account first
    try:
        model.push_to_hub(run_name)
        logging.info(f"✅ Model successfully pushed to Hub: {run_name}")
    except Exception:
        logging.error(
            f"❌ Error uploading model to the Hugging Face Hub:\n{traceback.format_exc()}To upload it manually, you can run "
            f"`huggingface-cli login`, followed by loading the model using `model = CrossEncoder({final_output_dir!r})` "
            f"and saving it using `model.push_to_hub('{run_name}')`."
        )


if __name__ == "__main__":
    main() 