"""
Example script demonstrating joint pipeline training.

This script compares a standard transformer model with a joint pipeline model
that learns compression and task jointly.
"""

import torch
from joint_pipeline_training import JointPipelineModel, StandardModel, train_model, create_dataset
from joint_pipeline_training.training import run_comparison_experiment


def main():
    """Run the joint pipeline training demonstration."""
    print("🚀 Joint Pipeline Training Demo")
    print("=" * 50)
    
    # Check PyTorch installation
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.backends.mps.is_available():
        print("MPS (Apple Silicon) available: True")
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    
    print(f"Using device: {device}")
    print()
    
    # Configuration
    config = {
        'vocab_size': 100,
        'compressed_dim': 16,  # 6.25:1 compression ratio
        'seq_length': 8,
        'num_samples': 800,
        'epochs': 15,
        'batch_size': 32
    }
    
    print("Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print()
    
    # Run experiment
    histories = run_comparison_experiment(**config)
    
    # Print final comparison
    print("\n📊 Final Results:")
    print("-" * 50)
    
    for model_name, history in histories.items():
        final_val_loss = history['val_loss'][-1]
        final_val_acc = history['val_accuracy'][-1]
        final_val_perp = history['val_perplexity'][-1]
        
        print(f"{model_name}:")
        print(f"  Final Val Loss: {final_val_loss:.4f}")
        print(f"  Final Val Accuracy: {final_val_acc:.3f}")
        print(f"  Final Val Perplexity: {final_val_perp:.2f}")
        print()
    
    print("✅ Experiment completed!")
    
    # Demonstrate the key insight
    print("\n💡 Key Insight:")
    print("The Joint Pipeline Model learns to compress tokens in a way that")
    print("preserves information relevant to the downstream task, while the")
    print("Standard Model uses fixed embeddings that may not be optimal.")
    print()
    print("This demonstrates end-to-end differentiable joint training where")
    print("gradients from the task loss flow back through the compression layer.")


if __name__ == "__main__":
    main()
