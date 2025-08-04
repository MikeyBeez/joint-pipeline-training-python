"""
Training utilities for joint pipeline models.

This module provides training loops, dataset creation, and evaluation utilities.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict, Any
from tqdm import tqdm
import matplotlib.pyplot as plt

from .models import StandardModel, JointPipelineModel


def create_dataset(vocab_size: int, seq_length: int, num_samples: int = 1000) -> torch.Tensor:
    """
    Create a dataset with learnable patterns for training.
    
    This creates sequences with mathematical patterns that require learning
    the underlying structure, not just memorization.
    """
    torch.manual_seed(42)  # For reproducibility
    data = []
    
    # Pattern 1: Arithmetic sequences
    for start in range(min(vocab_size//4, 20)):
        for step in range(1, 4):
            seq = [(start + i * step) % vocab_size for i in range(seq_length)]
            data.append(seq)
    
    # Pattern 2: Geometric sequences (modular)
    for start in range(1, min(vocab_size//4, 10)):
        for multiplier in range(2, 4):
            seq = []
            val = start
            for _ in range(seq_length):
                seq.append(val % vocab_size)
                val = (val * multiplier) % (vocab_size // 2) + 1  # Keep it bounded
            data.append(seq)
    
    # Pattern 3: Polynomial sequences
    for a in range(1, min(vocab_size//8, 8)):
        for b in range(0, 3):
            seq = []
            for i in range(seq_length):
                val = (a * i * i + b * i + 1) % vocab_size
                seq.append(val)
            data.append(seq)
    
    # Pattern 4: Fibonacci-like sequences
    for start1 in range(1, min(vocab_size//8, 5)):
        for start2 in range(1, min(vocab_size//8, 5)):
            seq = [start1, start2]
            for i in range(2, seq_length):
                next_val = (seq[i-1] + seq[i-2]) % vocab_size
                seq.append(next_val)
            data.append(seq)
    
    # Extend to desired size with variations
    while len(data) < num_samples:
        # Add noise to existing patterns
        base_seq = data[len(data) % len(data)].copy()
        # Small random perturbations
        for i in range(len(base_seq)):
            if np.random.random() < 0.1:  # 10% chance of perturbation
                base_seq[i] = (base_seq[i] + np.random.randint(-2, 3)) % vocab_size
        data.append(base_seq)
    
    return torch.tensor(data[:num_samples], dtype=torch.long)


def compute_loss(model: nn.Module, input_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """Compute cross-entropy loss for language modeling."""
    logits = model(input_ids[:, :-1])  # Remove last token for input
    targets = target_ids[:, 1:].contiguous()  # Remove first token for targets
    
    # Reshape for cross-entropy
    logits = logits.view(-1, logits.size(-1))
    targets = targets.view(-1)
    
    loss = F.cross_entropy(logits, targets, ignore_index=-1)
    return loss


def evaluate_model(model: nn.Module, data: torch.Tensor, batch_size: int = 32) -> Dict[str, float]:
    """Evaluate model performance."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    
    with torch.no_grad():
        for i in range(0, len(data), batch_size):
            batch = data[i:i+batch_size]
            if batch.size(0) < 2:  # Skip if batch too small
                continue
                
            loss = compute_loss(model, batch, batch)
            total_loss += loss.item()
            
            # Compute accuracy
            logits = model(batch[:, :-1])
            targets = batch[:, 1:]
            predictions = torch.argmax(logits, dim=-1)
            
            correct = (predictions == targets).sum().item()
            total_correct += correct
            total_tokens += targets.numel()
    
    num_batches = max(1, len(data) // batch_size)
    return {
        'loss': total_loss / num_batches,
        'accuracy': total_correct / max(total_tokens, 1),
        'perplexity': np.exp(total_loss / num_batches)
    }


def train_model(
    model: nn.Module, 
    data: torch.Tensor, 
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    model_name: str = "Model"
) -> Dict[str, List[float]]:
    """
    Train a model and return training history.
    
    Returns:
        Dictionary with 'loss', 'accuracy', and 'perplexity' lists
    """
    print(f"🚀 Training {model_name}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    if hasattr(model, 'get_compression_ratio'):
        print(f"Compression ratio: {model.get_compression_ratio():.1f}:1")
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    
    # Split data (80% train, 20% val)
    split_idx = int(0.8 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_accuracy': [],
        'val_accuracy': [],
        'train_perplexity': [],
        'val_perplexity': []
    }
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        
        # Training loop
        pbar = tqdm(range(0, len(train_data), batch_size), 
                   desc=f"Epoch {epoch+1}/{epochs}", leave=False)
        
        for i in pbar:
            batch = train_data[i:i+batch_size]
            if batch.size(0) < 2:  # Skip if batch too small
                continue
            
            optimizer.zero_grad()
            loss = compute_loss(model, batch, batch)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # Evaluation
        train_metrics = evaluate_model(model, train_data, batch_size)
        val_metrics = evaluate_model(model, val_data, batch_size)
        
        # Store history
        history['train_loss'].append(train_metrics['loss'])
        history['val_loss'].append(val_metrics['loss'])
        history['train_accuracy'].append(train_metrics['accuracy'])
        history['val_accuracy'].append(val_metrics['accuracy'])
        history['train_perplexity'].append(train_metrics['perplexity'])
        history['val_perplexity'].append(val_metrics['perplexity'])
        
        # Print progress
        print(f"Epoch {epoch+1:2d}: "
              f"Train Loss: {train_metrics['loss']:.4f}, "
              f"Val Loss: {val_metrics['loss']:.4f}, "
              f"Train Acc: {train_metrics['accuracy']:.3f}, "
              f"Val Acc: {val_metrics['accuracy']:.3f}")
    
    return history


def plot_training_history(histories: Dict[str, Dict[str, List[float]]], save_path: str = None):
    """Plot training histories for comparison."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Joint Pipeline Training Comparison', fontsize=16)
    
    metrics = ['loss', 'accuracy', 'perplexity']
    titles = ['Loss', 'Accuracy', 'Perplexity']
    
    for i, (metric, title) in enumerate(zip(metrics, titles)):
        if i < 3:  # Only plot first 3 metrics
            row, col = i // 2, i % 2
            ax = axes[row, col]
            
            for model_name, history in histories.items():
                epochs = range(1, len(history[f'train_{metric}']) + 1)
                ax.plot(epochs, history[f'train_{metric}'], 
                       label=f'{model_name} (train)', linestyle='--')
                ax.plot(epochs, history[f'val_{metric}'], 
                       label=f'{model_name} (val)', linestyle='-')
            
            ax.set_xlabel('Epoch')
            ax.set_ylabel(title)
            ax.set_title(f'{title} Comparison')
            ax.legend()
            ax.grid(True, alpha=0.3)
    
    # Hide empty subplot
    axes[1, 1].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def run_comparison_experiment(
    vocab_size: int = 100,
    compressed_dim: int = 16,
    seq_length: int = 8,
    num_samples: int = 1000,
    epochs: int = 15,
    batch_size: int = 32
) -> Dict[str, Dict[str, List[float]]]:
    """
    Run a complete comparison experiment between standard and joint pipeline models.
    """
    print("🧪 Joint Pipeline Training Experiment")
    print("=" * 60)
    print(f"Configuration:")
    print(f"  Vocab Size: {vocab_size}")
    print(f"  Compressed Dim: {compressed_dim}")
    print(f"  Compression Ratio: {vocab_size/compressed_dim:.1f}:1")
    print(f"  Sequence Length: {seq_length}")
    print(f"  Samples: {num_samples}")
    print(f"  Epochs: {epochs}")
    print()
    
    # Create dataset
    print("📊 Creating dataset...")
    data = create_dataset(vocab_size, seq_length, num_samples)
    print(f"Created {len(data)} sequences")
    
    # Create models
    print("\n🏗️ Creating models...")
    standard_model = StandardModel(vocab_size, compressed_dim)  # Same size for fair comparison
    joint_model = JointPipelineModel(vocab_size, compressed_dim)
    
    print(f"Standard Model parameters: {sum(p.numel() for p in standard_model.parameters()):,}")
    print(f"Joint Model parameters: {sum(p.numel() for p in joint_model.parameters()):,}")
    
    # Train models
    histories = {}
    
    print("\n" + "="*60)
    histories['Standard'] = train_model(
        standard_model, data, epochs, batch_size, model_name="Standard Model"
    )
    
    print("\n" + "="*60)
    histories['Joint Pipeline'] = train_model(
        joint_model, data, epochs, batch_size, model_name="Joint Pipeline Model"
    )
    
    # Plot results
    print("\n📈 Plotting results...")
    plot_training_history(histories)
    
    return histories
