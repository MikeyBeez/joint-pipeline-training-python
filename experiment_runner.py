#!/usr/bin/env python3
"""
Joint Pipeline Training Experiment Runner
Systematic experiments to understand joint vs pre-cooked training dynamics
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import time
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class ExperimentConfig:
    """Configuration for a single experiment"""
    name: str
    model_type: str  # 'joint' or 'precooked'
    epochs: int
    learning_rate: float
    embedding_lr: Optional[float] = None  # For differential LR
    batch_size: int = 32
    embedding_dim: int = 16
    compressed_dim: int = 8
    hidden_dim: int = 32
    dropout: float = 0.0
    weight_decay: float = 0.0
    seed: int = 42

@dataclass
class ExperimentResult:
    """Results from a single experiment"""
    config: ExperimentConfig
    train_losses: List[float]
    train_accuracies: List[float]
    val_losses: List[float]
    val_accuracies: List[float]
    final_params: int
    training_time: float
    best_epoch: int
    best_val_accuracy: float

class ExperimentRunner:
    """Orchestrates and runs joint training experiments"""
    
    def __init__(self, results_dir: str = "experiment_results"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        self.results: List[ExperimentResult] = []
        
    def create_synthetic_data(self, n_samples: int = 1000, vocab_size: int = 100, 
                            seq_length: int = 10) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create synthetic classification data"""
        # Generate sequences
        X = torch.randint(0, vocab_size, (n_samples, seq_length))
        
        # Create a pattern: sequences with more even numbers = class 1
        even_counts = (X % 2 == 0).sum(dim=1).float()
        y = (even_counts > seq_length // 2).long()
        
        return X, y
    
    def run_experiment_1_duration_analysis(self):
        """Experiment 1: Find crossover point with different training durations"""
        logger.info("🔬 Starting Experiment 1: Training Duration Analysis")
        
        epochs_to_test = [10, 25, 50, 100, 250, 500]
        configs = []
        
        for epochs in epochs_to_test:
            # Joint training config
            configs.append(ExperimentConfig(
                name=f"joint_e{epochs}",
                model_type="joint",
                epochs=epochs,
                learning_rate=0.001
            ))
            
            # Pre-cooked baseline config
            configs.append(ExperimentConfig(
                name=f"precooked_e{epochs}",
                model_type="precooked", 
                epochs=epochs,
                learning_rate=0.001
            ))
        
        results = self.run_configs(configs)
        self.analyze_duration_experiment(results)
        return results
    
    def run_experiment_2_learning_rates(self):
        """Experiment 2: Learning rate sensitivity analysis"""
        logger.info("🔬 Starting Experiment 2: Learning Rate Analysis")
        
        learning_rates = [0.0001, 0.0005, 0.001, 0.005, 0.01]
        differential_ratios = [(0.01, 0.001), (0.005, 0.001), (0.01, 0.005)]
        
        configs = []
        
        # Uniform learning rates
        for lr in learning_rates:
            configs.append(ExperimentConfig(
                name=f"joint_lr{lr}",
                model_type="joint",
                epochs=100,
                learning_rate=lr
            ))
            
        # Differential learning rates
        for emb_lr, task_lr in differential_ratios:
            configs.append(ExperimentConfig(
                name=f"joint_diff_{emb_lr}_{task_lr}",
                model_type="joint",
                epochs=100,
                learning_rate=task_lr,
                embedding_lr=emb_lr
            ))
            
        results = self.run_configs(configs)
        self.analyze_lr_experiment(results)
        return results
    
    def run_experiment_3_staged_training(self):
        """Experiment 3: Staged training strategy"""
        logger.info("🔬 Starting Experiment 3: Staged Training Strategy")
        
        # This would require modifications to the training loop
        # For now, we'll simulate by running different phase lengths
        
        configs = [
            ExperimentConfig(
                name="joint_standard",
                model_type="joint",
                epochs=200,
                learning_rate=0.001
            ),
            # TODO: Implement actual staged training
            # This would need custom training loop with phase switching
        ]
        
        results = self.run_configs(configs)
        return results
    
    def run_configs(self, configs: List[ExperimentConfig]) -> List[ExperimentResult]:
        """Run a list of experiment configurations"""
        results = []
        
        for config in configs:
            logger.info(f"🏃 Running experiment: {config.name}")
            try:
                result = self.run_single_experiment(config)
                results.append(result)
                self.save_result(result)
                logger.info(f"✅ Completed {config.name} - Best Val Acc: {result.best_val_accuracy:.4f}")
            except Exception as e:
                logger.error(f"❌ Failed {config.name}: {str(e)}")
                
        return results
    
    def run_single_experiment(self, config: ExperimentConfig) -> ExperimentResult:
        """Run a single experiment with given configuration"""
        # Set random seed for reproducibility
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        
        # Create data
        X, y = self.create_synthetic_data(n_samples=2000)
        
        # Split train/val
        train_size = int(0.8 * len(X))
        X_train, X_val = X[:train_size], X[train_size:]
        y_train, y_val = y[:train_size], y[train_size:]
        
        # Create model based on type
        if config.model_type == "joint":
            model = self.create_joint_model(config)
        else:
            model = self.create_precooked_model(config)
            
        # Setup optimizer with differential learning rates if specified
        if config.embedding_lr is not None and config.model_type == "joint":
            # Differential learning rates
            embedding_params = [p for name, p in model.named_parameters() if 'embedding' in name]
            other_params = [p for name, p in model.named_parameters() if 'embedding' not in name]
            
            optimizer = torch.optim.Adam([
                {'params': embedding_params, 'lr': config.embedding_lr},
                {'params': other_params, 'lr': config.learning_rate}
            ], weight_decay=config.weight_decay)
        else:
            optimizer = torch.optim.Adam(model.parameters(), 
                                       lr=config.learning_rate, 
                                       weight_decay=config.weight_decay)
        
        criterion = nn.CrossEntropyLoss()
        
        # Training loop
        train_losses, train_accs = [], []
        val_losses, val_accs = [], []
        best_val_acc = 0.0
        best_epoch = 0
        
        start_time = time.time()
        
        for epoch in range(config.epochs):
            # Training
            model.train()
            train_loss, train_acc = self.train_epoch(model, X_train, y_train, optimizer, criterion, config)
            
            # Validation
            model.eval()
            with torch.no_grad():
                val_loss, val_acc = self.evaluate(model, X_val, y_val, criterion)
            
            train_losses.append(train_loss)
            train_accs.append(train_acc)
            val_losses.append(val_loss)
            val_accs.append(val_acc)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
            
            if epoch % 20 == 0:
                logger.info(f"  Epoch {epoch}: Train Acc {train_acc:.4f}, Val Acc {val_acc:.4f}")
        
        training_time = time.time() - start_time
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        
        return ExperimentResult(
            config=config,
            train_losses=train_losses,
            train_accuracies=train_accs,
            val_losses=val_losses,
            val_accuracies=val_accs,
            final_params=total_params,
            training_time=training_time,
            best_epoch=best_epoch,
            best_val_accuracy=best_val_acc
        )
    
    def create_joint_model(self, config: ExperimentConfig) -> nn.Module:
        """Create joint training model"""
        vocab_size = 100  # Fixed for synthetic data
        
        class JointModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, config.embedding_dim)
                self.compressor = nn.Linear(config.embedding_dim, config.compressed_dim)
                self.classifier = nn.Sequential(
                    nn.Linear(config.compressed_dim * 10, config.hidden_dim),  # 10 = seq_length
                    nn.ReLU(),
                    nn.Dropout(config.dropout),
                    nn.Linear(config.hidden_dim, 2)  # Binary classification
                )
                
            def forward(self, x):
                # x: (batch_size, seq_length)
                embedded = self.embedding(x)  # (batch_size, seq_length, embedding_dim)
                compressed = self.compressor(embedded)  # (batch_size, seq_length, compressed_dim)
                flattened = compressed.reshape(compressed.size(0), -1)  # (batch_size, seq_length * compressed_dim)
                output = self.classifier(flattened)
                return output
                
        return JointModel()
    
    def create_precooked_model(self, config: ExperimentConfig) -> nn.Module:
        """Create pre-cooked baseline model"""
        vocab_size = 100
        
        class PrecookedModel(nn.Module):
            def __init__(self):
                super().__init__()
                # Use larger pre-trained style embeddings
                self.embedding = nn.Embedding(vocab_size, config.embedding_dim * 2)  # Richer representations
                self.classifier = nn.Sequential(
                    nn.Linear(config.embedding_dim * 2 * 10, config.hidden_dim * 2),
                    nn.ReLU(),
                    nn.Dropout(config.dropout),
                    nn.Linear(config.hidden_dim * 2, 2)
                )
                
                # Initialize with pre-trained style (better initialization)
                nn.init.normal_(self.embedding.weight, 0, 0.1)
                
            def forward(self, x):
                embedded = self.embedding(x)
                flattened = embedded.reshape(embedded.size(0), -1)
                output = self.classifier(flattened)
                return output
                
        return PrecookedModel()
    
    def train_epoch(self, model, X, y, optimizer, criterion, config):
        """Train for one epoch"""
        total_loss = 0
        correct = 0
        total = 0
        
        # Simple batch processing
        batch_size = config.batch_size
        n_batches = len(X) // batch_size
        
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = start_idx + batch_size
            
            batch_X = X[start_idx:end_idx]
            batch_y = y[start_idx:end_idx]
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()
        
        return total_loss / n_batches, correct / total
    
    def evaluate(self, model, X, y, criterion):
        """Evaluate model on validation set"""
        with torch.no_grad():
            outputs = model(X)
            loss = criterion(outputs, y)
            _, predicted = outputs.max(1)
            accuracy = predicted.eq(y).sum().item() / len(y)
            return loss.item(), accuracy
    
    def save_result(self, result: ExperimentResult):
        """Save experiment result to file"""
        filename = self.results_dir / f"{result.config.name}_result.json"
        
        # Convert result to serializable format
        result_dict = {
            'config': asdict(result.config),
            'train_losses': result.train_losses,
            'train_accuracies': result.train_accuracies,
            'val_losses': result.val_losses,
            'val_accuracies': result.val_accuracies,
            'final_params': result.final_params,
            'training_time': result.training_time,
            'best_epoch': result.best_epoch,
            'best_val_accuracy': result.best_val_accuracy
        }
        
        with open(filename, 'w') as f:
            json.dump(result_dict, f, indent=2)
    
    def analyze_duration_experiment(self, results: List[ExperimentResult]):
        """Analyze results from duration experiment"""
        logger.info("📊 Analyzing Duration Experiment Results")
        
        # Group results by model type
        joint_results = [r for r in results if r.config.model_type == "joint"]
        precooked_results = [r for r in results if r.config.model_type == "precooked"]
        
        # Create comparison plot
        plt.figure(figsize=(12, 8))
        
        joint_epochs = [r.config.epochs for r in joint_results]
        joint_accs = [r.best_val_accuracy for r in joint_results]
        precooked_epochs = [r.config.epochs for r in precooked_results]
        precooked_accs = [r.best_val_accuracy for r in precooked_results]
        
        plt.subplot(2, 2, 1)
        plt.plot(joint_epochs, joint_accs, 'o-', label='Joint Training', color='blue')
        plt.plot(precooked_epochs, precooked_accs, 's-', label='Pre-cooked', color='red')
        plt.xlabel('Training Epochs')
        plt.ylabel('Best Validation Accuracy')
        plt.title('Performance vs Training Duration')
        plt.legend()
        plt.grid(True)
        
        # Find crossover point
        joint_dict = {r.config.epochs: r.best_val_accuracy for r in joint_results}
        precooked_dict = {r.config.epochs: r.best_val_accuracy for r in precooked_results}
        
        crossover_epoch = None
        for epochs in sorted(joint_dict.keys()):
            if epochs in precooked_dict:
                if joint_dict[epochs] > precooked_dict[epochs]:
                    crossover_epoch = epochs
                    break
        
        if crossover_epoch:
            logger.info(f"🎯 Crossover point found at epoch {crossover_epoch}")
            plt.axvline(x=crossover_epoch, color='green', linestyle='--', alpha=0.7, label='Crossover')
        else:
            logger.info("❌ No crossover point found in tested range")
        
        plt.tight_layout()
        plt.savefig(self.results_dir / 'duration_analysis.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    def analyze_lr_experiment(self, results: List[ExperimentResult]):
        """Analyze learning rate experiment results"""
        logger.info("📊 Analyzing Learning Rate Experiment Results")
        
        # Create learning rate sensitivity plot
        plt.figure(figsize=(10, 6))
        
        uniform_results = [r for r in results if r.config.embedding_lr is None]
        diff_results = [r for r in results if r.config.embedding_lr is not None]
        
        if uniform_results:
            lrs = [r.config.learning_rate for r in uniform_results]
            accs = [r.best_val_accuracy for r in uniform_results]
            plt.semilogx(lrs, accs, 'o-', label='Uniform LR')
        
        if diff_results:
            ratios = [r.config.embedding_lr / r.config.learning_rate for r in diff_results]
            accs = [r.best_val_accuracy for r in diff_results]
            plt.scatter([r.config.learning_rate for r in diff_results], accs, 
                       s=100, c=ratios, cmap='viridis', label='Differential LR')
            plt.colorbar(label='Embedding/Task LR Ratio')
        
        plt.xlabel('Task Learning Rate')
        plt.ylabel('Best Validation Accuracy')
        plt.title('Learning Rate Sensitivity Analysis')
        plt.legend()
        plt.grid(True)
        plt.savefig(self.results_dir / 'lr_analysis.png', dpi=150, bbox_inches='tight')
        plt.show()

def main():
    """Run the experiments"""
    runner = ExperimentRunner()
    
    print("🚀 Starting Joint Pipeline Training Experiments")
    print("=" * 50)
    
    # Run experiments
    try:
        # Experiment 1: Duration Analysis
        results_1 = runner.run_experiment_1_duration_analysis()
        
        # Experiment 2: Learning Rate Analysis  
        results_2 = runner.run_experiment_2_learning_rates()
        
        print("\n✅ All experiments completed!")
        print(f"📁 Results saved to: {runner.results_dir}")
        
    except KeyboardInterrupt:
        print("\n⏹️  Experiments interrupted by user")
    except Exception as e:
        print(f"\n❌ Experiment failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()
