# Joint Pipeline Training

End-to-end differentiable joint training of compression and task models using PyTorch.

## 🎯 Overview

This project demonstrates the concept of **joint pipeline training** where a compression model and a task model are trained together end-to-end. The key insight is that the compression learns to preserve exactly the information needed for the downstream task, rather than using fixed representations.

## 🔑 Key Concepts

### Standard Model
- Uses fixed embedding lookup tables
- Transformer processes full-dimensional representations
- No compression or optimization of token representations

### Joint Pipeline Model
- **Learnable compression**: Maps vocabulary to compressed space via learnable linear layer
- **Task-aware compression**: Gradients from task loss flow back to optimize compression
- **End-to-end differentiable**: Compression and task model trained jointly

## 🧪 The Experiment

We compare:
1. **Standard Model**: Traditional transformer with fixed embeddings
2. **Joint Pipeline Model**: Learnable compression + transformer in compressed space

Both models:
- Process sequences with mathematical patterns
- Use the same model capacity for fair comparison
- Are trained with identical hyperparameters

## 🚀 Installation

### Using uv (recommended)

```bash
# Clone the repository
git clone https://github.com/yourusername/joint-pipeline-training.git
cd joint-pipeline-training

# Install with uv
uv add .
```

### Using pip

```bash
pip install -e .
```

## 📖 Usage

### Quick Demo

```bash
# Run the comparison experiment
python -m joint_pipeline_training.demo
```

### Python API

```python
from joint_pipeline_training import JointPipelineModel, StandardModel
from joint_pipeline_training.training import run_comparison_experiment

# Run full comparison
histories = run_comparison_experiment(
    vocab_size=100,
    compressed_dim=16,  # 6.25:1 compression
    seq_length=8,
    epochs=15
)

# Create individual models
joint_model = JointPipelineModel(vocab_size=100, compressed_dim=16)
standard_model = StandardModel(vocab_size=100, d_model=16)
```

## 🔬 What Makes This Different

### True End-to-End Differentiation
Unlike the numpy version with finite differences, this uses PyTorch's autograd for:
- Exact gradient computation
- Efficient backpropagation through compression
- Joint optimization of all parameters

### Learnable Compression
The compression layer learns to:
- Preserve task-relevant information
- Discard task-irrelevant details
- Optimize for downstream performance, not reconstruction

### Joint Training
- Task gradients flow back through compression
- Compression adapts to task requirements
- No separate pre-training phases

## 📊 Expected Results

The joint pipeline model should:
- Achieve similar or better task performance
- Use fewer parameters due to compression
- Learn task-specific representations
- Demonstrate the value of end-to-end training

## 🧮 Mathematical Insight

**Standard Model:**
```
tokens → lookup_table → transformer → output
```

**Joint Pipeline Model:**
```
tokens → one_hot → learnable_compression → transformer → output
```

The key difference: the compression matrix learns to map `vocab_size → compressed_dim` in a way that preserves information the transformer needs for the task.

## 🛠️ Development

### Running Tests

```bash
# With uv
uv run pytest

# With pip
pytest
```

### Code Quality

```bash
# Format code
black src/ tests/

# Sort imports
isort src/ tests/

# Type checking
mypy src/
```

## 📈 Understanding the Results

When you run the experiment, look for:

1. **Convergence speed**: How quickly each model learns
2. **Final performance**: Task accuracy and loss
3. **Parameter efficiency**: Performance per parameter
4. **Compression ratio**: How much compression is achieved

## 🤔 Why This Matters

This demonstrates a fundamental principle in machine learning:
- **Joint optimization** often outperforms separate optimization
- **Task-aware compression** beats generic compression
- **End-to-end learning** can discover better representations

## 🔮 Extensions

Ideas for further exploration:
- Different compression architectures
- Multi-task scenarios
- Variable compression ratios
- Real NLP tasks instead of synthetic patterns

## 📚 References

This implements concepts related to:
- Neural compression
- Representation learning
- End-to-end optimization
- Differentiable neural architectures

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## 📄 License

MIT License - see LICENSE file for details.
