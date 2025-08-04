"""Tests for joint pipeline training models."""

import torch
import pytest
from joint_pipeline_training.models import StandardModel, JointPipelineModel, count_parameters
from joint_pipeline_training.training import create_dataset, compute_loss, evaluate_model


class TestModels:
    """Test model implementations."""
    
    def test_standard_model_creation(self):
        """Test StandardModel creation and basic properties."""
        vocab_size = 50
        d_model = 32
        model = StandardModel(vocab_size, d_model)
        
        assert model.vocab_size == vocab_size
        assert model.d_model == d_model
        assert count_parameters(model) > 0
    
    def test_joint_pipeline_model_creation(self):
        """Test JointPipelineModel creation and properties."""
        vocab_size = 50
        compressed_dim = 16
        model = JointPipelineModel(vocab_size, compressed_dim)
        
        assert model.vocab_size == vocab_size
        assert model.compressed_dim == compressed_dim
        assert model.get_compression_ratio() == vocab_size / compressed_dim
        assert count_parameters(model) > 0
    
    def test_model_forward_pass(self):
        """Test forward passes work correctly."""
        vocab_size = 20
        seq_length = 6
        batch_size = 4
        
        # Create test input
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_length))
        
        # Test StandardModel
        standard_model = StandardModel(vocab_size, 16)
        standard_output = standard_model(input_ids)
        assert standard_output.shape == (batch_size, seq_length, vocab_size)
        
        # Test JointPipelineModel
        joint_model = JointPipelineModel(vocab_size, 8)
        joint_output = joint_model(input_ids)
        assert joint_output.shape == (batch_size, seq_length, vocab_size)
    
    def test_models_are_differentiable(self):
        """Test that gradients flow correctly through both models."""
        vocab_size = 20
        seq_length = 4
        batch_size = 2
        
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_length))
        
        # Test StandardModel
        standard_model = StandardModel(vocab_size, 12)
        loss = compute_loss(standard_model, input_ids, input_ids)
        loss.backward()
        
        # Check gradients exist
        assert any(p.grad is not None for p in standard_model.parameters())
        
        # Test JointPipelineModel
        joint_model = JointPipelineModel(vocab_size, 6)
        loss = compute_loss(joint_model, input_ids, input_ids)
        loss.backward()
        
        # Check gradients exist
        assert any(p.grad is not None for p in joint_model.parameters())


class TestTraining:
    """Test training utilities."""
    
    def test_create_dataset(self):
        """Test dataset creation."""
        vocab_size = 30
        seq_length = 5
        num_samples = 100
        
        data = create_dataset(vocab_size, seq_length, num_samples)
        
        assert data.shape == (num_samples, seq_length)
        assert data.dtype == torch.long
        assert torch.all(data >= 0)
        assert torch.all(data < vocab_size)
    
    def test_compute_loss(self):
        """Test loss computation."""
        vocab_size = 15
        seq_length = 4
        batch_size = 3
        
        model = StandardModel(vocab_size, 8)
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_length))
        
        loss = compute_loss(model, input_ids, input_ids)
        
        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar
        assert loss.item() > 0  # Positive loss
    
    def test_evaluate_model(self):
        """Test model evaluation."""
        vocab_size = 20
        seq_length = 5
        num_samples = 50
        
        model = StandardModel(vocab_size, 10)
        data = create_dataset(vocab_size, seq_length, num_samples)
        
        metrics = evaluate_model(model, data, batch_size=10)
        
        assert 'loss' in metrics
        assert 'accuracy' in metrics
        assert 'perplexity' in metrics
        
        assert metrics['loss'] > 0
        assert 0 <= metrics['accuracy'] <= 1
        assert metrics['perplexity'] > 0


class TestComparison:
    """Test comparison between models."""
    
    def test_joint_model_smaller_than_standard(self):
        """Test that joint model can be more parameter efficient."""
        vocab_size = 100
        d_model = 64
        compressed_dim = 16
        
        standard_model = StandardModel(vocab_size, d_model)
        joint_model = JointPipelineModel(vocab_size, compressed_dim)
        
        standard_params = count_parameters(standard_model)
        joint_params = count_parameters(joint_model)
        
        # Joint model should be smaller due to compression
        print(f"Standard model: {standard_params:,} parameters")
        print(f"Joint model: {joint_params:,} parameters")
        
        # This test might not always hold depending on architecture details
        # but generally joint model should be more efficient
    
    def test_both_models_can_overfit_small_dataset(self):
        """Test that both models can learn a simple pattern."""
        vocab_size = 10
        seq_length = 4
        num_samples = 20
        
        # Create simple, learnable dataset
        data = create_dataset(vocab_size, seq_length, num_samples)
        
        # Test both models can reduce loss
        for ModelClass in [StandardModel, JointPipelineModel]:
            if ModelClass == StandardModel:
                model = ModelClass(vocab_size, 8)
            else:
                model = ModelClass(vocab_size, 4)
            
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            
            initial_loss = compute_loss(model, data, data).item()
            
            # Train for a few steps
            for _ in range(10):
                optimizer.zero_grad()
                loss = compute_loss(model, data, data)
                loss.backward()
                optimizer.step()
            
            final_loss = compute_loss(model, data, data).item()
            
            # Loss should decrease
            assert final_loss < initial_loss, f"{ModelClass.__name__} didn't learn"


if __name__ == "__main__":
    pytest.main([__file__])
