"""
Joint Pipeline Training: End-to-end differentiable training of compression and task models.

This module provides PyTorch implementations for joint training of:
1. Token compression models that learn to compress vocabulary to smaller dimensions
2. Task models that operate on compressed representations
3. End-to-end training where compression learns task-relevant features
"""

__version__ = "0.1.0"

from .models import JointPipelineModel, StandardModel
from .training import train_model, create_dataset

__all__ = [
    "JointPipelineModel", 
    "StandardModel", 
    "train_model", 
    "create_dataset"
]
