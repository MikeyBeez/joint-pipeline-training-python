"""
PyTorch models for joint pipeline training.

This module contains:
- StandardModel: Traditional transformer with fixed embeddings
- JointPipelineModel: Learnable compression with joint training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class StandardModel(nn.Module):
    """Standard transformer model with fixed embeddings (baseline)."""
    
    def __init__(self, vocab_size: int, d_model: int, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        
        # Standard embedding layer
        self.embeddings = nn.Embedding(vocab_size, d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model)
        
        # Transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output head
        self.output_head = nn.Linear(d_model, vocab_size)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights following standard practices."""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if hasattr(module, 'bias') and module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass through standard model."""
        # Embedding lookup
        x = self.embeddings(input_ids) * math.sqrt(self.d_model)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Transformer layers
        x = self.transformer(x)
        
        # Output projection
        logits = self.output_head(x)
        
        return logits


class JointPipelineModel(nn.Module):
    """Joint Pipeline Model with learnable compression."""
    
    def __init__(self, vocab_size: int, compressed_dim: int, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.vocab_size = vocab_size
        self.compressed_dim = compressed_dim
        
        # KEY DIFFERENCE: Learnable token encoder (compression)
        self.token_encoder = nn.Linear(vocab_size, compressed_dim, bias=False)
        
        # Positional encoding for compressed space
        self.pos_encoding = PositionalEncoding(compressed_dim)
        
        # Transformer layers in COMPRESSED space
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=compressed_dim,
            nhead=min(num_heads, compressed_dim // 4),  # Adjust heads for smaller dim
            dim_feedforward=compressed_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output head: compressed -> vocab
        self.output_head = nn.Linear(compressed_dim, vocab_size)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights following standard practices."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass through joint pipeline model."""
        batch_size, seq_len = input_ids.shape
        
        # Convert tokens to one-hot (for compression layer)
        one_hot = F.one_hot(input_ids, num_classes=self.vocab_size).float()
        
        # COMPRESSION: Map to compressed space
        x = self.token_encoder(one_hot) * math.sqrt(self.compressed_dim)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Transformer layers in compressed space
        x = self.transformer(x)
        
        # Project back to vocabulary space
        logits = self.output_head(x)
        
        return logits
    
    def get_compression_ratio(self) -> float:
        """Return the compression ratio."""
        return self.vocab_size / self.compressed_dim


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer models."""
    
    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(1), :].transpose(0, 1)
        return x


def count_parameters(model: nn.Module) -> int:
    """Count the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
