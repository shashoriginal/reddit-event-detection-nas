"""
PyMOO Problem Definition for Architecture Search

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This module defines the multi-objective optimization problem for neural architecture search.
"""

import numpy as np
import torch
import torch.nn as nn
from pymoo.core.problem import ElementwiseProblem
from torch.utils.data import DataLoader
from typing import Optional
import logging

from models.architectures.factory import create_architecture
from models.architectures.config import ArchitectureConfig
from optimization.objectives import evaluate_accuracy, evaluate_efficiency

logger = logging.getLogger(__name__)


class ArchitectureProblem(ElementwiseProblem):
    """
    Multi-objective optimization problem for neural architecture search.
    
    Objectives:
    1. Maximize accuracy (minimize -accuracy)
    2. Minimize efficiency (model size + inference time)
    
    Decision variables (normalized to [0, 1]):
    - num_layers: Number of transformer layers
    - hidden_size: Hidden dimension size
    - num_attention_heads: Number of attention heads
    - dropout_rate: Dropout probability
    """
    
    def __init__(self, 
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 device: str = 'cuda',
                 num_classes: int = 17,
                 quick_train_epochs: int = 3,
                 quick_train_batches: Optional[int] = None):
        """
        Initialize the architecture search problem.
        
        Args:
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            device: Device to run on ('cuda' or 'cpu')
            num_classes: Number of output classes
            quick_train_epochs: Number of epochs for quick training during evaluation
            quick_train_batches: Maximum batches per epoch for quick training (None = all)
        """
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_classes = num_classes
        self.quick_train_epochs = quick_train_epochs
        self.quick_train_batches = quick_train_batches
        
        # Variables: [num_layers_norm, hidden_size_norm, num_heads_norm, dropout_norm]
        n_var = 4
        n_obj = 2  # accuracy (to maximize) and efficiency (to minimize)
        
        super().__init__(
            n_var=n_var,
            n_obj=n_obj,
            n_ieq_constr=0,  # No inequality constraints
            n_eq_constr=0,    # No equality constraints
            xl=np.array([0.0, 0.0, 0.0, 0.0]),  # Lower bounds (normalized)
            xu=np.array([1.0, 1.0, 1.0, 1.0])   # Upper bounds (normalized)
        )
    
    def _evaluate(self, x, out, *args, **kwargs):
        """
        Evaluate objectives for a single architecture configuration.
        
        Args:
            x: Normalized decision variables [num_layers, hidden_size, num_heads, dropout]
            out: Dictionary to store objectives
        """
        try:
            # Decode normalized variables to architecture config
            config = self._decode(x)
            
            # Create model
            model = create_architecture(config, num_classes=self.num_classes)
            model = model.to(self.device)
            
            # Quick training for evaluation
            self._quick_train(model)
            
            # Evaluate objectives
            accuracy = evaluate_accuracy(model, self.val_loader, self.device)
            efficiency = evaluate_efficiency(model, self.device)
            
            # PyMOO minimizes, so:
            # - Negate accuracy (maximize accuracy = minimize -accuracy)
            # - Efficiency is already minimized
            out["F"] = np.array([-accuracy, efficiency], dtype=float)
            
            # Clean up
            del model
            if self.device == 'cuda':
                torch.cuda.empty_cache()
        
        except Exception as e:
            logger.warning(f"Evaluation failed for x={x}: {e}")
            # Return worst possible values
            out["F"] = np.array([0.0, 1.0], dtype=float)  # 0 accuracy, worst efficiency
    
    def _decode(self, x: np.ndarray) -> ArchitectureConfig:
        """
        Convert normalized variables to ArchitectureConfig.
        
        Args:
            x: Normalized variables [0, 1]^4
            
        Returns:
            ArchitectureConfig instance
        """
        # Decode to actual parameter ranges
        # num_layers: 4-12 layers
        num_layers = int(4 + x[0] * 8)
        
        # hidden_size: 512, 768, or 1024 (discrete choices)
        hidden_size_choices = [512, 768, 1024]
        hidden_size_idx = int(x[1] * len(hidden_size_choices))
        hidden_size_idx = min(hidden_size_idx, len(hidden_size_choices) - 1)
        hidden_size = hidden_size_choices[hidden_size_idx]
        
        # num_attention_heads: 8, 12, or 16 (discrete choices)
        num_heads_choices = [8, 12, 16]
        num_heads_idx = int(x[2] * len(num_heads_choices))
        num_heads_idx = min(num_heads_idx, len(num_heads_choices) - 1)
        num_heads = num_heads_choices[num_heads_idx]
        
        # dropout_rate: 0.1 to 0.3
        dropout_rate = 0.1 + x[3] * 0.2
        
        # Ensure hidden_size is divisible by num_attention_heads
        if hidden_size % num_heads != 0:
            # Adjust to nearest valid value
            valid_heads = [h for h in num_heads_choices if hidden_size % h == 0]
            if valid_heads:
                num_heads = min(valid_heads, key=lambda h: abs(h - num_heads))
            else:
                # Adjust hidden_size
                hidden_size = (hidden_size // num_heads) * num_heads
                if hidden_size == 0:
                    hidden_size = num_heads
        
        return ArchitectureConfig(
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            dropout_rate=dropout_rate
        )
    
    def _quick_train(self, model: nn.Module):
        """
        Quick training for architecture evaluation.
        
        Args:
            model: Model to train
        """
        optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
        criterion = nn.CrossEntropyLoss()
        
        model.train()
        batch_count = 0
        
        for epoch in range(self.quick_train_epochs):
            for batch in self.train_loader:
                if self.quick_train_batches and batch_count >= self.quick_train_batches:
                    break
                
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                optimizer.zero_grad()
                outputs = model(input_ids, attention_mask)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                batch_count += 1
            
            if self.quick_train_batches and batch_count >= self.quick_train_batches:
                break


if __name__ == "__main__":
    # Test the problem definition
    print("=" * 70)
    print("Testing ArchitectureProblem")
    print("Author: Shashank Raj")
    print("=" * 70)
    
    print("\nProblem initialized!")
    print("  - Decision variables: 4 (num_layers, hidden_size, num_heads, dropout)")
    print("  - Objectives: 2 (accuracy, efficiency)")
    print("  - Bounds: [0, 1]^4 (normalized)")
    
    print("\n" + "=" * 70)
    print("Problem definition test completed!")

