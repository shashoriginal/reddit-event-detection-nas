"""
Objective Functions for Multi-Objective Optimization

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This module defines objective functions for NSGA-II optimization:
1. Accuracy (to maximize)
2. Efficiency (to minimize - includes model size and inference time)
"""

import torch
import numpy as np
from typing import Dict, Optional
import time
import logging

logger = logging.getLogger(__name__)


def evaluate_accuracy(model: torch.nn.Module, dataloader, device: str) -> float:
    """
    Evaluate model accuracy on a dataset.
    
    Args:
        model: Neural network model
        dataloader: DataLoader for evaluation data
        device: Device to run evaluation on ('cuda' or 'cpu')
        
    Returns:
        Classification accuracy (0.0 to 1.0)
    """
    model.eval()
    correct = 0
    total = 0
    
    try:
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = model(input_ids, attention_mask)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = correct / total if total > 0 else 0.0
        return accuracy
    
    except Exception as e:
        logger.warning(f"Accuracy evaluation failed: {e}")
        return 0.0


def evaluate_efficiency(model: torch.nn.Module, device: str, 
                         normalize_params: float = 1e6,
                         normalize_time: float = 100.0) -> float:
    """
    Evaluate model efficiency (lower is better).
    
    Combines model size (number of parameters) and inference time
    into a single efficiency metric.
    
    Args:
        model: Neural network model
        device: Device to run evaluation on ('cuda' or 'cpu')
        normalize_params: Normalization factor for parameter count (default: 1M)
        normalize_time: Normalization factor for inference time in ms (default: 100ms)
        
    Returns:
        Efficiency score (0.0 to 1.0+, lower is better)
    """
    try:
        # Count parameters
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        
        # Estimate inference time
        model.eval()
        dummy_input = torch.randint(0, 1000, (1, 512)).to(device)
        dummy_mask = torch.ones(1, 512).to(device)
        
        inference_time = 0.0
        
        if device == 'cuda' and torch.cuda.is_available():
            # Use CUDA events for accurate timing
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            
            # Warmup
            with torch.no_grad():
                _ = model(dummy_input, dummy_mask)
            torch.cuda.synchronize()
            
            # Measure inference time (average over multiple runs)
            times = []
            with torch.no_grad():
                for _ in range(10):
                    start_event.record()
                    _ = model(dummy_input, dummy_mask)
                    end_event.record()
                    torch.cuda.synchronize()
                    times.append(start_event.elapsed_time(end_event))
            
            inference_time = np.mean(times)  # in milliseconds
        else:
            # CPU timing
            with torch.no_grad():
                # Warmup
                _ = model(dummy_input, dummy_mask)
            
            times = []
            with torch.no_grad():
                for _ in range(10):
                    start_time = time.time()
                    _ = model(dummy_input, dummy_mask)
                    times.append((time.time() - start_time) * 1000)  # convert to ms
            
            inference_time = np.mean(times)
        
        # Normalize scores
        param_score = min(num_params / normalize_params, 1.0)  # normalize by 1M params
        time_score = min(inference_time / normalize_time, 1.0)  # normalize by 100ms
        
        # Combined efficiency score (weighted average)
        efficiency = (0.6 * param_score + 0.4 * time_score)
        
        return efficiency
    
    except Exception as e:
        logger.warning(f"Efficiency evaluation failed: {e}")
        return 1.0  # worst efficiency


def evaluate_objectives(model: torch.nn.Module, 
                       dataloader,
                       device: str) -> Dict[str, float]:
    """
    Evaluate both objectives simultaneously.
    
    Args:
        model: Neural network model
        dataloader: DataLoader for evaluation
        device: Device to run evaluation on
        
    Returns:
        Dictionary with 'accuracy' and 'efficiency' scores
    """
    accuracy = evaluate_accuracy(model, dataloader, device)
    efficiency = evaluate_efficiency(model, device)
    
    return {
        'accuracy': accuracy,
        'efficiency': efficiency
    }


if __name__ == "__main__":
    # Test the objective functions
    print("=" * 70)
    print("Testing Objective Functions")
    print("Author: Shashank Raj")
    print("=" * 70)
    
    from models.architectures import SimpleTransformer
    import torch
    from torch.utils.data import DataLoader
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    # Create a simple model
    model = SimpleTransformer(num_classes=17)
    model = model.to(device)
    
    # Test efficiency
    print("\n[Test 1] Evaluating efficiency...")
    efficiency = evaluate_efficiency(model, device)
    print(f"  Efficiency score: {efficiency:.4f}")
    print(f"  (Lower is better)")
    
    # Note: Accuracy test requires a real dataloader
    print("\n[Test 2] Objective functions ready!")
    print("  ✓ evaluate_accuracy() - ready")
    print("  ✓ evaluate_efficiency() - ready")
    print("  ✓ evaluate_objectives() - ready")
    
    print("\n" + "=" * 70)
    print("Objective functions test completed!")

