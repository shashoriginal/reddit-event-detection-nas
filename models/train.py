"""
Training and Evaluation Utilities

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This module provides training and evaluation functions for neural models.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Optional, Tuple
import logging
import os

logger = logging.getLogger(__name__)


def train_epoch(model: nn.Module, 
                dataloader: DataLoader, 
                optimizer: torch.optim.Optimizer, 
                device: torch.device,
                criterion: Optional[nn.Module] = None,
                gradient_accumulation_steps: int = 1) -> float:
    """
    Train model for one epoch.
    
    Args:
        model: Neural network model
        dataloader: DataLoader for training data
        optimizer: Optimizer for model parameters
        device: Device to run training on ('cuda' or 'cpu')
        criterion: Loss function (default: CrossEntropyLoss)
        gradient_accumulation_steps: Number of steps to accumulate gradients
        
    Returns:
        Average loss over the epoch
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(tqdm(dataloader, desc="Training")):
        # Extract inputs and labels
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        # Forward pass
        outputs = model(input_ids, attention_mask)
        loss = criterion(outputs, labels)
        
        # Scale loss for gradient accumulation
        loss = loss / gradient_accumulation_steps
        
        # Backward pass
        loss.backward()
        
        # Update weights (only after accumulating gradients)
        if (batch_idx + 1) % gradient_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
        
        total_loss += loss.item() * gradient_accumulation_steps
        num_batches += 1
    
    # Handle any remaining gradients
    if num_batches % gradient_accumulation_steps != 0:
        optimizer.step()
        optimizer.zero_grad()
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    return avg_loss


def evaluate(model: nn.Module, 
             dataloader: DataLoader, 
             device: torch.device,
             criterion: Optional[nn.Module] = None) -> Tuple[float, Dict]:
    """
    Evaluate model on a dataset.
    
    Args:
        model: Neural network model
        dataloader: DataLoader for evaluation data
        device: Device to run evaluation on
        criterion: Loss function (default: CrossEntropyLoss)
        
    Returns:
        Tuple of (accuracy, metrics_dict) where metrics_dict contains:
        - accuracy: Classification accuracy
        - loss: Average loss
        - precision: Precision score (if applicable)
        - recall: Recall score (if applicable)
        - f1: F1 score (if applicable)
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            
            # Get predictions
            _, predicted = torch.max(outputs.data, 1)
            
            # Update statistics
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            total_loss += loss.item()
            
            # Store for detailed metrics
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    accuracy = correct / total if total > 0 else 0.0
    avg_loss = total_loss / len(dataloader) if len(dataloader) > 0 else 0.0
    
    # Calculate additional metrics
    from sklearn.metrics import precision_recall_fscore_support
    
    try:
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average='weighted', zero_division=0
        )
        metrics = {
            'accuracy': accuracy,
            'loss': avg_loss,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    except Exception as e:
        logger.warning(f"Could not compute detailed metrics: {e}")
        metrics = {
            'accuracy': accuracy,
            'loss': avg_loss
        }
    
    return accuracy, metrics


def train_model(model: nn.Module,
                train_loader: DataLoader,
                val_loader: Optional[DataLoader],
                num_epochs: int,
                optimizer: torch.optim.Optimizer,
                device: torch.device,
                criterion: Optional[nn.Module] = None,
                save_path: Optional[str] = None,
                save_best: bool = True) -> Dict:
    """
    Complete training loop for a model.
    
    Args:
        model: Neural network model
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data (optional)
        num_epochs: Number of training epochs
        optimizer: Optimizer
        device: Device to train on
        criterion: Loss function
        save_path: Path to save model checkpoints
        save_best: Whether to save the best model based on validation accuracy
        
    Returns:
        Dictionary with training history
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    
    history = {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': []
    }
    
    best_val_accuracy = 0.0
    
    for epoch in range(num_epochs):
        logger.info(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, device, criterion)
        train_acc, train_metrics = evaluate(model, train_loader, device, criterion)
        
        history['train_loss'].append(train_loss)
        history['train_accuracy'].append(train_acc)
        
        logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        
        # Validate
        if val_loader is not None:
            val_acc, val_metrics = evaluate(model, val_loader, device, criterion)
            val_loss = val_metrics.get('loss', 0.0)
            
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_acc)
            
            logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            # Save best model
            if save_best and val_acc > best_val_accuracy:
                best_val_accuracy = val_acc
                if save_path:
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_accuracy': val_acc,
                        'history': history
                    }, save_path)
                    logger.info(f"Saved best model to {save_path}")
        else:
            history['val_loss'].append(0.0)
            history['val_accuracy'].append(0.0)
        
        logger.info("-" * 50)
    
    return history


def save_checkpoint(model: nn.Module,
                   optimizer: torch.optim.Optimizer,
                   epoch: int,
                   loss: float,
                   accuracy: float,
                   filepath: str):
    """
    Save model checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state
        epoch: Current epoch
        loss: Current loss
        accuracy: Current accuracy
        filepath: Path to save checkpoint
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'accuracy': accuracy
    }
    
    torch.save(checkpoint, filepath)
    logger.info(f"Checkpoint saved to {filepath}")


def load_checkpoint(model: nn.Module,
                   optimizer: Optional[torch.optim.Optimizer],
                   filepath: str) -> Dict:
    """
    Load model checkpoint.
    
    Args:
        model: Model to load weights into
        optimizer: Optimizer to load state into (optional)
        filepath: Path to checkpoint file
        
    Returns:
        Dictionary with checkpoint information
    """
    checkpoint = torch.load(filepath, map_location='cpu', weights_only=False)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    logger.info(f"Checkpoint loaded from {filepath}")
    logger.info(f"Epoch: {checkpoint.get('epoch', 'N/A')}, "
                f"Accuracy: {checkpoint.get('accuracy', 'N/A'):.4f}")
    
    return checkpoint

