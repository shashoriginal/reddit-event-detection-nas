"""
Baseline Model Training Script

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This script trains a baseline transformer model on the MTEB Reddit dataset.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import logging
import os
from typing import Tuple

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import project modules
from data.load_dataset import load_mteb_reddit, prepare_data_for_training
from data.preprocess import get_tokenizer
from models.architectures import SimpleTransformer
from models.train import train_model, evaluate
from utils.dataset import TextClassificationDataset


def prepare_data_loaders(texts: list,
                        labels: list,
                        tokenizer,
                        train_split: float = 0.8,
                        batch_size: int = 8,
                        max_length: int = 512) -> Tuple[DataLoader, DataLoader]:
    """
    Prepare train and validation data loaders.
    
    Args:
        texts: List of text strings
        labels: List of integer labels
        tokenizer: Tokenizer for text processing
        train_split: Fraction of data for training (default: 0.8)
        batch_size: Batch size for DataLoader
        max_length: Maximum sequence length
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Split data
    split_idx = int(len(texts) * train_split)
    
    train_texts = texts[:split_idx]
    train_labels = labels[:split_idx]
    val_texts = texts[split_idx:]
    val_labels = labels[split_idx:]
    
    logger.info(f"Train samples: {len(train_texts)}, Val samples: {len(val_texts)}")
    
    # Create datasets
    train_dataset = TextClassificationDataset(
        train_texts, train_labels, tokenizer, max_length=max_length
    )
    val_dataset = TextClassificationDataset(
        val_texts, val_labels, tokenizer, max_length=max_length
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=0  # Set to 0 for Windows compatibility
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, val_loader


def main():
    """
    Main training function.
    """
    print("=" * 70)
    print("Baseline Model Training")
    print("Author: Shashank Raj")
    print("Department of Computer Science Engineering, MSU")
    print("=" * 70)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load dataset
    logger.info("Loading dataset...")
    dataset = load_mteb_reddit()
    texts, labels, label_mapping = prepare_data_for_training(dataset)
    
    num_classes = label_mapping['num_classes']
    logger.info(f"Number of classes: {num_classes}")
    logger.info(f"Number of samples: {len(texts)}")
    
    # Get tokenizer
    logger.info("Loading tokenizer...")
    tokenizer = get_tokenizer('bert-base-uncased')
    
    # Prepare data loaders
    logger.info("Preparing data loaders...")
    train_loader, val_loader = prepare_data_loaders(
        texts, labels, tokenizer, 
        train_split=0.8, 
        batch_size=4,  # Small batch size for small dataset
        max_length=512
    )
    
    # Create model
    logger.info("Creating model...")
    model = SimpleTransformer(
        num_classes=num_classes,
        hidden_size=768,
        model_name='bert-base-uncased'
    )
    model = model.to(device)
    
    # Model info
    info = model.get_model_info()
    logger.info(f"Model parameters: {info['num_parameters']:,}")
    
    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    
    # Training parameters
    num_epochs = 5  # Small number for baseline testing
    save_path = 'models/trained/baseline_model.pt'
    
    logger.info(f"\nStarting training for {num_epochs} epochs...")
    logger.info("-" * 70)
    
    # Train model
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=num_epochs,
        optimizer=optimizer,
        device=device,
        criterion=criterion,
        save_path=save_path,
        save_best=True
    )
    
    # Final evaluation
    logger.info("\n" + "=" * 70)
    logger.info("Final Evaluation")
    logger.info("=" * 70)
    
    train_acc, train_metrics = evaluate(model, train_loader, device, criterion)
    val_acc, val_metrics = evaluate(model, val_loader, device, criterion)
    
    logger.info(f"\nFinal Train Accuracy: {train_acc:.4f}")
    logger.info(f"Final Validation Accuracy: {val_acc:.4f}")
    
    if 'f1' in train_metrics:
        logger.info(f"Train F1: {train_metrics['f1']:.4f}")
    if 'f1' in val_metrics:
        logger.info(f"Val F1: {val_metrics['f1']:.4f}")
    
    logger.info("\n" + "=" * 70)
    logger.info("Training completed!")
    logger.info(f"Model saved to: {save_path}")
    logger.info("=" * 70)
    
    return model, history


if __name__ == "__main__":
    model, history = main()

