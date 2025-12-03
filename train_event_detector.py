"""
Training script for Event Detection Model

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This script trains an event detection model on the MTEB Reddit dataset.
"""

import sys
import os
import argparse
import logging

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

import torch
from torch.utils.data import DataLoader

from data.load_dataset import load_mteb_reddit, prepare_data_for_training
from data.preprocess import get_tokenizer
from utils.dataset import TextClassificationDataset
from models.event_detection import EventDetector, create_event_detector
from models.architectures.config import ArchitectureConfig


def main():
    parser = argparse.ArgumentParser(description="Train Event Detection Model")
    parser.add_argument(
        '--epochs',
        type=int,
        default=10,
        help='Number of training epochs (default: 10)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=16,
        help='Batch size for training (default: 16)'
    )
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=2e-5,
        help='Learning rate (default: 2e-5)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device to use (default: cuda)'
    )
    parser.add_argument(
        '--config_path',
        type=str,
        default=None,
        help='Path to architecture config JSON (optional, uses default if not provided)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='models/trained',
        help='Directory to save model (default: models/trained)'
    )
    parser.add_argument(
        '--model_name',
        type=str,
        default='event_detector.pt',
        help='Model filename (default: event_detector.pt)'
    )
    parser.add_argument(
        '--use_regnas',
        action='store_true',
        help='Use regular architecture from RegNAS patterns (requires patterns JSON)'
    )
    parser.add_argument(
        '--regnas_patterns_path',
        type=str,
        default='results/regnas_patterns.json',
        help='Path to RegNAS patterns JSON (default: results/regnas_patterns.json)'
    )
    
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load dataset
    logger.info("Loading MTEB Reddit dataset...")
    dataset = load_mteb_reddit()
    
    # Prepare data
    logger.info("Preparing training data...")
    train_texts, train_labels, label_mapping = prepare_data_for_training(dataset, split='train')
    val_texts, val_labels, _ = prepare_data_for_training(dataset, split='validation')
    
    num_classes = len(label_mapping)
    logger.info(f"Number of classes: {num_classes}")
    logger.info(f"Training samples: {len(train_texts)}")
    logger.info(f"Validation samples: {len(val_texts)}")
    
    # Determine architecture config
    config = None
    
    if args.use_regnas and os.path.exists(args.regnas_patterns_path):
        # Load RegNAS patterns and use regular architecture
        logger.info(f"Loading RegNAS patterns from {args.regnas_patterns_path}")
        try:
            import json
            from optimization.regnas import RegNASExtractor
            
            with open(args.regnas_patterns_path, 'r') as f:
                patterns = json.load(f)
            
            # Generate regular architectures from patterns
            extractor = RegNASExtractor(
                pareto_solutions=[],  # Dummy, we're just using generate_regular_architectures
                pareto_front=[]
            )
            regular_configs = extractor.generate_regular_architectures(patterns, n_variations=1)
            
            if regular_configs:
                config = regular_configs[0]
                logger.info(f"Using RegNAS regular architecture: {config}")
            else:
                logger.warning("No regular architectures found in patterns, using default")
        except Exception as e:
            logger.warning(f"Failed to load RegNAS patterns: {e}, using default config")
    
    if config is None and args.config_path and os.path.exists(args.config_path):
        # Load config from JSON file
        logger.info(f"Loading architecture config from {args.config_path}")
        config = ArchitectureConfig.from_json(args.config_path)
    elif config is None:
        # Use default config
        config = ArchitectureConfig()
        logger.info("Using default architecture configuration")
    
    # Get tokenizer
    tokenizer = get_tokenizer(config.model_name)
    
    # Create datasets
    logger.info("Creating PyTorch datasets...")
    train_dataset = TextClassificationDataset(
        texts=train_texts,
        labels=train_labels,
        tokenizer=tokenizer,
        max_length=512
    )
    
    val_dataset = TextClassificationDataset(
        texts=val_texts,
        labels=val_labels,
        tokenizer=tokenizer,
        max_length=512
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0  # Windows compatibility
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )
    
    # Create event detector
    logger.info("Creating EventDetector...")
    detector = create_event_detector(
        config=config,
        num_classes=num_classes,
        device=device
    )
    
    # Train model
    save_path = os.path.join(args.output_dir, args.model_name)
    os.makedirs(args.output_dir, exist_ok=True)
    
    logger.info(f"Starting training...")
    logger.info(f"  Epochs: {args.epochs}")
    logger.info(f"  Batch size: {args.batch_size}")
    logger.info(f"  Learning rate: {args.learning_rate}")
    logger.info(f"  Model will be saved to: {save_path}")
    
    history = detector.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        save_path=save_path
    )
    
    logger.info("Training completed!")
    logger.info(f"Model saved to: {save_path}")
    
    # Final evaluation
    logger.info("Running final evaluation...")
    val_metrics = detector.evaluate(val_loader)
    
    logger.info("\nFinal Validation Metrics:")
    for metric, value in val_metrics.items():
        logger.info(f"  {metric}: {value:.4f}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

