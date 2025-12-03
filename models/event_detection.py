"""
Event Detection Model

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This module implements event detection using neural architectures.
Event detection is treated as a classification task where each text is
classified into an event category.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import List, Tuple, Optional, Dict, Any
import logging
import os
import numpy as np

from models.architectures.base_transformer import SimpleTransformer
from models.architectures.config import ArchitectureConfig
from models.architectures.factory import create_architecture
from models.train import train_model, evaluate, save_checkpoint, load_checkpoint
from data.preprocess import preprocess_pipeline, get_tokenizer

logger = logging.getLogger(__name__)


class EventDetector:
    """
    Event detection model using transformer architecture.
    
    This class wraps a SimpleTransformer model for event detection/classification.
    It provides training, evaluation, and inference capabilities.
    """
    
    def __init__(self, 
                 config: Optional[ArchitectureConfig] = None,
                 num_classes: int = 25,
                 device: str = 'cuda',
                 model_name: Optional[str] = None):
        """
        Initialize event detector.
        
        Args:
            config: ArchitectureConfig for custom architecture (uses defaults if None)
            num_classes: Number of event categories/classes (default: 25 for MTEB Reddit)
            device: Device to run on ('cuda' or 'cpu')
            model_name: Path to saved model checkpoint (if loading from file)
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.num_classes = num_classes
        
        # Load from checkpoint if provided
        if model_name and os.path.exists(model_name):
            logger.info(f"Loading model from checkpoint: {model_name}")
            
            # Load checkpoint first to get config
            checkpoint = torch.load(model_name, map_location=self.device, weights_only=False)
            
            # Restore config from checkpoint if available (use this for model creation)
            if checkpoint.get('config'):
                if isinstance(checkpoint['config'], dict):
                    self.config = ArchitectureConfig(**checkpoint['config'])
                else:
                    self.config = checkpoint['config']
                logger.info(f"Using config from checkpoint: {self.config}")
            elif config is not None:
                # Use provided config if checkpoint doesn't have one
                self.config = config
            else:
                # Fallback to default
                self.config = ArchitectureConfig()
                logger.warning("No config in checkpoint, using default config")
            
            # Update num_classes from checkpoint if available
            if 'num_classes' in checkpoint:
                self.num_classes = checkpoint['num_classes']
            
            # Create model with the correct config (from checkpoint or provided)
            self.model = create_architecture(self.config, num_classes=self.num_classes)
            
            # Load model state dict (with strict=False to handle size mismatches gracefully)
            try:
                self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            except RuntimeError as e:
                logger.warning(f"Could not load all weights (strict=True): {e}")
                logger.info("Attempting to load with strict=False (partial loading)")
                self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            
            self.model = self.model.to(self.device)
            logger.info(f"Model loaded successfully from {model_name}")
        else:
            # Create model from config or defaults
            if config is None:
                config = ArchitectureConfig()
                logger.info("Using default architecture configuration")
            
            self.config = config
            self.model = create_architecture(config, num_classes=num_classes)
            self.model = self.model.to(self.device)
            logger.info(f"Created event detection model with {self.model.get_num_parameters():,} parameters")
        
        # Get tokenizer (use self.config which is now guaranteed to exist)
        self.tokenizer = get_tokenizer(self.config.model_name if self.config else 'bert-base-uncased')
        
    def train(self, 
              train_loader: DataLoader,
              val_loader: Optional[DataLoader] = None,
              epochs: int = 10,
              learning_rate: float = 2e-5,
              save_path: Optional[str] = None,
              **kwargs) -> Dict[str, Any]:
        """
        Train event detection model.
        
        Args:
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data (optional)
            epochs: Number of training epochs
            learning_rate: Learning rate for optimizer
            save_path: Path to save best model checkpoint
            **kwargs: Additional arguments passed to train_model
            
        Returns:
            Dictionary with training history
        """
        logger.info(f"Starting training for {epochs} epochs")
        
        # Create optimizer
        import torch.optim as optim
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)
        
        # Use train_model from models.train
        # Don't let train_model save (it doesn't have config), we'll save after with config
        history = train_model(
            model=self.model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=epochs,  # train_model expects num_epochs, not epochs
            optimizer=optimizer,
            device=self.device,
            save_path=None,  # Don't save here, we'll save with config after
            save_best=False,  # We'll handle saving ourselves
            **kwargs
        )
        
        # Save model properly with config using EventDetector.save()
        if save_path:
            self.save(save_path)
            logger.info(f"Model saved with config to {save_path}")
        
        logger.info("Training completed")
        
        return history
    
    def detect(self, 
               texts: List[str],
               return_probabilities: bool = True,
               return_top_k: Optional[int] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Detect events in texts (inference).
        
        Args:
            texts: List of text strings to classify
            return_probabilities: Whether to return probability distributions
            return_top_k: Return top-k predictions (if None, returns only top-1)
            
        Returns:
            Tuple of (predictions, probabilities)
                - predictions: Array of predicted class indices
                - probabilities: Array of probability distributions (if return_probabilities=True)
        """
        self.model.eval()
        
        # Preprocess and tokenize texts
        # Use batch processing for efficiency
        preprocessed = preprocess_pipeline(
            texts,
            model_name=self.config.model_name if self.config else 'bert-base-uncased',
            max_length=512,
            clean=True
        )
        
        # Extract tokenized output
        tokenized = preprocessed.get('tokenized')
        if tokenized is None:
            # Fallback: tokenize directly
            from data.preprocess import tokenize_texts
            tokenized = tokenize_texts(
                texts,
                model_name=self.config.model_name if self.config else 'bert-base-uncased',
                max_length=512
            )
        
        # Move to device
        input_ids = tokenized['input_ids'].to(self.device)
        attention_mask = tokenized['attention_mask'].to(self.device)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)
            probabilities = torch.softmax(outputs, dim=1)
            
            if return_top_k:
                # Return top-k predictions
                top_k_probs, top_k_indices = torch.topk(probabilities, k=min(return_top_k, self.num_classes), dim=1)
                predictions = top_k_indices.cpu().numpy()
                prob_values = top_k_probs.cpu().numpy()
                
                # Format as list of tuples (class_idx, probability) for each sample
                formatted_predictions = []
                for i in range(len(texts)):
                    preds = [(int(predictions[i][j]), float(prob_values[i][j])) 
                            for j in range(len(predictions[i]))]
                    formatted_predictions.append(preds)
                
                return np.array(formatted_predictions, dtype=object), probabilities.cpu().numpy()
            else:
                # Return top-1 predictions
                predictions = torch.argmax(probabilities, dim=1).cpu().numpy()
                
                if return_probabilities:
                    return predictions, probabilities.cpu().numpy()
                else:
                    return predictions, None
    
    def evaluate(self, 
                 dataloader: DataLoader) -> Dict[str, float]:
        """
        Evaluate model on a dataset.
        
        Args:
            dataloader: DataLoader for evaluation data
            
        Returns:
            Dictionary with evaluation metrics (accuracy, precision, recall, F1)
        """
        from models.train import evaluate as evaluate_model
        accuracy, metrics = evaluate_model(self.model, dataloader, self.device)
        return metrics
    
    def save(self, save_path: str):
        """
        Save model checkpoint.
        
        Args:
            save_path: Path to save checkpoint
        """
        import os
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'config': self.config.__dict__ if self.config else None,
            'num_classes': self.num_classes,
            'model_info': self.model.get_model_info() if hasattr(self.model, 'get_model_info') else {}
        }
        
        torch.save(checkpoint, save_path)
        logger.info(f"Model saved to {save_path}")
    
    def load(self, load_path: str):
        """
        Load model from checkpoint.
        
        Args:
            load_path: Path to checkpoint file
        """
        checkpoint = torch.load(load_path, map_location=self.device, weights_only=False)
        
        # Load model state
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        
        # Load config if available
        if checkpoint.get('config'):
            from models.architectures.config import ArchitectureConfig
            if isinstance(checkpoint['config'], dict):
                self.config = ArchitectureConfig(**checkpoint['config'])
            else:
                self.config = checkpoint['config']
        
        # Update num_classes if available
        if 'num_classes' in checkpoint:
            self.num_classes = checkpoint['num_classes']
        
        logger.info(f"Model loaded from {load_path}")
    
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """
        Get probability distributions for texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            Array of probability distributions [n_samples, n_classes]
        """
        _, probabilities = self.detect(texts, return_probabilities=True)
        return probabilities
    
    def predict(self, texts: List[str]) -> np.ndarray:
        """
        Get class predictions for texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            Array of predicted class indices [n_samples]
        """
        predictions, _ = self.detect(texts, return_probabilities=False)
        return predictions
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information.
        
        Returns:
            Dictionary with model information
        """
        return {
            'num_classes': self.num_classes,
            'device': str(self.device),
            'config': self.config.__dict__ if self.config else None,
            'model_info': self.model.get_model_info() if hasattr(self.model, 'get_model_info') else {}
        }


def create_event_detector(config: Optional[ArchitectureConfig] = None,
                         num_classes: int = 25,
                         device: str = 'cuda',
                         checkpoint_path: Optional[str] = None) -> EventDetector:
    """
    Factory function to create EventDetector.
    
    Args:
        config: ArchitectureConfig for custom architecture
        num_classes: Number of event classes
        device: Device to run on
        checkpoint_path: Path to saved model checkpoint
        
    Returns:
        EventDetector instance
    """
    return EventDetector(
        config=config,
        num_classes=num_classes,
        device=device,
        model_name=checkpoint_path
    )


if __name__ == "__main__":
    # Test EventDetector
    print("=" * 70)
    print("Testing EventDetector")
    print("Author: Shashank Raj")
    print("=" * 70)
    
    # Create detector with default config
    detector = EventDetector(num_classes=25, device='cpu')
    
    # Get model info
    info = detector.get_model_info()
    print(f"\nEventDetector Information:")
    print(f"  Number of classes: {info['num_classes']}")
    print(f"  Device: {info['device']}")
    print(f"  Model parameters: {info['model_info'].get('num_parameters', 'N/A'):,}")
    
    # Test inference with dummy texts
    print("\nTesting inference...")
    test_texts = [
        "This is a test event about technology.",
        "Another event related to sports and entertainment."
    ]
    
    predictions, probabilities = detector.detect(test_texts)
    
    print(f"  Input texts: {len(test_texts)}")
    print(f"  Predictions shape: {predictions.shape}")
    print(f"  Probabilities shape: {probabilities.shape if probabilities is not None else 'N/A'}")
    print(f"  ✓ Inference successful!")
    
    print("\n" + "=" * 70)
    print("EventDetector test completed!")

