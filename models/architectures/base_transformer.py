"""
Simple Transformer Architecture for Event Detection

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This module implements a simple transformer-based architecture for event detection
from Reddit text data.
"""

import torch
import torch.nn as nn
from transformers import BertModel, BertConfig, DistilBertModel
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class SimpleTransformer(nn.Module):
    """
    Simple transformer model for event detection/classification.
    
    Uses a pre-trained BERT model as the encoder with a classification head.
    
    Args:
        num_classes: Number of output classes (default: 25 for MTEB Reddit dataset)
        hidden_size: Hidden dimension size (default: 768 for BERT-base)
        num_layers: Number of transformer layers (not used directly, but kept for consistency)
        dropout: Dropout probability (default: 0.1)
        model_name: Pre-trained model name (default: 'bert-base-uncased')
        freeze_bert: Whether to freeze BERT parameters (default: False)
    """
    
    def __init__(self, 
                 num_classes: int = 25,
                 hidden_size: int = 768,
                 num_layers: int = 6,  # Kept for compatibility with architecture search
                 dropout: float = 0.1,
                 model_name: str = 'bert-base-uncased',
                 freeze_bert: bool = False):
        super().__init__()
        
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.model_name = model_name
        self.is_distilbert = False  # Initialize default
        
        # Load pre-trained model (BERT or DistilBERT)
        try:
            if 'distilbert' in model_name.lower():
                self.bert = DistilBertModel.from_pretrained(model_name)
                self.is_distilbert = True
                logger.info(f"Loaded DistilBERT model: {model_name}")
            else:
                self.bert = BertModel.from_pretrained(model_name)
                self.is_distilbert = False
                logger.info(f"Loaded BERT model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            raise
        
        # Freeze BERT parameters if requested
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
            logger.info("BERT parameters frozen")
        
        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)
        
        # Initialize classifier weights
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            input_ids: Tokenized input sequences [batch_size, seq_length]
            attention_mask: Attention mask [batch_size, seq_length]
            
        Returns:
            Classification logits [batch_size, num_classes]
        """
        # Get model outputs
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Handle different model types
        if self.is_distilbert:
            # DistilBERT returns (last_hidden_state,), use first token (CLS)
            pooled = outputs.last_hidden_state[:, 0, :]
        else:
            # BERT has pooler_output
            pooled = outputs.pooler_output
        
        # Apply dropout
        pooled = self.dropout(pooled)
        
        # Classification
        logits = self.classifier(pooled)
        
        return logits
    
    def get_num_parameters(self) -> int:
        """
        Get total number of trainable parameters.
        
        Returns:
            Total number of parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_info(self) -> dict:
        """
        Get model information.
        
        Returns:
            Dictionary with model information
        """
        return {
            'num_classes': self.num_classes,
            'hidden_size': self.hidden_size,
            'model_name': self.model_name,
            'num_parameters': self.get_num_parameters(),
            'num_trainable_parameters': sum(p.numel() for p in self.parameters() if p.requires_grad)
        }


def create_simple_transformer(num_classes: int = 25,
                            hidden_size: int = 768,
                            model_name: str = 'bert-base-uncased',
                            **kwargs) -> SimpleTransformer:
    """
    Factory function to create a SimpleTransformer model.
    
    Args:
        num_classes: Number of output classes
        hidden_size: Hidden dimension (should match pre-trained model)
        model_name: Pre-trained model name
        **kwargs: Additional arguments for SimpleTransformer
        
    Returns:
        SimpleTransformer instance
    """
    return SimpleTransformer(
        num_classes=num_classes,
        hidden_size=hidden_size,
        model_name=model_name,
        **kwargs
    )


if __name__ == "__main__":
    # Test the model
    print("=" * 70)
    print("Testing SimpleTransformer Architecture")
    print("Author: Shashank Raj")
    print("=" * 70)
    
    # Create model
    model = SimpleTransformer(num_classes=25)
    
    # Get model info
    info = model.get_model_info()
    print(f"\nModel Information:")
    print(f"  Number of classes: {info['num_classes']}")
    print(f"  Hidden size: {info['hidden_size']}")
    print(f"  Total parameters: {info['num_parameters']:,}")
    print(f"  Trainable parameters: {info['num_trainable_parameters']:,}")
    
    # Test forward pass
    print("\nTesting forward pass...")
    batch_size = 2
    seq_length = 128
    
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))
    attention_mask = torch.ones(batch_size, seq_length)
    
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids, attention_mask)
    
    print(f"  Input shape: {input_ids.shape}")
    print(f"  Output shape: {outputs.shape}")
    print(f"  ✓ Forward pass successful!")
    
    print("\n" + "=" * 70)
    print("Model test completed!")

