"""
PyTorch Dataset Utilities

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University
"""

import torch
from torch.utils.data import Dataset
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class TextClassificationDataset(Dataset):
    """
    PyTorch Dataset for text classification.
    
    Args:
        texts: List of text strings
        labels: List of integer labels
        tokenizer: Tokenizer function or AutoTokenizer
        max_length: Maximum sequence length
    """
    
    def __init__(self, 
                 texts: List[str],
                 labels: List[int],
                 tokenizer,
                 max_length: int = 512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        if len(self.texts) != len(self.labels):
            raise ValueError(f"Texts ({len(self.texts)}) and labels ({len(self.labels)}) must have same length")
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = str(self.texts[idx])
        label = int(self.labels[idx])
        
        # Tokenize text
        if hasattr(self.tokenizer, '__call__'):
            # If tokenizer is a function
            encoded = self.tokenizer(
                text,
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
        else:
            # If tokenizer is AutoTokenizer instance
            encoded = self.tokenizer(
                text,
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
        
        # Squeeze batch dimension if present
        return {
            'input_ids': encoded['input_ids'].squeeze(0),
            'attention_mask': encoded['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long)
        }

