"""
Neural Models Package

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University
"""

from .architectures import SimpleTransformer, create_simple_transformer
from .train import (
    train_epoch,
    evaluate,
    train_model,
    save_checkpoint,
    load_checkpoint
)
from .event_detection import EventDetector, create_event_detector
from .summarization import EventSummarizer, create_event_summarizer

__all__ = [
    # Architectures
    'SimpleTransformer',
    'create_simple_transformer',
    # Training
    'train_epoch',
    'evaluate',
    'train_model',
    'save_checkpoint',
    'load_checkpoint',
    # Event Detection
    'EventDetector',
    'create_event_detector',
    # Summarization
    'EventSummarizer',
    'create_event_summarizer'
]

__author__ = "Shashank Raj"

