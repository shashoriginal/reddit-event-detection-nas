"""
Data Loading and Preprocessing Module

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University
"""

from .load_dataset import (
    load_mteb_reddit,
    save_dataset_stats,
    get_dataset_info,
    prepare_data_for_training
)

from .preprocess import (
    clean_text,
    clean_text_batch,
    tokenize_texts,
    preprocess_pipeline,
    get_text_statistics,
    get_tokenizer
)

__all__ = [
    # Dataset loading
    'load_mteb_reddit',
    'save_dataset_stats',
    'get_dataset_info',
    'prepare_data_for_training',
    # Preprocessing
    'clean_text',
    'clean_text_batch',
    'tokenize_texts',
    'preprocess_pipeline',
    'get_text_statistics',
    'get_tokenizer'
]

__author__ = "Shashank Raj"

