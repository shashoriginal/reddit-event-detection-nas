"""
MTEB Reddit Dataset Loading Module

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This module handles loading and basic analysis of the MTEB Reddit Clustering dataset.
"""

from datasets import load_dataset
import pandas as pd
import json
import os
from typing import Dict, List, Tuple, Optional
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_mteb_reddit(cache_dir: Optional[str] = None) -> Dict:
    """
    Load MTEB Reddit Clustering dataset from Hugging Face.
    
    Args:
        cache_dir: Optional directory to cache the dataset
        
    Returns:
        Dictionary containing the loaded dataset with 'test' split
    """
    try:
        logger.info("Loading MTEB Reddit Clustering dataset...")
        
        # Load dataset from Hugging Face
        dataset = load_dataset(
            "mteb/reddit-clustering",
            cache_dir=cache_dir
        )
        
        logger.info(f"Dataset loaded successfully!")
        logger.info(f"Available splits: {list(dataset.keys())}")
        
        return dataset
    
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        raise


def save_dataset_stats(dataset: Dict, save_path: str = "data/dataset_stats.json") -> Dict:
    """
    Save dataset statistics to a JSON file.
    
    Args:
        dataset: The loaded dataset
        save_path: Path to save the statistics file
        
    Returns:
        Dictionary containing the computed statistics
    """
    try:
        logger.info("Computing dataset statistics...")
        
        # Get test split (MTEB dataset typically has only test split)
        if 'test' in dataset:
            test_data = dataset['test']
        elif 'default' in dataset:
            test_data = dataset['default']
        else:
            # Get first available split
            first_split = list(dataset.keys())[0]
            test_data = dataset[first_split]
        
        # Compute statistics
        total_samples = len(test_data)
        
        # Extract labels/clusters
        if isinstance(test_data[0], dict):
            labels = [item.get('labels', item.get('label', [])) for item in test_data]
            if labels and isinstance(labels[0], list):
                # Flatten if labels are lists
                all_labels = [label for sublist in labels if isinstance(sublist, list) for label in sublist]
            else:
                all_labels = labels
        else:
            all_labels = []
        
        num_clusters = len(set(all_labels)) if all_labels else 0
        
        # Extract sentences/texts
        if isinstance(test_data[0], dict):
            texts = []
            for item in test_data:
                if 'sentences' in item:
                    if isinstance(item['sentences'], list):
                        texts.extend(item['sentences'])
                    else:
                        texts.append(item['sentences'])
                elif 'text' in item:
                    texts.append(item['text'])
            
            avg_text_length = sum(len(str(text).split()) for text in texts) / len(texts) if texts else 0
        else:
            avg_text_length = 0
        
        stats = {
            'total_samples': total_samples,
            'num_clusters': num_clusters,
            'avg_text_length': round(avg_text_length, 2),
            'dataset_name': 'mteb/reddit-clustering',
            'splits': list(dataset.keys())
        }
        
        # Save to file
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        logger.info(f"Dataset statistics saved to {save_path}")
        logger.info(f"Statistics: {json.dumps(stats, indent=2)}")
        
        return stats
    
    except Exception as e:
        logger.error(f"Failed to compute statistics: {e}")
        raise


def get_dataset_info(dataset: Dict) -> Dict[str, any]:
    """
    Get basic information about the dataset structure.
    
    Args:
        dataset: The loaded dataset
        
    Returns:
        Dictionary containing dataset information
    """
    info = {
        'splits': list(dataset.keys()),
        'features': {}
    }
    
    # Get features from first split
    if dataset:
        first_split = list(dataset.keys())[0]
        if hasattr(dataset[first_split], 'features'):
            info['features'] = {k: str(v) for k, v in dataset[first_split].features.items()}
    
    return info


def prepare_data_for_training(dataset: Dict, split: str = 'test') -> Tuple[List[str], List[int], Dict[str, int]]:
    """
    Prepare dataset for training by extracting texts and labels.
    
    Args:
        dataset: The loaded dataset
        split: Which split to use (default: 'test')
        
    Returns:
        Tuple of (texts, labels, label_mapping) where:
        - texts: List of text strings
        - labels: List of integer labels (0-indexed)
        - label_mapping: Dictionary mapping integer labels to original label names
    """
    try:
        logger.info(f"Preparing data from '{split}' split...")
        
        if split not in dataset:
            logger.warning(f"Split '{split}' not found. Using first available split.")
            split = list(dataset.keys())[0]
        
        data_split = dataset[split]
        
        texts = []
        raw_labels = []
        label_to_int = {}
        int_to_label = {}
        next_label_id = 0
        
        for item in data_split:
            # Extract text
            if isinstance(item, dict):
                # Handle different possible text fields
                text = None
                if 'sentences' in item:
                    # If sentences is a list, join them
                    if isinstance(item['sentences'], list):
                        text = ' '.join(str(s) for s in item['sentences'])
                    else:
                        text = str(item['sentences'])
                elif 'text' in item:
                    text = str(item['text'])
                elif len(item) > 0:
                    # Try to find text-like field (usually first non-label field)
                    for key, value in item.items():
                        if key not in ['labels', 'label'] and isinstance(value, (str, list)):
                            if isinstance(value, list):
                                text = ' '.join(str(s) for s in value)
                            else:
                                text = str(value)
                            break
                
                if text is None or not text.strip():
                    continue
                
                # Extract label (can be string or number)
                label = None
                if 'labels' in item:
                    label = item['labels']
                    if isinstance(label, list):
                        # Take first label if it's a list
                        label = label[0] if label else None
                elif 'label' in item:
                    label = item['label']
                
                if label is None:
                    label = "unknown"
                
                # Convert label to integer (create mapping for string labels)
                if isinstance(label, str):
                    if label not in label_to_int:
                        label_to_int[label] = next_label_id
                        int_to_label[next_label_id] = label
                        next_label_id += 1
                    label_int = label_to_int[label]
                else:
                    # Already numeric
                    label_int = int(label)
                    if label_int not in int_to_label:
                        int_to_label[label_int] = str(label_int)
                
                texts.append(text)
                raw_labels.append(label)
        
        # Convert raw labels to integer labels
        labels = []
        for raw_label in raw_labels:
            if isinstance(raw_label, str):
                labels.append(label_to_int.get(raw_label, 0))
            else:
                labels.append(int(raw_label))
        
        label_mapping = {
            'int_to_label': int_to_label,
            'label_to_int': label_to_int,
            'num_classes': len(label_to_int) if label_to_int else len(set(labels))
        }
        
        logger.info(f"Prepared {len(texts)} samples with {len(set(labels))} unique labels")
        logger.info(f"Label mapping: {len(label_to_int)} string labels mapped to integers")
        
        return texts, labels, label_mapping
    
    except Exception as e:
        logger.error(f"Failed to prepare data: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise


def main():
    """
    Main function to demonstrate dataset loading.
    """
    print("=" * 60)
    print("MTEB Reddit Dataset Loading")
    print("Author: Shashank Raj")
    print("Department of Computer Science Engineering, MSU")
    print("=" * 60)
    
    # Load dataset
    dataset = load_mteb_reddit()
    
    # Get dataset info
    info = get_dataset_info(dataset)
    print(f"\nDataset Information:")
    print(f"Splits available: {info['splits']}")
    
    # Compute and save statistics
    stats = save_dataset_stats(dataset)
    
    # Prepare data for training
    texts, labels, label_mapping = prepare_data_for_training(dataset)
    
    print(f"\nData Preparation Summary:")
    print(f"Total texts: {len(texts)}")
    print(f"Total labels: {len(labels)}")
    print(f"Unique labels: {len(set(labels))}")
    print(f"Number of classes: {label_mapping['num_classes']}")
    print(f"Average text length: {sum(len(t.split()) for t in texts) / len(texts):.2f} words")
    
    if label_mapping['label_to_int']:
        print(f"\nSample label mappings (showing first 5):")
        for i, (orig_label, int_label) in enumerate(list(label_mapping['label_to_int'].items())[:5]):
            print(f"  '{orig_label}' -> {int_label}")
    
    print("\n" + "=" * 60)
    print("Dataset loading completed successfully!")
    print("=" * 60)
    
    return dataset, stats, texts, labels, label_mapping


if __name__ == "__main__":
    dataset, stats, texts, labels, label_mapping = main()

