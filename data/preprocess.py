"""
Basic Data Preprocessing Module

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This module provides text cleaning and preprocessing utilities for Reddit data.
"""

import re
import nltk
import logging
from typing import List, Union, Optional, Dict
from transformers import AutoTokenizer
import warnings

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Download NLTK data (with error handling)
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    NLTK_AVAILABLE = True
except Exception as e:
    logger.warning(f"NLTK resources not available: {e}. Some features may be limited.")
    NLTK_AVAILABLE = False
    stopwords = None

# Cache for tokenizers
_tokenizer_cache: Dict[str, AutoTokenizer] = {}


def clean_text(text: str, 
               remove_urls: bool = True,
               remove_special_chars: bool = True,
               normalize_whitespace: bool = True,
               lowercase: bool = False,
               remove_stopwords: bool = False) -> str:
    """
    Basic text cleaning function.
    
    Args:
        text: Input text to clean
        remove_urls: Remove URLs from text
        remove_special_chars: Remove special characters (keep alphanumeric, spaces, basic punctuation)
        normalize_whitespace: Normalize multiple spaces to single space
        lowercase: Convert text to lowercase
        remove_stopwords: Remove stopwords (requires NLTK)
        
    Returns:
        Cleaned text string
    """
    if not isinstance(text, str):
        text = str(text)
    
    if not text.strip():
        return ""
    
    # Remove URLs
    if remove_urls:
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.IGNORECASE)
    
    # Remove special characters (keep alphanumeric, spaces, and basic punctuation)
    if remove_special_chars:
        # Keep letters, numbers, spaces, and basic punctuation
        text = re.sub(r'[^\w\s.,!?;:\'\"-]', '', text)
    
    # Normalize whitespace
    if normalize_whitespace:
        text = ' '.join(text.split())
    
    # Convert to lowercase
    if lowercase:
        text = text.lower()
    
    # Remove stopwords
    if remove_stopwords and NLTK_AVAILABLE and stopwords:
        try:
            # Get stopwords for English
            stop_words = set(stopwords.words('english'))
            # Tokenize and remove stopwords
            words = word_tokenize(text)
            words = [word for word in words if word.lower() not in stop_words]
            text = ' '.join(words)
        except Exception as e:
            logger.warning(f"Failed to remove stopwords: {e}")
    
    return text.strip()


def clean_text_batch(texts: List[str], **kwargs) -> List[str]:
    """
    Clean a batch of texts.
    
    Args:
        texts: List of text strings to clean
        **kwargs: Additional arguments passed to clean_text()
        
    Returns:
        List of cleaned text strings
    """
    return [clean_text(text, **kwargs) for text in texts]


def get_tokenizer(model_name: str = 'bert-base-uncased', 
                  cache: bool = True) -> AutoTokenizer:
    """
    Get or create a tokenizer, with optional caching.
    
    Args:
        model_name: Name of the transformer model for tokenization
        cache: Whether to cache the tokenizer (recommended for performance)
        
    Returns:
        AutoTokenizer instance
    """
    if cache and model_name in _tokenizer_cache:
        return _tokenizer_cache[model_name]
    
    try:
        logger.info(f"Loading tokenizer: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        if cache:
            _tokenizer_cache[model_name] = tokenizer
        
        return tokenizer
    
    except Exception as e:
        logger.error(f"Failed to load tokenizer {model_name}: {e}")
        raise


def tokenize_texts(texts: Union[str, List[str]], 
                   model_name: str = 'bert-base-uncased',
                   max_length: int = 512,
                   truncation: bool = True,
                   padding: bool = True,
                   return_tensors: Optional[str] = 'pt',
                   add_special_tokens: bool = True) -> Dict:
    """
    Tokenize texts using a transformer tokenizer (e.g., BERT).
    
    Args:
        texts: Single text string or list of text strings
        model_name: Name of the transformer model
        max_length: Maximum sequence length
        truncation: Whether to truncate sequences
        padding: Whether to pad sequences
        return_tensors: Return format ('pt' for PyTorch, 'tf' for TensorFlow, None for lists)
        add_special_tokens: Whether to add special tokens (CLS, SEP, etc.)
        
    Returns:
        Dictionary containing tokenized texts (input_ids, attention_mask, etc.)
    """
    # Convert single text to list
    if isinstance(texts, str):
        texts = [texts]
    
    # Get tokenizer
    tokenizer = get_tokenizer(model_name)
    
    # Tokenize
    try:
        encoded = tokenizer(
            texts,
            truncation=truncation,
            padding=padding,
            max_length=max_length,
            return_tensors=return_tensors,
            add_special_tokens=add_special_tokens
        )
        
        return encoded
    
    except Exception as e:
        logger.error(f"Tokenization failed: {e}")
        raise


def preprocess_pipeline(texts: Union[str, List[str]],
                       clean: bool = True,
                       tokenize: bool = True,
                       model_name: str = 'bert-base-uncased',
                       max_length: int = 512,
                       **clean_kwargs) -> Dict:
    """
    Complete preprocessing pipeline: cleaning and tokenization.
    
    Args:
        texts: Single text string or list of text strings
        clean: Whether to clean the text
        tokenize: Whether to tokenize the text
        model_name: Transformer model name for tokenization
        max_length: Maximum sequence length
        **clean_kwargs: Additional arguments for clean_text()
        
    Returns:
        Dictionary containing:
        - 'cleaned_texts': List of cleaned texts (if clean=True)
        - 'tokenized': Tokenized output (if tokenize=True)
        - 'original_texts': Original texts
    """
    result = {}
    
    # Convert to list if single string
    is_single = isinstance(texts, str)
    if is_single:
        texts = [texts]
    
    result['original_texts'] = texts
    
    # Clean texts
    if clean:
        cleaned = clean_text_batch(texts, **clean_kwargs)
        result['cleaned_texts'] = cleaned
        texts_to_tokenize = cleaned
    else:
        texts_to_tokenize = texts
    
    # Tokenize
    if tokenize:
        try:
            tokenized = tokenize_texts(
                texts_to_tokenize,
                model_name=model_name,
                max_length=max_length
            )
            result['tokenized'] = tokenized
        except Exception as e:
            logger.error(f"Tokenization in pipeline failed: {e}")
            result['tokenized'] = None
    
    return result


def get_text_statistics(texts: List[str]) -> Dict:
    """
    Compute statistics about a collection of texts.
    
    Args:
        texts: List of text strings
        
    Returns:
        Dictionary with statistics (avg_length, min_length, max_length, etc.)
    """
    if not texts:
        return {
            'num_texts': 0,
            'avg_length': 0,
            'min_length': 0,
            'max_length': 0,
            'avg_word_count': 0
        }
    
    lengths = [len(text) for text in texts]
    word_counts = [len(text.split()) for text in texts]
    
    stats = {
        'num_texts': len(texts),
        'avg_length': sum(lengths) / len(lengths),
        'min_length': min(lengths),
        'max_length': max(lengths),
        'avg_word_count': sum(word_counts) / len(word_counts),
        'min_word_count': min(word_counts),
        'max_word_count': max(word_counts),
        'total_characters': sum(lengths),
        'total_words': sum(word_counts)
    }
    
    return stats


def main():
    """
    Main function to demonstrate preprocessing pipeline.
    """
    print("=" * 70)
    print("Text Preprocessing Module")
    print("Author: Shashank Raj")
    print("Department of Computer Science Engineering, MSU")
    print("=" * 70)
    
    # Sample texts for testing
    sample_texts = [
        "Check out this awesome link: https://example.com/article! It's really cool.",
        "Reddit is a great platform for discussions and news updates.",
        "This is a test message with some URL: http://test.com and special chars!!!",
        "I love   multiple   spaces    in   text."
    ]
    
    print("\n[1] Testing text cleaning...")
    print("\nOriginal texts:")
    for i, text in enumerate(sample_texts, 1):
        print(f"  {i}. {text}")
    
    print("\nCleaned texts (remove URLs, special chars, normalize whitespace):")
    cleaned = clean_text_batch(sample_texts, remove_urls=True, remove_special_chars=True, 
                              normalize_whitespace=True)
    for i, text in enumerate(cleaned, 1):
        print(f"  {i}. {text}")
    
    print("\n[2] Testing tokenization...")
    try:
        tokenized = tokenize_texts(sample_texts[:2], max_length=128)
        print(f"✓ Tokenization successful!")
        print(f"  Input IDs shape: {tokenized['input_ids'].shape}")
        print(f"  Attention mask shape: {tokenized['attention_mask'].shape}")
    except Exception as e:
        print(f"✗ Tokenization failed: {e}")
    
    print("\n[3] Testing preprocessing pipeline...")
    try:
        result = preprocess_pipeline(sample_texts[:2], clean=True, tokenize=True)
        print(f"✓ Pipeline successful!")
        print(f"  Processed {len(result['cleaned_texts'])} texts")
        print(f"  Tokenized: {result['tokenized'] is not None}")
    except Exception as e:
        print(f"✗ Pipeline failed: {e}")
    
    print("\n[4] Text statistics...")
    stats = get_text_statistics(sample_texts)
    print(f"  Number of texts: {stats['num_texts']}")
    print(f"  Average length: {stats['avg_length']:.1f} characters")
    print(f"  Average word count: {stats['avg_word_count']:.1f} words")
    
    print("\n" + "=" * 70)
    print("Preprocessing module test completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()

