"""
Event Summarization Model

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This module implements text summarization for detected events using
pre-trained T5 transformer models.
"""

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer
from typing import List, Optional, Dict, Any, Union
import logging
import os
import numpy as np

logger = logging.getLogger(__name__)


class EventSummarizer:
    """
    Event summarization model using T5 transformer.
    
    This class provides text summarization capabilities for events detected
    in Reddit posts. It uses pre-trained T5 models for abstractive summarization.
    """
    
    # Available T5 model sizes
    MODEL_OPTIONS = {
        't5-small': {'params': 60_000_000, 'description': 'Small model, fast inference'},
        't5-base': {'params': 220_000_000, 'description': 'Base model, balanced'},
        't5-large': {'params': 770_000_000, 'description': 'Large model, best quality'},
        't5-3b': {'params': 3_000_000_000, 'description': '3B model, highest quality'}
    }
    
    def __init__(self, 
                 model_name: str = 't5-small',
                 device: str = 'cuda',
                 max_input_length: int = 512,
                 checkpoint_path: Optional[str] = None):
        """
        Initialize event summarizer.
        
        Args:
            model_name: T5 model name (default: 't5-small')
            device: Device to run on ('cuda' or 'cpu')
            max_input_length: Maximum input sequence length
            checkpoint_path: Path to fine-tuned model checkpoint (optional)
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model_name = model_name
        self.max_input_length = max_input_length
        
        logger.info(f"Initializing EventSummarizer with model: {model_name}")
        logger.info(f"Using device: {self.device}")
        
        # Load tokenizer
        try:
            self.tokenizer = T5Tokenizer.from_pretrained(model_name)
            logger.info(f"Tokenizer loaded: {model_name}")
        except Exception as e:
            logger.error(f"Failed to load tokenizer: {e}")
            raise
        
        # Load model
        try:
            if checkpoint_path and os.path.exists(checkpoint_path):
                logger.info(f"Loading model from checkpoint: {checkpoint_path}")
                self.model = T5ForConditionalGeneration.from_pretrained(checkpoint_path).to(self.device)
            else:
                logger.info(f"Loading pre-trained model: {model_name}")
                self.model = T5ForConditionalGeneration.from_pretrained(model_name).to(self.device)
            
            self.model.eval()
            logger.info(f"Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def summarize(self, 
                  texts: Union[str, List[str]],
                  max_length: int = 100,
                  min_length: int = 10,
                  num_beams: int = 4,
                  length_penalty: float = 0.6,
                  no_repeat_ngram_size: int = 3,
                  batch_size: int = 8,
                  prefix: str = "summarize: ") -> Union[str, List[str]]:
        """
        Generate summaries for texts.
        
        Args:
            texts: Single text string or list of text strings
            max_length: Maximum length of generated summary
            min_length: Minimum length of generated summary
            num_beams: Number of beams for beam search
            length_penalty: Length penalty for beam search
            no_repeat_ngram_size: Size of n-grams to avoid repeating
            batch_size: Batch size for processing
            prefix: Prefix to add before each text (T5 prompt)
            
        Returns:
            Single summary string if input is string, list of summaries if input is list
        """
        # Convert single text to list
        is_single = isinstance(texts, str)
        if is_single:
            texts = [texts]
        
        self.model.eval()
        all_summaries = []
        
        # Process in batches for efficiency
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_summaries = self._summarize_batch(
                batch_texts,
                max_length=max_length,
                min_length=min_length,
                num_beams=num_beams,
                length_penalty=length_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                prefix=prefix
            )
            all_summaries.extend(batch_summaries)
        
        # Return single string if input was single string
        if is_single:
            return all_summaries[0] if all_summaries else ""
        
        return all_summaries
    
    def _summarize_batch(self,
                        texts: List[str],
                        max_length: int,
                        min_length: int,
                        num_beams: int,
                        length_penalty: float,
                        no_repeat_ngram_size: int,
                        prefix: str) -> List[str]:
        """
        Summarize a batch of texts.
        
        Args:
            texts: List of text strings
            max_length: Maximum summary length
            min_length: Minimum summary length
            num_beams: Beam search width
            length_penalty: Length penalty
            no_repeat_ngram_size: N-gram repetition penalty
            prefix: Text prefix for T5
            
        Returns:
            List of summary strings
        """
        # Prepare input texts with prefix
        input_texts = [f"{prefix}{text}" for text in texts]
        
        # Tokenize
        try:
            encoded = self.tokenizer(
                input_texts,
                max_length=self.max_input_length,
                truncation=True,
                padding=True,
                return_tensors='pt'
            )
            
            input_ids = encoded['input_ids'].to(self.device)
            attention_mask = encoded['attention_mask'].to(self.device)
        except Exception as e:
            logger.error(f"Tokenization failed: {e}")
            return [""] * len(texts)
        
        # Generate summaries
        try:
            with torch.no_grad():
                output_ids = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_length=max_length,
                    min_length=min_length,
                    num_beams=num_beams,
                    length_penalty=length_penalty,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    early_stopping=True,
                    do_sample=False
                )
            
            # Decode summaries
            summaries = [
                self.tokenizer.decode(ids, skip_special_tokens=True)
                for ids in output_ids
            ]
            
            return summaries
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return [""] * len(texts)
    
    def summarize_events(self,
                        texts: List[str],
                        event_labels: Optional[List[int]] = None,
                        group_by_event: bool = False,
                        **kwargs) -> Union[List[str], Dict[int, str]]:
        """
        Summarize texts, optionally grouped by event labels.
        
        Args:
            texts: List of text strings to summarize
            event_labels: Optional list of event labels (for grouping)
            group_by_event: Whether to group summaries by event label
            **kwargs: Additional arguments passed to summarize()
            
        Returns:
            List of summaries if group_by_event=False, or dict mapping event_label->summary if True
        """
        if group_by_event and event_labels:
            # Group texts by event label
            event_groups = {}
            for text, label in zip(texts, event_labels):
                if label not in event_groups:
                    event_groups[label] = []
                event_groups[label].append(text)
            
            # Summarize each group
            event_summaries = {}
            for label, group_texts in event_groups.items():
                # Combine texts for the event (or summarize separately)
                combined_text = " ".join(group_texts)
                summary = self.summarize(combined_text, **kwargs)
                event_summaries[label] = summary
            
            return event_summaries
        else:
            # Summarize each text individually
            return self.summarize(texts, **kwargs)
    
    def save(self, save_path: str):
        """
        Save model to checkpoint.
        
        Args:
            save_path: Path to save checkpoint
        """
        import os
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        
        logger.info(f"Model saved to {save_path}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information.
        
        Returns:
            Dictionary with model information
        """
        num_params = sum(p.numel() for p in self.model.parameters())
        
        return {
            'model_name': self.model_name,
            'device': str(self.device),
            'num_parameters': num_params,
            'max_input_length': self.max_input_length,
            'model_description': self.MODEL_OPTIONS.get(
                self.model_name, 
                {}).get('description', 'Custom model')
        }


def create_event_summarizer(model_name: str = 't5-small',
                           device: str = 'cuda',
                           checkpoint_path: Optional[str] = None) -> EventSummarizer:
    """
    Factory function to create EventSummarizer.
    
    Args:
        model_name: T5 model name
        device: Device to run on
        checkpoint_path: Path to fine-tuned checkpoint
        
    Returns:
        EventSummarizer instance
    """
    return EventSummarizer(
        model_name=model_name,
        device=device,
        checkpoint_path=checkpoint_path
    )


if __name__ == "__main__":
    # Test EventSummarizer
    print("=" * 70)
    print("Testing EventSummarizer")
    print("Author: Shashank Raj")
    print("=" * 70)
    
    # Create summarizer
    summarizer = EventSummarizer(model_name='t5-small', device='cpu')
    
    # Get model info
    info = summarizer.get_model_info()
    print(f"\nEventSummarizer Information:")
    print(f"  Model: {info['model_name']}")
    print(f"  Device: {info['device']}")
    print(f"  Parameters: {info['num_parameters']:,}")
    print(f"  Description: {info['model_description']}")
    
    # Test summarization
    print("\nTesting summarization...")
    test_texts = [
        "The new AI technology breakthrough has revolutionized the way we think about machine learning. "
        "Researchers have developed a novel approach that combines neural networks with traditional algorithms. "
        "This advancement promises to significantly improve performance across various applications.",
        "The championship game was intense, with both teams giving their all. "
        "The final quarter saw multiple lead changes, and the game went into overtime. "
        "Ultimately, the home team secured victory with a last-second three-pointer."
    ]
    
    summaries = summarizer.summarize(test_texts, max_length=50)
    
    for i, (text, summary) in enumerate(zip(test_texts, summaries), 1):
        print(f"\nText {i}:")
        print(f"  Original: {text[:100]}...")
        print(f"  Summary: {summary}")
    
    print("\n" + "=" * 70)
    print("EventSummarizer test completed!")

