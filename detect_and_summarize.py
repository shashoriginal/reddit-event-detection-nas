"""
Integration script: Event Detection + Summarization

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This script demonstrates the complete pipeline: detecting events and summarizing them.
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

from models.event_detection import EventDetector, create_event_detector
from models.summarization import EventSummarizer, create_event_summarizer


def main():
    parser = argparse.ArgumentParser(description="Detect events and summarize texts")
    parser.add_argument(
        '--texts',
        type=str,
        nargs='+',
        help='Text(s) to process'
    )
    parser.add_argument(
        '--detector_path',
        type=str,
        default=None,
        help='Path to trained event detector model (optional)'
    )
    parser.add_argument(
        '--summarizer_model',
        type=str,
        default='t5-small',
        help='T5 model for summarization (default: t5-small)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device to use (default: cuda)'
    )
    parser.add_argument(
        '--group_by_event',
        action='store_true',
        help='Group summaries by event label'
    )
    
    args = parser.parse_args()
    
    device = args.device if args.device == 'cpu' else ('cuda' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'cpu')
    
    print("=" * 70)
    print("Event Detection and Summarization Pipeline")
    print("=" * 70)
    print()
    
    # Get texts
    if args.texts:
        texts = args.texts
    else:
        # Default test texts
        texts = [
            "The new AI technology breakthrough has revolutionized machine learning. "
            "Researchers developed a novel approach combining neural networks with traditional algorithms.",
            "The championship game was intense, with both teams giving their all. "
            "The final quarter saw multiple lead changes, and the game went into overtime.",
            "Scientists discovered a new planet in the habitable zone. "
            "The planet shows signs of having an atmosphere and could support life."
        ]
        print("Using default test texts...")
    
    print(f"Processing {len(texts)} text(s)")
    print()
    
    # Initialize Event Detector
    print("Loading Event Detector...")
    try:
        detector = create_event_detector(
            num_classes=25,
            device=device,
            checkpoint_path=args.detector_path
        )
        print("✓ Event Detector loaded")
    except Exception as e:
        print(f"✗ Failed to load Event Detector: {e}")
        return 1
    
    # Initialize Summarizer
    print("Loading Summarizer...")
    try:
        summarizer = create_event_summarizer(
            model_name=args.summarizer_model,
            device=device
        )
        print("✓ Summarizer loaded")
    except Exception as e:
        print(f"✗ Failed to load Summarizer: {e}")
        return 1
    
    print()
    print("=" * 70)
    print("Processing Results")
    print("=" * 70)
    print()
    
    # Detect events
    print("Detecting events...")
    try:
        predictions, probabilities = detector.detect(texts, return_probabilities=True)
        print(f"✓ Detected events for {len(texts)} text(s)")
        print()
    except Exception as e:
        print(f"✗ Event detection failed: {e}")
        return 1
    
    # Display results
    if args.group_by_event:
        # Group and summarize
        print("Grouping by events and summarizing...")
        try:
            event_summaries = summarizer.summarize_events(
                texts,
                event_labels=predictions.tolist(),
                group_by_event=True,
                max_length=50
            )
            
            print(f"✓ Generated {len(event_summaries)} event summaries")
            print()
            
            for event_label, summary in event_summaries.items():
                count = sum(predictions == event_label)
                print(f"Event {event_label} ({count} texts):")
                print(f"  Summary: {summary}")
                print()
            
        except Exception as e:
            print(f"✗ Summarization failed: {e}")
            return 1
    else:
        # Individual summaries
        print("Generating individual summaries...")
        try:
            summaries = summarizer.summarize(texts, max_length=50)
            print(f"✓ Generated {len(summaries)} summaries")
            print()
            
            for i, (text, pred, prob, summary) in enumerate(zip(texts, predictions, probabilities.max(axis=1), summaries), 1):
                print(f"Text {i}:")
                print(f"  Event: {pred} (confidence: {prob:.3f})")
                print(f"  Original: {text[:80]}...")
                print(f"  Summary: {summary}")
                print()
            
        except Exception as e:
            print(f"✗ Summarization failed: {e}")
            return 1
    
    print("=" * 70)
    print("Pipeline completed successfully!")
    print("=" * 70)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

