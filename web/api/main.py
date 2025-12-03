"""
FastAPI Backend for Reddit Event Detection and Summarization

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This module provides REST API endpoints for event detection and summarization.
"""

import sys
import os
from contextlib import asynccontextmanager
from typing import List, Optional, Dict, Any

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import logging
import torch

from models.event_detection import EventDetector, create_event_detector
from models.summarization import EventSummarizer, create_event_summarizer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model instances
event_detector: Optional[EventDetector] = None
summarizer: Optional[EventSummarizer] = None


# Pydantic models for request/response
class TextInput(BaseModel):
    """Single text input for event detection."""
    text: str = Field(..., description="Text to analyze")


class BatchInput(BaseModel):
    """Batch text input for summarization."""
    texts: List[str] = Field(..., description="List of texts to process")


class DetectResponse(BaseModel):
    """Response for event detection."""
    prediction: int = Field(..., description="Predicted event class")
    confidence: float = Field(..., description="Confidence score")
    probabilities: Optional[Dict[str, float]] = Field(None, description="All class probabilities")


class SummarizeResponse(BaseModel):
    """Response for summarization."""
    summaries: List[str] = Field(..., description="Generated summaries")


class DetectAndSummarizeInput(BaseModel):
    """Input for combined detection and summarization."""
    texts: List[str] = Field(..., description="List of texts to process")
    group_by_event: bool = Field(False, description="Group summaries by event label")


class DetectAndSummarizeResponse(BaseModel):
    """Response for combined detection and summarization."""
    predictions: List[int] = Field(..., description="Predicted event classes")
    confidences: List[float] = Field(..., description="Confidence scores")
    summaries: List[str] = Field(..., description="Generated summaries")
    event_summaries: Optional[Dict[int, str]] = Field(None, description="Summaries grouped by event")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown."""
    # Startup
    logger.info("Starting up API...")
    await startup()
    yield
    # Shutdown
    logger.info("Shutting down API...")


async def startup():
    """Load models on startup."""
    global event_detector, summarizer
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    # Load Event Detector
    try:
        detector_path = os.getenv('DETECTOR_MODEL_PATH', None)
        if detector_path and os.path.exists(detector_path):
            logger.info(f"Loading EventDetector from: {detector_path}")
            event_detector = create_event_detector(
                num_classes=25,
                device=device,
                checkpoint_path=detector_path
            )
        else:
            logger.info("Creating EventDetector with default config")
            event_detector = create_event_detector(
                num_classes=25,
                device=device
            )
        logger.info("✓ EventDetector loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load EventDetector: {e}")
        raise
    
    # Load Summarizer
    try:
        summarizer_model = os.getenv('SUMMARIZER_MODEL', 't5-small')
        logger.info(f"Loading EventSummarizer with model: {summarizer_model}")
        summarizer = create_event_summarizer(
            model_name=summarizer_model,
            device=device
        )
        logger.info("✓ EventSummarizer loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load EventSummarizer: {e}")
        raise


# Create FastAPI app
app = FastAPI(
    title="Reddit Event Detection & Summarization API",
    description="API for detecting events and generating summaries from Reddit posts",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Reddit Event Detection & Summarization API",
        "version": "1.0.0",
        "endpoints": {
            "/detect": "POST - Detect events in text",
            "/summarize": "POST - Summarize texts",
            "/detect-and-summarize": "POST - Detect events and summarize",
            "/health": "GET - Health check",
            "/docs": "GET - API documentation"
        }
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "models_loaded": {
            "event_detector": event_detector is not None,
            "summarizer": summarizer is not None
        }
    }


@app.post("/detect", response_model=DetectResponse)
async def detect_events(input: TextInput):
    """
    Detect events in a single text.
    
    Args:
        input: TextInput containing the text to analyze
        
    Returns:
        DetectResponse with prediction, confidence, and probabilities
    """
    if event_detector is None:
        raise HTTPException(status_code=503, detail="Event detector not loaded")
    
    try:
        predictions, probabilities = event_detector.detect(
            [input.text],
            return_probabilities=True
        )
        
        pred = int(predictions[0])
        conf = float(probabilities[0].max())
        
        # Get top-k probabilities for all classes
        probs_dict = {
            f"class_{i}": float(prob) for i, prob in enumerate(probabilities[0])
        }
        
        return DetectResponse(
            prediction=pred,
            confidence=conf,
            probabilities=probs_dict
        )
    except Exception as e:
        logger.error(f"Detection error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/summarize", response_model=SummarizeResponse)
async def summarize_events(input: BatchInput):
    """
    Summarize a batch of texts.
    
    Args:
        input: BatchInput containing list of texts to summarize
        
    Returns:
        SummarizeResponse with generated summaries
    """
    if summarizer is None:
        raise HTTPException(status_code=503, detail="Summarizer not loaded")
    
    try:
        summaries = summarizer.summarize(
            input.texts,
            max_length=100,
            min_length=20
        )
        
        return SummarizeResponse(summaries=summaries)
    except Exception as e:
        logger.error(f"Summarization error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/detect-and-summarize", response_model=DetectAndSummarizeResponse)
async def detect_and_summarize(input: DetectAndSummarizeInput):
    """
    Detect events and summarize texts in one call.
    
    Args:
        input: DetectAndSummarizeInput containing texts and options
        
    Returns:
        DetectAndSummarizeResponse with predictions and summaries
    """
    if event_detector is None or summarizer is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        # Detect events
        predictions, probabilities = event_detector.detect(
            input.texts,
            return_probabilities=True
        )
        
        confidences = [float(prob.max()) for prob in probabilities]
        
        # Summarize
        if input.group_by_event:
            # Group by event and summarize
            event_summaries = summarizer.summarize_events(
                input.texts,
                event_labels=predictions.tolist(),
                group_by_event=True,
                max_length=100
            )
            
            # Also get individual summaries for consistency
            individual_summaries = summarizer.summarize(
                input.texts,
                max_length=100
            )
            
            return DetectAndSummarizeResponse(
                predictions=predictions.tolist(),
                confidences=confidences,
                summaries=individual_summaries,
                event_summaries={int(k): v for k, v in event_summaries.items()}
            )
        else:
            # Individual summaries
            summaries = summarizer.summarize(
                input.texts,
                max_length=100
            )
            
            return DetectAndSummarizeResponse(
                predictions=predictions.tolist(),
                confidences=confidences,
                summaries=summaries
            )
    except Exception as e:
        logger.error(f"Detection and summarization error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model-info")
async def get_model_info():
    """
    Get information about loaded models.
    
    Returns:
        Dictionary with model information
    """
    info = {
        "event_detector": None,
        "summarizer": None
    }
    
    if event_detector is not None:
        info["event_detector"] = event_detector.get_model_info()
    
    if summarizer is not None:
        info["summarizer"] = summarizer.get_model_info()
    
    return info


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

