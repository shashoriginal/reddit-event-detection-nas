"""
Script to run the FastAPI backend server

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

Usage:
    python run_api.py [--host HOST] [--port PORT] [--reload]
"""

import sys
import os
import argparse

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import uvicorn

def main():
    parser = argparse.ArgumentParser(description="Run FastAPI backend server")
    parser.add_argument(
        '--host',
        type=str,
        default='0.0.0.0',
        help='Host to bind to (default: 0.0.0.0)'
    )
    parser.add_argument(
        '--port',
        type=int,
        default=8000,
        help='Port to bind to (default: 8000)'
    )
    parser.add_argument(
        '--reload',
        action='store_true',
        help='Enable auto-reload for development'
    )
    parser.add_argument(
        '--detector-path',
        type=str,
        default=None,
        help='Path to trained event detector model'
    )
    parser.add_argument(
        '--summarizer-model',
        type=str,
        default='t5-small',
        help='T5 model for summarization (default: t5-small)'
    )
    
    args = parser.parse_args()
    
    # Set environment variables for model paths
    if args.detector_path:
        os.environ['DETECTOR_MODEL_PATH'] = args.detector_path
    if args.summarizer_model:
        os.environ['SUMMARIZER_MODEL'] = args.summarizer_model
    
    print("=" * 70)
    print("Starting FastAPI Backend Server")
    print("=" * 70)
    print(f"Host: {args.host}")
    print(f"Port: {args.port}")
    print(f"Reload: {args.reload}")
    print()
    print("API will be available at:")
    print(f"  http://{args.host}:{args.port}")
    print(f"  http://localhost:{args.port}")
    print()
    print("API Documentation:")
    print(f"  http://localhost:{args.port}/docs")
    print()
    print("Press Ctrl+C to stop the server")
    print("=" * 70)
    print()
    
    uvicorn.run(
        "web.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )


if __name__ == "__main__":
    main()

