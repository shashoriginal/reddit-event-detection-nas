# Event Detection from Reddit Social Media Data Using Neural Architecture Search

This project implements an automated event detection system for Reddit social media data using Neural Architecture Search (NAS) with multi-objective optimization. The system employs NSGA-II to discover optimal transformer architectures that balance accuracy and efficiency for event detection tasks.

## Author

**Shashank Raj**  
Department of Computer Science  
Michigan State University

## Overview

The system uses Neural Architecture Search with NSGA-II multi-objective optimization to automatically discover optimal neural network architectures for event detection. It includes:

- **Event Detection**: Multi-class classification of Reddit posts into event categories
- **Neural Architecture Search**: Automated discovery of optimal transformer architectures
- **Multi-Objective Optimization**: Balancing accuracy and efficiency using NSGA-II
- **RegNAS Pattern Extraction**: Extracting regularity patterns from Pareto-optimal solutions
- **Real-Time Summarization**: T5-based abstractive summarization of detected events

## Project Structure

```
├── data/                    # Data loading and preprocessing
├── models/                   # Model architectures and training
│   ├── architectures/       # Base transformer architectures
│   ├── trained/            # Saved model checkpoints
├── optimization/            # NSGA-II optimization and RegNAS
│   ├── nsga2/              # NSGA-II implementation
│   └── regnas/             # RegNAS pattern extraction
├── utils/                   # Utility functions
├── web/                     # Web dashboard
│   ├── api/                # FastAPI backend
│   └── frontend/            # Streamlit frontend
└── results/                 # Experimental results and reports
```

## Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/shashoriginal/reddit-event-detection-nas.git
cd reddit-event-detection-nas
```

### Step 2: Create Virtual Environment

**Windows:**
```bash
python -m venv myenv
myenv\Scripts\activate
```

**Linux/Mac:**
```bash
python3 -m venv myenv
source myenv/bin/activate
```

You should see `(myenv)` in your terminal prompt, indicating the virtual environment is active.

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note:** The requirements include PyTorch with CUDA support. If you need CPU-only version or a different CUDA version, install PyTorch separately:
```bash
# For CPU-only
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Or install from requirements.txt and PyTorch will be handled automatically
```

### Step 4: Verify Installation

```bash
python -c "import torch; import transformers; import streamlit; print('Installation successful!')"
```

## Usage

### Step-by-Step Guide

#### Option 1: Run Full Pipeline (Recommended for First Time)

This runs the complete pipeline from data loading to final model training:

```bash
# Activate virtual environment (if not already active)
myenv\Scripts\activate  # Windows
# or
source myenv/bin/activate  # Linux/Mac

# Run full pipeline
python run_full_pipeline.py
```

**For faster testing (skip time-consuming steps):**
```bash
# Skip NSGA-II optimization (takes ~20+ hours)
python run_full_pipeline.py --skip-nsga2

# Skip baseline training
python run_full_pipeline.py --skip-baseline

# Skip multiple stages
python run_full_pipeline.py --skip-baseline --skip-nsga2 --skip-regnas
```

**Customize optimization parameters:**
```bash
# Smaller population and fewer generations for faster runs
python run_full_pipeline.py --nsga2-pop-size 20 --nsga2-n-gen 30 --training-epochs 5
```

**Full pipeline options:**
- `--skip-baseline`: Skip baseline model training
- `--skip-nsga2`: Skip NSGA-II optimization (saves ~20+ hours)
- `--skip-regnas`: Skip RegNAS pattern extraction
- `--skip-training`: Skip final model training
- `--nsga2-pop-size`: NSGA-II population size (default: 30)
- `--nsga2-n-gen`: NSGA-II number of generations (default: 50)
- `--training-epochs`: Number of epochs for final training (default: 10)

#### Option 2: Run Individual Components

**Train Baseline Model:**
```bash
python train_baseline.py --epochs 15
```

**Run NSGA-II Optimization:**
```bash
python run_nsga2.py --pop-size 30 --n-gen 50
```

**Extract RegNAS Patterns:**
```bash
python run_regnas.py
```

**Train Event Detector:**
```bash
python train_event_detector.py --epochs 10 --batch-size 16
```

#### Option 3: Run Web Dashboard (Recommended for Evaluation)

Launch the interactive performance dashboard to evaluate trained models:

```bash
# Activate virtual environment
myenv\Scripts\activate  # Windows
# or
source myenv/bin/activate  # Linux/Mac

# Run dashboard
python run_performance_dashboard.py
```

The dashboard will open in your browser (typically at `http://localhost:8502`). The dashboard provides:
- Real-time model evaluation on the dataset
- Performance metrics (accuracy, precision, recall, F1-score)
- Confusion matrix visualization
- Per-sample predictions with confidence scores
- Real-time summarization grouped by event class

**Note:** Make sure you have trained models in `models/trained/research_paper/` directory before running the dashboard.

#### Option 4: Run API and Frontend Separately

**Start FastAPI Backend:**
```bash
# Terminal 1: Start API server
python run_api.py
```
The API will be available at `http://localhost:8000`

**Launch Streamlit Frontend:**
```bash
# Terminal 2: Start frontend (in a new terminal)
myenv\Scripts\activate  # Windows
python run_frontend.py
```
The frontend will open in your browser (typically at `http://localhost:8501`)

#### Option 5: Quick Event Detection and Summarization

For quick testing without training:

```bash
python detect_and_summarize.py --texts "Your text here" --detector-path models/trained/research_paper/regular_event_detector.pt
```

### Expected Runtime

- **Full Pipeline**: ~22 hours (on RTX 4060 Ti)
  - Baseline training: ~7 minutes
  - NSGA-II optimization: ~21.6 hours
  - RegNAS extraction: ~2 seconds
  - Final training: ~15 minutes
- **Web Dashboard**: Starts immediately, evaluation takes ~30 seconds
- **Individual Training**: 5-15 minutes per model

### Output Locations

- **Trained Models**: `models/trained/research_paper/`
- **Results**: `results/research_paper_run/`
- **Logs**: Console output and log files in `results/`

## Results

Experimental results demonstrate:
- **2x accuracy improvement**: Optimized architectures achieve 80% accuracy compared to 40% baseline
- **Efficient architectures**: DistilBERT-based models with 8 layers, 512 hidden size, 16 attention heads
- **Real-time performance**: Web dashboard achieves 96% accuracy on full dataset evaluation

Results are saved in the `results/` directory, including:
- Training curves and metrics
- Pareto front visualizations
- Model comparison charts
- LaTeX research report

## Key Features

- **Automated Architecture Search**: NSGA-II discovers optimal transformer configurations
- **Multi-Objective Optimization**: Balances accuracy and computational efficiency
- **Pattern Extraction**: RegNAS identifies common architectural principles
- **Real-Time Evaluation**: Interactive web dashboard for model performance analysis
- **Event Summarization**: T5-based abstractive summarization of detected events

## Technologies

- PyTorch for deep learning
- Hugging Face Transformers (BERT, DistilBERT, T5)
- PyMOO for multi-objective optimization
- Streamlit for web dashboard
- FastAPI for REST API

## License

This project is part of a research project for CSE 482 Big Data Analysis at Michigan State University.

