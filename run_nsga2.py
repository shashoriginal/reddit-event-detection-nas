"""
NSGA-II Optimization Runner

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This script runs NSGA-II optimization for neural architecture search.
"""

import sys
import site
import os

# CRITICAL: Import PyMOO BEFORE adding project root to path
# This ensures we get the installed package, not the local directory
project_root = os.path.dirname(os.path.abspath(__file__))
local_pymoo_dir = os.path.join(project_root, 'pymoo')

# Remove project root temporarily to prevent local pymoo import
project_root_in_path = project_root in sys.path
if project_root_in_path:
    sys.path.remove(project_root)

# Ensure site-packages is prioritized
site_packages_paths = site.getsitepackages()
if site_packages_paths:
    for sp_path in site_packages_paths:
        if sp_path not in sys.path:
            sys.path.insert(0, sp_path)

# Import PyMOO and all submodules we need NOW (while project root is removed)
if 'pymoo' not in sys.modules:
    import pymoo

# Pre-import all PyMOO submodules we'll use to ensure they're loaded from site-packages
try:
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.rnd import FloatRandomSampling
    from pymoo.termination import get_termination
    from pymoo.optimize import minimize
except ImportError as e:
    raise ImportError(f"Failed to import PyMOO modules: {e}")

# Verify it's from site-packages, not local directory
if hasattr(pymoo, '__file__'):
    pymoo_file = pymoo.__file__
    if pymoo_file and local_pymoo_dir in pymoo_file:
        raise ImportError(f"PyMOO was incorrectly loaded from local directory: {pymoo_file}")

# Now add project root back (after all pymoo modules are imported)
if project_root_in_path and project_root not in sys.path:
    sys.path.insert(0, project_root)
elif not project_root_in_path and project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
import logging
from torch.utils.data import DataLoader

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import project modules
from data.load_dataset import load_mteb_reddit, prepare_data_for_training
from data.preprocess import get_tokenizer
from utils.dataset import TextClassificationDataset
from optimization.nsga2 import ArchitectureProblem, run_nsga2_optimization, save_pareto_results, analyze_pareto_front


def main():
    """
    Main function to run NSGA-II optimization.
    """
    print("=" * 70)
    print("NSGA-II Neural Architecture Search")
    print("Author: Shashank Raj")
    print("Department of Computer Science Engineering, MSU")
    print("=" * 70)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load dataset
    logger.info("Loading dataset...")
    dataset = load_mteb_reddit()
    texts, labels, label_mapping = prepare_data_for_training(dataset)
    
    num_classes = label_mapping['num_classes']
    logger.info(f"Number of classes: {num_classes}")
    logger.info(f"Number of samples: {len(texts)}")
    
    # Get tokenizer
    logger.info("Loading tokenizer...")
    tokenizer = get_tokenizer('bert-base-uncased')
    
    # Prepare data loaders
    logger.info("Preparing data loaders...")
    
    # Split data
    split_idx = int(len(texts) * 0.8)
    train_texts = texts[:split_idx]
    train_labels = labels[:split_idx]
    val_texts = texts[split_idx:]
    val_labels = labels[split_idx:]
    
    # Create datasets
    train_dataset = TextClassificationDataset(
        train_texts, train_labels, tokenizer, max_length=512
    )
    val_dataset = TextClassificationDataset(
        val_texts, val_labels, tokenizer, max_length=512
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=4,
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )
    
    logger.info(f"Train samples: {len(train_texts)}, Val samples: {len(val_texts)}")
    
    # Create optimization problem
    logger.info("Creating optimization problem...")
    problem = ArchitectureProblem(
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_classes=num_classes,
        quick_train_epochs=3,
        quick_train_batches=5  # Limit batches for faster evaluation
    )
    
    # Run NSGA-II optimization
    logger.info("\n" + "=" * 70)
    logger.info("Starting NSGA-II Optimization")
    logger.info("=" * 70)
    
    res = run_nsga2_optimization(
        problem=problem,
        pop_size=10,  # Small population for testing
        n_gen=5,      # Small number of generations for testing
        seed=42,
        verbose=True
    )
    
    # Analyze results
    logger.info("\n" + "=" * 70)
    logger.info("Analyzing Results")
    logger.info("=" * 70)
    
    analysis = analyze_pareto_front(res, problem)
    logger.info(f"Number of Pareto solutions: {analysis['n_solutions']}")
    logger.info(f"Accuracy range: [{analysis['accuracy']['min']:.4f}, {analysis['accuracy']['max']:.4f}]")
    logger.info(f"Efficiency range: [{analysis['efficiency']['min']:.4f}, {analysis['efficiency']['max']:.4f}]")
    
    # Save results
    os.makedirs('results', exist_ok=True)
    save_path = 'results/pareto_results.json'
    save_pareto_results(res, save_path)
    
    logger.info(f"\nResults saved to: {save_path}")
    logger.info("=" * 70)
    logger.info("Optimization completed!")
    
    return res, analysis


if __name__ == "__main__":
    res, analysis = main()

