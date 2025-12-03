"""
Complete Pipeline Script: NSGA-II Neural Architecture Search for Event Detection and Summarization

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This script runs the complete pipeline:
1. Data loading and preprocessing
2. Baseline model training
3. NSGA-II optimization
4. RegNAS pattern extraction
5. Final model training (baseline, optimized, regular)
6. Evaluation and results saving

Usage:
    python run_full_pipeline.py [--skip-baseline] [--skip-nsga2] [--skip-regnas] [--skip-training]
"""

import sys
import os
import json
import argparse
import logging
import time
from datetime import datetime
from typing import Dict, Any, Optional, Tuple
from pathlib import Path

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader

# Import project modules
from data.load_dataset import load_mteb_reddit, prepare_data_for_training, save_dataset_stats
from data.preprocess import get_tokenizer
from utils.dataset import TextClassificationDataset
from models.architectures.base_transformer import SimpleTransformer
from models.architectures.config import ArchitectureConfig
from models.architectures.factory import create_architecture
from models.event_detection import EventDetector, create_event_detector
from models.summarization import EventSummarizer, create_event_summarizer
from models.train import train_model, evaluate
from optimization.nsga2 import (
    ArchitectureProblem,
    run_nsga2_optimization, 
    save_pareto_results, 
    load_pareto_results,
    analyze_pareto_front
)
from optimization.regnas import RegNASExtractor

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'pipeline_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class PipelineRunner:
    """Complete pipeline runner with result saving."""
    
    def __init__(self, 
                 results_dir: str = 'results',
                 models_dir: str = 'models/trained',
                 device: Optional[str] = None):
        """
        Initialize pipeline runner.
        
        Args:
            results_dir: Directory to save all results
            models_dir: Directory to save trained models
            device: Device to use ('cuda' or 'cpu'), auto-detected if None
        """
        self.results_dir = Path(results_dir)
        self.models_dir = Path(models_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = torch.device(
            device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        )
        
        self.pipeline_results = {
            'timestamp': datetime.now().isoformat(),
            'device': str(self.device),
            'stages': {}
        }
        
        logger.info(f"Pipeline initialized - Device: {self.device}, Results: {self.results_dir}")
    
    def save_results(self, filename: str = 'pipeline_results.json'):
        """Save pipeline results to JSON."""
        results_path = self.results_dir / filename
        with open(results_path, 'w') as f:
            json.dump(self.pipeline_results, f, indent=2)
        logger.info(f"Pipeline results saved to {results_path}")
    
    def stage_1_data_preparation(self) -> Tuple[list, list, dict, DataLoader, DataLoader]:
        """
        Stage 1: Data loading and preprocessing.
        
        Returns:
            Tuple of (texts, labels, label_mapping, train_loader, val_loader)
        """
        logger.info("\n" + "=" * 70)
        logger.info("STAGE 1: DATA PREPARATION")
        logger.info("=" * 70)
        
        start_time = time.time()
        
        # Load dataset
        logger.info("Loading MTEB Reddit dataset...")
        dataset = load_mteb_reddit()
        
        # Prepare data
        logger.info("Preparing data for training...")
        texts, labels, label_mapping = prepare_data_for_training(dataset)
        
        num_classes = label_mapping['num_classes']
        logger.info(f"Dataset loaded: {len(texts)} samples, {num_classes} classes")
        
        # Save dataset statistics
        stats = save_dataset_stats(dataset, str(self.results_dir / 'dataset_stats.json'))
        
        # Get tokenizer
        logger.info("Loading tokenizer...")
        tokenizer = get_tokenizer('bert-base-uncased')
        
        # Split data (80/20 train/val)
        split_idx = int(len(texts) * 0.8)
        train_texts = texts[:split_idx]
        train_labels = labels[:split_idx]
        val_texts = texts[split_idx:]
        val_labels = labels[split_idx:]
        
        logger.info(f"Data split: {len(train_texts)} train, {len(val_texts)} validation")
        
        # Create datasets
        train_dataset = TextClassificationDataset(
            train_texts, train_labels, tokenizer, max_length=512
        )
        val_dataset = TextClassificationDataset(
            val_texts, val_labels, tokenizer, max_length=512
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, batch_size=4, shuffle=True, num_workers=0
        )
        val_loader = DataLoader(
            val_dataset, batch_size=4, shuffle=False, num_workers=0
        )
        
        elapsed_time = time.time() - start_time
        
        # Save stage results
        self.pipeline_results['stages']['data_preparation'] = {
            'status': 'completed',
            'elapsed_time': elapsed_time,
            'num_samples': len(texts),
            'num_classes': num_classes,
            'train_samples': len(train_texts),
            'val_samples': len(val_texts),
            'dataset_stats': stats
        }
        
        logger.info(f"Data preparation completed in {elapsed_time:.2f}s")
        
        return texts, labels, label_mapping, train_loader, val_loader
    
    def stage_2_baseline_training(self, 
                                  train_loader: DataLoader,
                                  val_loader: DataLoader,
                                  num_classes: int,
                                  epochs: int = 5) -> Tuple[SimpleTransformer, dict]:
        """
        Stage 2: Baseline model training.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_classes: Number of classes
            epochs: Number of training epochs
            
        Returns:
            Tuple of (trained_model, training_history)
        """
        logger.info("\n" + "=" * 70)
        logger.info("STAGE 2: BASELINE MODEL TRAINING")
        logger.info("=" * 70)
        
        start_time = time.time()
        
        # Create baseline model
        logger.info("Creating baseline model...")
        model = SimpleTransformer(
            num_classes=num_classes,
            hidden_size=768,
            model_name='bert-base-uncased'
        )
        model = model.to(self.device)
        
        model_info = model.get_model_info()
        logger.info(f"Model parameters: {model_info['num_parameters']:,}")
        
        # Setup training
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        
        # Train
        logger.info(f"Training for {epochs} epochs...")
        save_path = str(self.models_dir / 'baseline_model.pt')
        
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=epochs,
            optimizer=optimizer,
            device=self.device,
            criterion=criterion,
            save_path=save_path,
            save_best=True
        )
        
        # Final evaluation
        logger.info("Evaluating baseline model...")
        train_acc, train_metrics = evaluate(model, train_loader, self.device, criterion)
        val_acc, val_metrics = evaluate(model, val_loader, self.device, criterion)
        
        elapsed_time = time.time() - start_time
        
        # Save stage results
        self.pipeline_results['stages']['baseline_training'] = {
            'status': 'completed',
            'elapsed_time': elapsed_time,
            'epochs': epochs,
            'model_info': model_info,
            'final_metrics': {
                'train_accuracy': float(train_acc),
                'val_accuracy': float(val_acc),
                'train_metrics': {k: float(v) for k, v in train_metrics.items()},
                'val_metrics': {k: float(v) for k, v in val_metrics.items()}
            },
            'training_history': {
                'train_loss': [float(x) for x in history['train_loss']],
                'train_accuracy': [float(x) for x in history['train_accuracy']],
                'val_loss': [float(x) for x in history['val_loss']],
                'val_accuracy': [float(x) for x in history['val_accuracy']]
            },
            'model_path': save_path
        }
        
        logger.info(f"Baseline training completed in {elapsed_time:.2f}s")
        logger.info(f"Final Validation Accuracy: {val_acc:.4f}")
        
        return model, history
    
    def stage_3_nsga2_optimization(self,
                                   train_loader: DataLoader,
                                   val_loader: DataLoader,
                                   num_classes: int,
                                   pop_size: int = 30,
                                   n_gen: int = 50,
                                   quick_train_epochs: int = 3,
                                   quick_train_batches: int = 5) -> Tuple[Any, dict]:
        """
        Stage 3: NSGA-II multi-objective optimization.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_classes: Number of classes
            pop_size: Population size
            n_gen: Number of generations
            quick_train_epochs: Epochs for quick training during evaluation
            quick_train_batches: Batches per epoch for quick training
            
        Returns:
            Tuple of (optimization_result, analysis)
        """
        logger.info("\n" + "=" * 70)
        logger.info("STAGE 3: NSGA-II OPTIMIZATION")
        logger.info("=" * 70)
        
        start_time = time.time()
        
        # Create optimization problem
        logger.info("Creating optimization problem...")
        problem = ArchitectureProblem(
            train_loader=train_loader,
            val_loader=val_loader,
            device=str(self.device),
            num_classes=num_classes,
            quick_train_epochs=quick_train_epochs,
            quick_train_batches=quick_train_batches
        )
        
        # Run NSGA-II
        logger.info(f"Running NSGA-II (pop_size={pop_size}, n_gen={n_gen})...")
        res = run_nsga2_optimization(
            problem=problem,
            pop_size=pop_size,
            n_gen=n_gen,
            seed=42,
            verbose=True
        )
        
        # Analyze results
        logger.info("Analyzing Pareto front...")
        analysis = analyze_pareto_front(res, problem)
        
        # Save Pareto results
        pareto_path = str(self.results_dir / 'pareto_results.json')
        save_pareto_results(res, pareto_path)
        
        elapsed_time = time.time() - start_time
        
        # Save stage results
        self.pipeline_results['stages']['nsga2_optimization'] = {
            'status': 'completed',
            'elapsed_time': elapsed_time,
            'pop_size': pop_size,
            'n_gen': n_gen,
            'num_pareto_solutions': analysis['n_solutions'],
            'accuracy_range': analysis['accuracy'],
            'efficiency_range': analysis['efficiency'],
            'pareto_results_path': pareto_path,
            'analysis': analysis
        }
        
        logger.info(f"NSGA-II optimization completed in {elapsed_time:.2f}s")
        logger.info(f"Pareto solutions: {analysis['n_solutions']}")
        logger.info(f"Accuracy range: [{analysis['accuracy']['min']:.4f}, {analysis['accuracy']['max']:.4f}]")
        
        return res, analysis
    
    def stage_4_regnas_extraction(self,
                                   pareto_results_path: Optional[str] = None,
                                   n_clusters: int = 3,
                                   variance_threshold: float = 0.05,
                                   n_variations: int = 3) -> Tuple[dict, list]:
        """
        Stage 4: RegNAS regularity pattern extraction.
        
        Args:
            pareto_results_path: Path to Pareto results (uses default if None)
            n_clusters: Number of clusters for K-means
            variance_threshold: Variance threshold for common parameters
            n_variations: Number of regular architecture variations
            
        Returns:
            Tuple of (patterns, regular_architectures)
        """
        logger.info("\n" + "=" * 70)
        logger.info("STAGE 4: REGNAS PATTERN EXTRACTION")
        logger.info("=" * 70)
        
        start_time = time.time()
        
        # Load Pareto results
        if pareto_results_path is None:
            pareto_results_path = str(self.results_dir / 'pareto_results.json')
        
        if not os.path.exists(pareto_results_path):
            raise FileNotFoundError(f"Pareto results not found: {pareto_results_path}")
        
        logger.info(f"Loading Pareto results from {pareto_results_path}...")
        results = load_pareto_results(pareto_results_path)
        
        pareto_solutions = np.array(results['pareto_solutions'])
        pareto_front = np.array(results['pareto_front'])
        
        logger.info(f"Loaded {len(pareto_solutions)} Pareto solutions")
        
        # Initialize extractor
        logger.info("Initializing RegNAS extractor...")
        extractor = RegNASExtractor(pareto_solutions, pareto_front)
        
        # Extract patterns
        logger.info(f"Extracting patterns (n_clusters={n_clusters}, variance_threshold={variance_threshold})...")
        patterns = extractor.extract_patterns(
            n_clusters=n_clusters,
            variance_threshold=variance_threshold
        )
        
        # Generate regular architectures
        logger.info(f"Generating regular architectures (n_variations={n_variations})...")
        regular_configs = extractor.generate_regular_architectures(patterns, n_variations=n_variations)
        
        # Save patterns
        patterns_path = str(self.results_dir / 'regnas_patterns.json')
        extractor.save_patterns(patterns, patterns_path)
        
        elapsed_time = time.time() - start_time
        
        # Save stage results
        self.pipeline_results['stages']['regnas_extraction'] = {
            'status': 'completed',
            'elapsed_time': elapsed_time,
            'n_clusters': n_clusters,
            'variance_threshold': variance_threshold,
            'common_parameters': patterns['common_parameters'],
            'num_regular_architectures': len(regular_configs),
            'regular_architectures': [cfg.to_dict() for cfg in regular_configs],
            'patterns_path': patterns_path
        }
        
        logger.info(f"RegNAS extraction completed in {elapsed_time:.2f}s")
        logger.info(f"Common parameters: {list(patterns['common_parameters'].keys())}")
        logger.info(f"Generated {len(regular_configs)} regular architectures")
        
        return patterns, regular_configs
    
    def stage_5_final_training(self,
                               train_loader: DataLoader,
                               val_loader: DataLoader,
                               num_classes: int,
                               regular_configs: list,
                               epochs: int = 10) -> Dict[str, Any]:
        """
        Stage 5: Final model training (baseline, optimized, regular).
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_classes: Number of classes
            regular_configs: List of regular architecture configs
            epochs: Number of training epochs
            
        Returns:
            Dictionary with training results for all models
        """
        logger.info("\n" + "=" * 70)
        logger.info("STAGE 5: FINAL MODEL TRAINING")
        logger.info("=" * 70)
        
        training_results = {}
        
        # Train regular architecture (from RegNAS)
        if regular_configs:
            logger.info("\nTraining RegNAS regular architecture...")
            start_time = time.time()
            
            regular_config = regular_configs[0]  # Use first regular architecture
            detector = create_event_detector(
                config=regular_config,
                num_classes=num_classes,
                device=str(self.device)
            )
            
            save_path = str(self.models_dir / 'regular_event_detector.pt')
            history = detector.train(
                train_loader=train_loader,
                val_loader=val_loader,
                epochs=epochs,
                learning_rate=2e-5,
                save_path=save_path
            )
            
            val_metrics = detector.evaluate(val_loader)
            elapsed_time = time.time() - start_time
            
            training_results['regular'] = {
                'config': regular_config.to_dict(),
                'metrics': {k: float(v) for k, v in val_metrics.items()},
                'training_history': {
                    'train_loss': [float(x) for x in history.get('train_loss', [])],
                    'val_accuracy': [float(x) for x in history.get('val_accuracy', [])]
                },
                'model_path': save_path,
                'elapsed_time': elapsed_time
            }
            
            logger.info(f"Regular architecture training completed in {elapsed_time:.2f}s")
            logger.info(f"Validation Accuracy: {val_metrics.get('accuracy', 0):.4f}")
        
        # Train best Pareto solution (if available)
        pareto_path = self.results_dir / 'pareto_results.json'
        if pareto_path.exists():
            logger.info("\nTraining best Pareto solution...")
            start_time = time.time()
            
            results = load_pareto_results(str(pareto_path))
            pareto_solutions = np.array(results['pareto_solutions'])
            pareto_front = np.array(results['pareto_front'])
            
            # Find best accuracy solution
            accuracies = -pareto_front[:, 0]  # Negate back
            best_idx = np.argmax(accuracies)
            best_solution = pareto_solutions[best_idx]
            
            # Decode to config
            problem = ArchitectureProblem(
                train_loader=train_loader,
                val_loader=val_loader,
                device=str(self.device),
                num_classes=num_classes
            )
            best_config = problem._decode(best_solution)
            
            detector = create_event_detector(
                config=best_config,
                num_classes=num_classes,
                device=str(self.device)
            )
            
            save_path = str(self.models_dir / 'optimized_event_detector.pt')
            history = detector.train(
                train_loader=train_loader,
                val_loader=val_loader,
                epochs=epochs,
                learning_rate=2e-5,
                save_path=save_path
            )
            
            val_metrics = detector.evaluate(val_loader)
            elapsed_time = time.time() - start_time
            
            training_results['optimized'] = {
                'config': best_config.to_dict(),
                'metrics': {k: float(v) for k, v in val_metrics.items()},
                'training_history': {
                    'train_loss': [float(x) for x in history.get('train_loss', [])],
                    'val_accuracy': [float(x) for x in history.get('val_accuracy', [])]
                },
                'model_path': save_path,
                'elapsed_time': elapsed_time
            }
            
            logger.info(f"Optimized architecture training completed in {elapsed_time:.2f}s")
            logger.info(f"Validation Accuracy: {val_metrics.get('accuracy', 0):.4f}")
        
        # Save training results
        self.pipeline_results['stages']['final_training'] = {
            'status': 'completed',
            'epochs': epochs,
            'models': training_results
        }
        
        return training_results
    
    def stage_6_evaluation(self,
                          train_loader: DataLoader,
                          val_loader: DataLoader,
                          num_classes: int) -> Dict[str, Any]:
        """
        Stage 6: Comprehensive evaluation of all models.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_classes: Number of classes
            
        Returns:
            Dictionary with evaluation results
        """
        logger.info("\n" + "=" * 70)
        logger.info("STAGE 6: COMPREHENSIVE EVALUATION")
        logger.info("=" * 70)
        
        evaluation_results = {}
        
        # Evaluate baseline
        baseline_path = self.models_dir / 'baseline_model.pt'
        if baseline_path.exists():
            logger.info("Evaluating baseline model...")
            detector = create_event_detector(
                num_classes=num_classes,
                device=str(self.device),
                checkpoint_path=str(baseline_path)
            )
            metrics = detector.evaluate(val_loader)
            evaluation_results['baseline'] = {k: float(v) for k, v in metrics.items()}
        
        # Evaluate regular architecture
        regular_path = self.models_dir / 'regular_event_detector.pt'
        if regular_path.exists():
            logger.info("Evaluating regular architecture model...")
            detector = create_event_detector(
                num_classes=num_classes,
                device=str(self.device),
                checkpoint_path=str(regular_path)
            )
            metrics = detector.evaluate(val_loader)
            evaluation_results['regular'] = {k: float(v) for k, v in metrics.items()}
        
        # Evaluate optimized architecture
        optimized_path = self.models_dir / 'optimized_event_detector.pt'
        if optimized_path.exists():
            logger.info("Evaluating optimized architecture model...")
            detector = create_event_detector(
                num_classes=num_classes,
                device=str(self.device),
                checkpoint_path=str(optimized_path)
            )
            metrics = detector.evaluate(val_loader)
            evaluation_results['optimized'] = {k: float(v) for k, v in metrics.items()}
        
        # Save evaluation results
        self.pipeline_results['stages']['evaluation'] = {
            'status': 'completed',
            'results': evaluation_results
        }
        
        # Print comparison
        logger.info("\nModel Comparison:")
        for model_name, metrics in evaluation_results.items():
            logger.info(f"  {model_name}: Accuracy={metrics.get('accuracy', 0):.4f}, "
                       f"F1={metrics.get('f1', 0):.4f}")
        
        return evaluation_results
    
    def generate_summary_report(self) -> str:
        """Generate a text summary report of the pipeline execution."""
        report = []
        report.append("=" * 70)
        report.append("PIPELINE EXECUTION SUMMARY")
        report.append("=" * 70)
        report.append(f"Timestamp: {self.pipeline_results['timestamp']}")
        report.append(f"Device: {self.pipeline_results['device']}")
        report.append("")
        
        for stage_name, stage_data in self.pipeline_results['stages'].items():
            report.append(f"Stage: {stage_name.upper().replace('_', ' ')}")
            report.append(f"  Status: {stage_data.get('status', 'unknown')}")
            if 'elapsed_time' in stage_data:
                report.append(f"  Time: {stage_data['elapsed_time']:.2f}s")
            
            # Add stage-specific info
            if stage_name == 'baseline_training':
                if 'final_metrics' in stage_data:
                    metrics = stage_data['final_metrics']
                    report.append(f"  Validation Accuracy: {metrics.get('val_accuracy', 0):.4f}")
            
            elif stage_name == 'nsga2_optimization':
                if 'num_pareto_solutions' in stage_data:
                    report.append(f"  Pareto Solutions: {stage_data['num_pareto_solutions']}")
                    if 'accuracy_range' in stage_data:
                        acc_range = stage_data['accuracy_range']
                        report.append(f"  Accuracy Range: [{acc_range['min']:.4f}, {acc_range['max']:.4f}]")
            
            elif stage_name == 'regnas_extraction':
                if 'common_parameters' in stage_data:
                    report.append(f"  Common Parameters: {list(stage_data['common_parameters'].keys())}")
            
            elif stage_name == 'evaluation':
                if 'results' in stage_data:
                    report.append("  Model Performance:")
                    for model_name, metrics in stage_data['results'].items():
                        report.append(f"    {model_name}: Acc={metrics.get('accuracy', 0):.4f}, "
                                    f"F1={metrics.get('f1', 0):.4f}")
            
            report.append("")
        
        report.append("=" * 70)
        
        return "\n".join(report)
    
    def run_full_pipeline(self,
                         skip_baseline: bool = False,
                         skip_nsga2: bool = False,
                         skip_regnas: bool = False,
                         skip_training: bool = False,
                         nsga2_pop_size: int = 30,
                         nsga2_n_gen: int = 50,
                         training_epochs: int = 10):
        """
        Run the complete pipeline.
        
        Args:
            skip_baseline: Skip baseline training
            skip_nsga2: Skip NSGA-II optimization
            skip_regnas: Skip RegNAS extraction
            skip_training: Skip final model training
            nsga2_pop_size: NSGA-II population size
            nsga2_n_gen: NSGA-II number of generations
            training_epochs: Number of epochs for final training
        """
        logger.info("\n" + "=" * 70)
        logger.info("STARTING FULL PIPELINE EXECUTION")
        logger.info("=" * 70)
        
        pipeline_start_time = time.time()
        
        try:
            # Stage 1: Data Preparation
            texts, labels, label_mapping, train_loader, val_loader = self.stage_1_data_preparation()
            num_classes = label_mapping['num_classes']
            
            # Stage 2: Baseline Training
            if not skip_baseline:
                self.stage_2_baseline_training(train_loader, val_loader, num_classes, epochs=training_epochs)
            else:
                logger.info("Skipping baseline training")
                self.pipeline_results['stages']['baseline_training'] = {'status': 'skipped'}
            
            # Stage 3: NSGA-II Optimization
            if not skip_nsga2:
                res, analysis = self.stage_3_nsga2_optimization(
                    train_loader, val_loader, num_classes,
                    pop_size=nsga2_pop_size,
                    n_gen=nsga2_n_gen
                )
            else:
                logger.info("Skipping NSGA-II optimization")
                self.pipeline_results['stages']['nsga2_optimization'] = {'status': 'skipped'}
            
            # Stage 4: RegNAS Extraction
            regular_configs = []
            if not skip_regnas:
                patterns, regular_configs = self.stage_4_regnas_extraction()
            else:
                logger.info("Skipping RegNAS extraction")
                self.pipeline_results['stages']['regnas_extraction'] = {'status': 'skipped'}
            
            # Stage 5: Final Training
            if not skip_training:
                self.stage_5_final_training(
                    train_loader, val_loader, num_classes,
                    regular_configs, epochs=training_epochs
                )
            else:
                logger.info("Skipping final training")
                self.pipeline_results['stages']['final_training'] = {'status': 'skipped'}
            
            # Stage 6: Evaluation
            self.stage_6_evaluation(train_loader, val_loader, num_classes)
            
            # Calculate total time
            total_time = time.time() - pipeline_start_time
            self.pipeline_results['total_time'] = total_time
            
            # Save all results
            self.save_results()
            
            # Generate and save summary report
            summary = self.generate_summary_report()
            summary_path = self.results_dir / 'pipeline_summary.txt'
            with open(summary_path, 'w') as f:
                f.write(summary)
            
            logger.info("\n" + "=" * 70)
            logger.info("PIPELINE COMPLETED SUCCESSFULLY")
            logger.info("=" * 70)
            logger.info(f"Total execution time: {total_time:.2f}s ({total_time/60:.2f} minutes)")
            logger.info(f"Results saved to: {self.results_dir}")
            logger.info(f"Summary report: {summary_path}")
            logger.info("\n" + summary)
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)
            self.pipeline_results['status'] = 'failed'
            self.pipeline_results['error'] = str(e)
            self.save_results()
            raise


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Run complete pipeline for NSGA-II Neural Architecture Search"
    )
    parser.add_argument(
        '--skip-baseline',
        action='store_true',
        help='Skip baseline model training'
    )
    parser.add_argument(
        '--skip-nsga2',
        action='store_true',
        help='Skip NSGA-II optimization'
    )
    parser.add_argument(
        '--skip-regnas',
        action='store_true',
        help='Skip RegNAS pattern extraction'
    )
    parser.add_argument(
        '--skip-training',
        action='store_true',
        help='Skip final model training'
    )
    parser.add_argument(
        '--nsga2-pop-size',
        type=int,
        default=30,
        help='NSGA-II population size (default: 30)'
    )
    parser.add_argument(
        '--nsga2-n-gen',
        type=int,
        default=50,
        help='NSGA-II number of generations (default: 50)'
    )
    parser.add_argument(
        '--training-epochs',
        type=int,
        default=10,
        help='Number of epochs for final training (default: 10)'
    )
    parser.add_argument(
        '--results-dir',
        type=str,
        default='results',
        help='Directory to save results (default: results)'
    )
    parser.add_argument(
        '--models-dir',
        type=str,
        default='models/trained',
        help='Directory to save models (default: models/trained)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (cuda/cpu, auto-detected if not specified)'
    )
    
    args = parser.parse_args()
    
    # Create pipeline runner
    runner = PipelineRunner(
        results_dir=args.results_dir,
        models_dir=args.models_dir,
        device=args.device
    )
    
    # Run pipeline
    runner.run_full_pipeline(
        skip_baseline=args.skip_baseline,
        skip_nsga2=args.skip_nsga2,
        skip_regnas=args.skip_regnas,
        skip_training=args.skip_training,
        nsga2_pop_size=args.nsga2_pop_size,
        nsga2_n_gen=args.nsga2_n_gen,
        training_epochs=args.training_epochs
    )


if __name__ == "__main__":
    main()

