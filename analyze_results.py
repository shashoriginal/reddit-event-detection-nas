"""
Results Analysis Script

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This script analyzes the results from the full pipeline execution.
"""

import json
import os
import argparse
from pathlib import Path
import numpy as np
from typing import Dict, Any

# Optional matplotlib import
try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not available. Plots will be skipped.")


def load_pipeline_results(results_dir: str = 'results') -> Dict[str, Any]:
    """Load pipeline results from JSON."""
    results_path = Path(results_dir) / 'pipeline_results.json'
    
    if not results_path.exists():
        raise FileNotFoundError(f"Pipeline results not found: {results_path}")
    
    with open(results_path, 'r') as f:
        return json.load(f)


def analyze_baseline(results: Dict[str, Any]) -> None:
    """Analyze baseline training results."""
    baseline = results['stages'].get('baseline_training', {})
    
    if baseline.get('status') != 'completed':
        print("Baseline training not completed or skipped.")
        return
    
    print("\n" + "=" * 70)
    print("BASELINE MODEL ANALYSIS")
    print("=" * 70)
    
    metrics = baseline.get('final_metrics', {})
    print(f"\nValidation Accuracy: {metrics.get('val_accuracy', 0):.4f}")
    print(f"Train Accuracy: {metrics.get('train_accuracy', 0):.4f}")
    
    val_metrics = metrics.get('val_metrics', {})
    print(f"\nValidation Metrics:")
    for metric, value in val_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Plot training history
    if not MATPLOTLIB_AVAILABLE:
        print("Skipping plots (matplotlib not available)")
        return
    
    history = baseline.get('training_history', {})
    if history:
        epochs = range(1, len(history['train_loss']) + 1)
        
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(epochs, history['train_loss'], label='Train Loss')
        plt.plot(epochs, history['val_loss'], label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Baseline Training Loss')
        plt.legend()
        plt.grid(True)
        
        plt.subplot(1, 2, 2)
        plt.plot(epochs, history['train_accuracy'], label='Train Accuracy')
        plt.plot(epochs, history['val_accuracy'], label='Val Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('Baseline Training Accuracy')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('results/baseline_training_curves.png', dpi=150)
        print("\nTraining curves saved to: results/baseline_training_curves.png")


def analyze_nsga2(results: Dict[str, Any]) -> None:
    """Analyze NSGA-II optimization results."""
    nsga2 = results['stages'].get('nsga2_optimization', {})
    
    if nsga2.get('status') != 'completed':
        print("NSGA-II optimization not completed or skipped.")
        return
    
    print("\n" + "=" * 70)
    print("NSGA-II OPTIMIZATION ANALYSIS")
    print("=" * 70)
    
    print(f"\nPareto Solutions: {nsga2.get('num_pareto_solutions', 0)}")
    
    acc_range = nsga2.get('accuracy_range', {})
    eff_range = nsga2.get('efficiency_range', {})
    
    print(f"\nAccuracy Range: [{acc_range.get('min', 0):.4f}, {acc_range.get('max', 0):.4f}]")
    print(f"  Mean: {acc_range.get('mean', 0):.4f}, Std: {acc_range.get('std', 0):.4f}")
    
    print(f"\nEfficiency Range: [{eff_range.get('min', 0):.4f}, {eff_range.get('max', 0):.4f}]")
    print(f"  Mean: {eff_range.get('mean', 0):.4f}, Std: {eff_range.get('std', 0):.4f}")
    
    if not MATPLOTLIB_AVAILABLE:
        print("Skipping plots (matplotlib not available)")
        return
    
    # Load Pareto results for visualization
    pareto_path = nsga2.get('pareto_results_path')
    if pareto_path and os.path.exists(pareto_path):
        with open(pareto_path, 'r') as f:
            pareto_data = json.load(f)
        
        pareto_front = np.array(pareto_data['pareto_front'])
        accuracies = -pareto_front[:, 0]  # Negate back
        efficiencies = pareto_front[:, 1]
        
        plt.figure(figsize=(10, 6))
        plt.scatter(efficiencies, accuracies, alpha=0.6, s=50)
        plt.xlabel('Efficiency (lower is better)')
        plt.ylabel('Accuracy (higher is better)')
        plt.title('NSGA-II Pareto Front')
        plt.grid(True, alpha=0.3)
        
        # Annotate best solutions
        best_acc_idx = np.argmax(accuracies)
        best_eff_idx = np.argmin(efficiencies)
        
        plt.scatter(efficiencies[best_acc_idx], accuracies[best_acc_idx], 
                   color='red', s=100, marker='*', label='Best Accuracy')
        plt.scatter(efficiencies[best_eff_idx], accuracies[best_eff_idx], 
                   color='green', s=100, marker='*', label='Best Efficiency')
        
        plt.legend()
        plt.tight_layout()
        plt.savefig('results/pareto_front.png', dpi=150)
        print("\nPareto front plot saved to: results/pareto_front.png")


def analyze_regnas(results: Dict[str, Any]) -> None:
    """Analyze RegNAS pattern extraction results."""
    regnas = results['stages'].get('regnas_extraction', {})
    
    if regnas.get('status') != 'completed':
        print("RegNAS extraction not completed or skipped.")
        return
    
    print("\n" + "=" * 70)
    print("REGNAS PATTERN ANALYSIS")
    print("=" * 70)
    
    common_params = regnas.get('common_parameters', {})
    print(f"\nCommon Parameters ({len(common_params)}):")
    for param, value in common_params.items():
        if isinstance(value, float):
            print(f"  {param}: {value:.4f}")
        else:
            print(f"  {param}: {value}")
    
    regular_archs = regnas.get('regular_architectures', [])
    print(f"\nRegular Architectures Generated: {len(regular_archs)}")
    for i, arch in enumerate(regular_archs, 1):
        print(f"\n  Architecture {i}:")
        for key, value in arch.items():
            print(f"    {key}: {value}")


def analyze_final_training(results: Dict[str, Any]) -> None:
    """Analyze final model training results."""
    training = results['stages'].get('final_training', {})
    
    if training.get('status') != 'completed':
        print("Final training not completed or skipped.")
        return
    
    print("\n" + "=" * 70)
    print("FINAL MODEL TRAINING ANALYSIS")
    print("=" * 70)
    
    models = training.get('models', {})
    
    for model_name, model_data in models.items():
        print(f"\n{model_name.upper()} Model:")
        config = model_data.get('config', {})
        metrics = model_data.get('metrics', {})
        
        print(f"  Architecture Config:")
        for key, value in config.items():
            print(f"    {key}: {value}")
        
        print(f"  Performance Metrics:")
        for metric, value in metrics.items():
            print(f"    {metric}: {value:.4f}")
        
        print(f"  Training Time: {model_data.get('elapsed_time', 0):.2f}s")


def analyze_evaluation(results: Dict[str, Any]) -> None:
    """Analyze final evaluation results."""
    evaluation = results['stages'].get('evaluation', {})
    
    if evaluation.get('status') != 'completed':
        print("Evaluation not completed.")
        return
    
    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    
    eval_results = evaluation.get('results', {})
    
    if not eval_results:
        print("No evaluation results available.")
        return
    
    # Create comparison table
    print("\nModel Performance Comparison:")
    print(f"{'Model':<20} {'Accuracy':<12} {'F1-Score':<12} {'Precision':<12} {'Recall':<12}")
    print("-" * 70)
    
    for model_name, metrics in eval_results.items():
        acc = metrics.get('accuracy', 0)
        f1 = metrics.get('f1', 0)
        prec = metrics.get('precision', 0)
        rec = metrics.get('recall', 0)
        
        print(f"{model_name:<20} {acc:<12.4f} {f1:<12.4f} {prec:<12.4f} {rec:<12.4f}")
    
    # Create comparison plot
    if not MATPLOTLIB_AVAILABLE:
        print("Skipping plots (matplotlib not available)")
        return
    
    if len(eval_results) > 1:
        models = list(eval_results.keys())
        accuracies = [eval_results[m].get('accuracy', 0) for m in models]
        f1_scores = [eval_results[m].get('f1', 0) for m in models]
        
        x = np.arange(len(models))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', alpha=0.8)
        bars2 = ax.bar(x + width/2, f1_scores, width, label='F1-Score', alpha=0.8)
        
        ax.set_xlabel('Model')
        ax.set_ylabel('Score')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.legend()
        ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig('results/model_comparison.png', dpi=150)
        print("\nComparison plot saved to: results/model_comparison.png")


def generate_summary_report(results: Dict[str, Any], output_path: str = 'results/analysis_summary.txt'):
    """Generate a comprehensive analysis summary."""
    with open(output_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("PIPELINE RESULTS ANALYSIS SUMMARY\n")
        f.write("=" * 70 + "\n\n")
        
        f.write(f"Timestamp: {results.get('timestamp', 'N/A')}\n")
        f.write(f"Device: {results.get('device', 'N/A')}\n")
        f.write(f"Total Time: {results.get('total_time', 0):.2f}s\n\n")
        
        # Stage summaries
        for stage_name, stage_data in results.get('stages', {}).items():
            f.write(f"\n{stage_name.upper().replace('_', ' ')}:\n")
            f.write(f"  Status: {stage_data.get('status', 'unknown')}\n")
            
            if stage_name == 'evaluation' and 'results' in stage_data:
                f.write("  Model Performance:\n")
                for model_name, metrics in stage_data['results'].items():
                    f.write(f"    {model_name}:\n")
                    for metric, value in metrics.items():
                        f.write(f"      {metric}: {value:.4f}\n")
    
    print(f"\nAnalysis summary saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze pipeline results")
    parser.add_argument(
        '--results-dir',
        type=str,
        default='results',
        help='Directory containing pipeline results (default: results)'
    )
    parser.add_argument(
        '--skip-plots',
        action='store_true',
        help='Skip generating plots'
    )
    
    args = parser.parse_args()
    
    # Load results
    print("Loading pipeline results...")
    results = load_pipeline_results(args.results_dir)
    
    # Run analyses
    analyze_baseline(results)
    analyze_nsga2(results)
    analyze_regnas(results)
    analyze_final_training(results)
    analyze_evaluation(results)
    
    # Generate summary
    generate_summary_report(results, os.path.join(args.results_dir, 'analysis_summary.txt'))
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

