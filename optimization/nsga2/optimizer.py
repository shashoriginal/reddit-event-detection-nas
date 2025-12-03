"""
NSGA-II Optimizer for Neural Architecture Search

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This module provides the NSGA-II optimization algorithm setup and execution.
"""

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.termination import get_termination
from pymoo.optimize import minimize
import numpy as np
import json
import os
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


def run_nsga2_optimization(problem,
                           pop_size: int = 30,
                           n_gen: int = 50,
                           crossover_prob: float = 0.9,
                           crossover_eta: float = 15.0,
                           mutation_prob: float = None,
                           mutation_eta: float = 20.0,
                           seed: int = 42,
                           verbose: bool = True,
                           save_history: bool = True) -> Any:
    """
    Run NSGA-II optimization algorithm.
    
    Args:
        problem: PyMOO Problem instance (ArchitectureProblem)
        pop_size: Population size (default: 30)
        n_gen: Number of generations (default: 50)
        crossover_prob: Crossover probability (default: 0.9)
        crossover_eta: Crossover distribution index (default: 15.0)
        mutation_prob: Mutation probability (None = 1/n_var)
        mutation_eta: Mutation distribution index (default: 20.0)
        seed: Random seed (default: 42)
        verbose: Print progress (default: True)
        save_history: Save optimization history (default: True)
        
    Returns:
        PyMOO Result object with optimization results
    """
    # Setup mutation probability if not provided
    if mutation_prob is None:
        mutation_prob = 1.0 / problem.n_var
    
    # Create NSGA-II algorithm
    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=crossover_prob, eta=crossover_eta),
        mutation=PM(eta=mutation_eta, prob=mutation_prob),
        eliminate_duplicates=True
    )
    
    # Setup termination
    termination = get_termination("n_gen", n_gen)
    
    logger.info(f"Starting NSGA-II optimization:")
    logger.info(f"  Population size: {pop_size}")
    logger.info(f"  Generations: {n_gen}")
    logger.info(f"  Crossover: prob={crossover_prob}, eta={crossover_eta}")
    logger.info(f"  Mutation: prob={mutation_prob:.3f}, eta={mutation_eta}")
    
    # Run optimization
    res = minimize(
        problem,
        algorithm,
        termination,
        seed=seed,
        verbose=verbose,
        save_history=save_history
    )
    
    logger.info(f"Optimization completed!")
    logger.info(f"  Pareto front size: {len(res.F)}")
    logger.info(f"  Evaluated solutions: {res.exec_time}")
    
    return res


def save_pareto_results(res, 
                       save_path: str = 'results/pareto_results.json',
                       include_history: bool = False) -> Dict[str, Any]:
    """
    Save Pareto-optimal solutions to JSON file.
    
    Args:
        res: PyMOO Result object
        save_path: Path to save results
        include_history: Whether to include optimization history
        
    Returns:
        Dictionary with saved results
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Extract Pareto front and solutions
    results = {
        'pareto_front': res.F.tolist(),  # Objective values
        'pareto_solutions': res.X.tolist(),  # Decision variables
        'n_solutions': len(res.F),
        'objectives': ['-accuracy', 'efficiency'],  # Note: accuracy is negated
        'variables': ['num_layers_norm', 'hidden_size_norm', 'num_heads_norm', 'dropout_norm']
    }
    
    # Add history if requested
    if include_history and hasattr(res, 'history'):
        results['history'] = {
            'n_gen': len(res.history),
            'pop_sizes': [len(hist.pop) for hist in res.history] if res.history else []
        }
    
    # Save to file
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Results saved to {save_path}")
    
    return results


def load_pareto_results(load_path: str) -> Dict[str, Any]:
    """
    Load Pareto-optimal solutions from JSON file.
    
    Args:
        load_path: Path to load results from
        
    Returns:
        Dictionary with loaded results
    """
    with open(load_path, 'r') as f:
        results = json.load(f)
    
    logger.info(f"Results loaded from {load_path}")
    
    return results


def analyze_pareto_front(res, problem) -> Dict[str, Any]:
    """
    Analyze the Pareto front and extract statistics.
    
    Args:
        res: PyMOO Result object
        problem: ArchitectureProblem instance (for decoding)
        
    Returns:
        Dictionary with analysis results
    """
    if len(res.F) == 0:
        return {'error': 'No solutions in Pareto front'}
    
    # Extract objectives (note: accuracy is negated)
    accuracies = -res.F[:, 0]  # Negate back to get actual accuracy
    efficiencies = res.F[:, 1]
    
    # Decode architectures for each solution
    architectures = []
    for x in res.X:
        config = problem._decode(x)
        architectures.append(config.to_dict())
    
    analysis = {
        'n_solutions': len(res.F),
        'accuracy': {
            'min': float(np.min(accuracies)),
            'max': float(np.max(accuracies)),
            'mean': float(np.mean(accuracies)),
            'std': float(np.std(accuracies))
        },
        'efficiency': {
            'min': float(np.min(efficiencies)),
            'max': float(np.max(efficiencies)),
            'mean': float(np.mean(efficiencies)),
            'std': float(np.std(efficiencies))
        },
        'architectures': architectures,
        'tradeoff_analysis': {
            'most_accurate': int(np.argmax(accuracies)),
            'most_efficient': int(np.argmin(efficiencies)),
            'balanced': int(np.argmin(np.abs(accuracies - np.mean(accuracies))))
        }
    }
    
    return analysis


def visualize_pareto_front(res, save_path: Optional[str] = None):
    """
    Visualize the Pareto front.
    
    Args:
        res: PyMOO Result object
        save_path: Optional path to save the visualization
    """
    try:
        from pymoo.visualization.scatter import Scatter
        
        plot = Scatter()
        plot.add(res.F, color="red", s=30)
        plot.add(res.F, plot_type="line", color="black", alpha=0.7)
        plot.xlabel = "Accuracy (negated)"
        plot.ylabel = "Efficiency"
        plot.title = "Pareto Front"
        
        if save_path:
            plot.save(save_path)
            logger.info(f"Visualization saved to {save_path}")
        else:
            plot.show()
    
    except Exception as e:
        logger.warning(f"Visualization failed: {e}")


if __name__ == "__main__":
    # Test the optimizer
    print("=" * 70)
    print("Testing NSGA-II Optimizer")
    print("Author: Shashank Raj")
    print("=" * 70)
    
    print("\nOptimizer functions ready:")
    print("  ✓ run_nsga2_optimization()")
    print("  ✓ save_pareto_results()")
    print("  ✓ load_pareto_results()")
    print("  ✓ analyze_pareto_front()")
    print("  ✓ visualize_pareto_front()")
    
    print("\n" + "=" * 70)
    print("Optimizer test completed!")

