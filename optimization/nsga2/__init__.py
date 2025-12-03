"""
NSGA-II Optimization Package

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University
"""

from .problem import ArchitectureProblem
from .optimizer import (
    run_nsga2_optimization,
    save_pareto_results,
    load_pareto_results,
    analyze_pareto_front,
    visualize_pareto_front
)

__all__ = [
    'ArchitectureProblem',
    'run_nsga2_optimization',
    'save_pareto_results',
    'load_pareto_results',
    'analyze_pareto_front',
    'visualize_pareto_front'
]

__author__ = "Shashank Raj"

