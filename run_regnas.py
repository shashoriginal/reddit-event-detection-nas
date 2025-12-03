"""
Main script to run RegNAS Regularity Extraction

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This script loads Pareto-optimal solutions from NSGA-II optimization
and extracts regularity patterns using the RegNAS approach.
"""

import sys
import os
import site
import numpy as np
import logging
import argparse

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
# This prevents local pymoo directory from being used when our modules import them
try:
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.rnd import FloatRandomSampling
    from pymoo.termination import get_termination
    from pymoo.optimize import minimize
except ImportError as e:
    # If this fails, it's a real PyMOO installation issue
    raise ImportError(f"Failed to import PyMOO modules: {e}")

# Verify it's from site-packages, not local directory
if hasattr(pymoo, '__file__'):
    pymoo_file = pymoo.__file__
    if pymoo_file and local_pymoo_dir in pymoo_file:
        # Wrong pymoo loaded - this shouldn't happen now, but handle it
        raise ImportError(f"PyMOO was incorrectly loaded from local directory: {pymoo_file}")

# Now add project root back (after all pymoo modules are imported)
if project_root_in_path and project_root not in sys.path:
    sys.path.insert(0, project_root)
elif not project_root_in_path and project_root not in sys.path:
    sys.path.insert(0, project_root)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main function to run RegNAS extraction"""
    
    parser = argparse.ArgumentParser(
        description="Extract regularity patterns from Pareto-optimal solutions"
    )
    parser.add_argument(
        '--results_path',
        type=str,
        default='results/pareto_results.json',
        help='Path to Pareto results JSON file'
    )
    parser.add_argument(
        '--n_clusters',
        type=int,
        default=3,
        help='Number of clusters for K-means (default: 3)'
    )
    parser.add_argument(
        '--variance_threshold',
        type=float,
        default=0.05,
        help='Variance threshold for common parameters (default: 0.05)'
    )
    parser.add_argument(
        '--n_variations',
        type=int,
        default=3,
        help='Number of regular architecture variations to generate (default: 3)'
    )
    parser.add_argument(
        '--output_path',
        type=str,
        default='results/regnas_patterns.json',
        help='Path to save extracted patterns (default: results/regnas_patterns.json)'
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("RegNAS Regularity Extraction")
    print("=" * 70)
    print()
    
    # Check if results file exists
    if not os.path.exists(args.results_path):
        print(f"Error: Results file not found: {args.results_path}")
        print("Please run NSGA-II optimization first (run_nsga2.py)")
        return 1
    
    # Load Pareto results
    print(f"Loading Pareto results from: {args.results_path}")
    try:
        from optimization.nsga2.optimizer import load_pareto_results
        
        results = load_pareto_results(args.results_path)
        
        pareto_solutions = np.array(results['pareto_solutions'])
        pareto_front = np.array(results['pareto_front'])
        
        print(f"Loaded {len(pareto_solutions)} Pareto-optimal solutions")
        print(f"Objectives: {results.get('objectives', ['accuracy', 'efficiency'])}")
        print()
    except Exception as e:
        print(f"Error loading results: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # Initialize RegNAS Extractor
    print("Initializing RegNAS Extractor...")
    try:
        from optimization.regnas import RegNASExtractor
        
        extractor = RegNASExtractor(pareto_solutions, pareto_front)
        print("✓ Extractor initialized")
        print()
    except Exception as e:
        print(f"Error initializing extractor: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # Extract patterns
    print(f"Extracting patterns (n_clusters={args.n_clusters}, variance_threshold={args.variance_threshold})...")
    try:
        patterns = extractor.extract_patterns(
            n_clusters=args.n_clusters,
            variance_threshold=args.variance_threshold
        )
        
        print("✓ Patterns extracted")
        print()
    except Exception as e:
        print(f"Error extracting patterns: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # Display results
    print("=" * 70)
    print("Extraction Results")
    print("=" * 70)
    print()
    
    print(f"Total Pareto solutions: {patterns['n_solutions']}")
    print(f"Number of clusters: {patterns['n_clusters']}")
    print()
    
    # Common parameters
    common_params = patterns['common_parameters']
    print(f"Common Parameters ({len(common_params)}):")
    if common_params:
        for param, value in common_params.items():
            print(f"  • {param}: {value}")
    else:
        print("  None found (all parameters vary significantly)")
    print()
    
    # Cluster information
    print("Cluster Characteristics:")
    for cluster_name, cluster_info in patterns['clusters'].items():
        print(f"  {cluster_name}:")
        print(f"    Size: {cluster_info['size']} solutions")
        print(f"    Centroid: {[f'{x:.3f}' for x in cluster_info['centroid']]}")
    print()
    
    # Regularity patterns
    regularity = patterns['regularity_patterns']
    print("Regularity Patterns:")
    print("  Overall Parameter Statistics:")
    stats = regularity['parameter_statistics']
    for param in ['num_layers', 'hidden_size', 'num_attention_heads', 'dropout_rate']:
        mean = stats['overall_means'].get(param, 0)
        std = stats['overall_stds'].get(param, 0)
        param_range = stats['overall_ranges'].get(param, (0, 0))
        print(f"    {param}: mean={mean:.3f}, std={std:.3f}, range={param_range}")
    print()
    
    # Generate regular architectures
    print(f"Generating regular architectures (n_variations={args.n_variations})...")
    try:
        regular_configs = extractor.generate_regular_architectures(
            patterns,
            n_variations=args.n_variations
        )
        
        print(f"✓ Generated {len(regular_configs)} regular architectures")
        print()
        print("Regular Architectures:")
        for i, config in enumerate(regular_configs, 1):
            print(f"  {i}. {config}")
            print(f"     Valid: {config.validate()}")
        print()
    except Exception as e:
        print(f"Error generating regular architectures: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # Save patterns
    print(f"Saving patterns to: {args.output_path}")
    try:
        extractor.save_patterns(patterns, args.output_path)
        print("✓ Patterns saved")
        print()
    except Exception as e:
        print(f"Error saving patterns: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    print("=" * 70)
    print("RegNAS Extraction Complete!")
    print("=" * 70)
    print()
    print(f"Patterns saved to: {args.output_path}")
    print()
    print("Next steps:")
    print("  1. Review extracted patterns in the JSON file")
    print("  2. Use regular architectures for final model training")
    print("  3. Compare regular architectures with original Pareto solutions")
    print()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

