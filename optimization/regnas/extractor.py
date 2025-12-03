"""
RegNAS (Regular Neural Architecture Search) Pattern Extraction Module

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This module implements regularity pattern extraction from Pareto-optimal solutions,
following the RegNAS principle to find common structures across architectures.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from typing import List, Dict, Any, Optional, Tuple
import json
import logging
import sys
import os

# Add project root to path for imports
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from models.architectures.config import ArchitectureConfig
from optimization.nsga2.problem import ArchitectureProblem

logger = logging.getLogger(__name__)


class RegNASExtractor:
    """
    Extract regularity patterns from Pareto-optimal solutions.
    
    Following the RegNAS principle from Guha and Deb (2023), this class:
    1. Clusters Pareto-optimal solutions
    2. Identifies common parameters across clusters
    3. Extracts regularity patterns
    4. Generates regular architectures based on extracted patterns
    """
    
    def __init__(self, pareto_solutions: np.ndarray, pareto_front: np.ndarray):
        """
        Initialize RegNAS extractor.
        
        Args:
            pareto_solutions: Array of normalized architecture parameters (n_solutions, n_vars)
            pareto_front: Array of objective values (n_solutions, n_objs)
        """
        self.pareto_solutions = np.array(pareto_solutions)
        self.pareto_front = np.array(pareto_front)
        
        if len(self.pareto_solutions) == 0:
            raise ValueError("Pareto solutions cannot be empty")
        
        if self.pareto_solutions.shape[1] != 4:
            raise ValueError(f"Expected 4 variables, got {self.pareto_solutions.shape[1]}")
        
        logger.info(f"RegNAS Extractor initialized with {len(self.pareto_solutions)} Pareto solutions")
    
    def extract_patterns(self, n_clusters: int = 3, variance_threshold: float = 0.05) -> Dict[str, Any]:
        """
        Extract common patterns from Pareto-optimal solutions.
        
        Args:
            n_clusters: Number of clusters for K-means
            variance_threshold: Threshold for identifying common parameters (low variance)
            
        Returns:
            Dictionary containing:
                - clusters: Cluster information
                - common_parameters: Parameters consistent across solutions
                - regularity_patterns: Extracted regularity patterns
        """
        logger.info(f"Extracting patterns from {len(self.pareto_solutions)} solutions")
        
        # 1. Cluster solutions
        clusters = self._cluster_solutions(self.pareto_solutions, n_clusters)
        
        # 2. Decode solutions to actual configurations
        decoded_configs = self._decode_all_solutions()
        
        # 3. Find common parameters
        common_params = self._find_common_parameters(decoded_configs, variance_threshold)
        
        # 4. Extract regularity
        regularity = self._extract_regularity(clusters, decoded_configs, common_params)
        
        patterns = {
            'clusters': clusters,
            'common_parameters': common_params,
            'regularity_patterns': regularity,
            'n_solutions': len(self.pareto_solutions),
            'n_clusters': n_clusters
        }
        
        logger.info(f"Pattern extraction complete: {len(common_params)} common parameters found")
        
        return patterns
    
    def _cluster_solutions(self, solutions: np.ndarray, n_clusters: int) -> Dict[str, Any]:
        """
        Cluster Pareto solutions using K-means.
        
        Args:
            solutions: Normalized solution vectors
            n_clusters: Number of clusters
            
        Returns:
            Dictionary with cluster information
        """
        if len(solutions) < n_clusters:
            n_clusters = len(solutions)
            logger.warning(f"Reducing clusters to {n_clusters} (fewer solutions than requested)")
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(solutions)
        
        clusters = {}
        for i in range(n_clusters):
            mask = labels == i
            cluster_solutions = solutions[mask]
            
            if len(cluster_solutions) > 0:
                clusters[f'cluster_{i}'] = {
                    'solutions': cluster_solutions.tolist(),
                    'centroid': kmeans.cluster_centers_[i].tolist(),
                    'size': int(np.sum(mask)),
                    'objective_values': self.pareto_front[mask].tolist()
                }
        
        logger.info(f"Clustered {len(solutions)} solutions into {len(clusters)} clusters")
        
        return clusters
    
    def _decode_all_solutions(self) -> List[ArchitectureConfig]:
        """
        Decode all normalized solutions to ArchitectureConfig instances.
        
        Returns:
            List of ArchitectureConfig objects
        """
        decoded_configs = []
        
        for solution in self.pareto_solutions:
            config = self._decode_solution(solution)
            decoded_configs.append(config)
        
        return decoded_configs
    
    def _decode_solution(self, x: np.ndarray) -> ArchitectureConfig:
        """
        Decode a single normalized solution to ArchitectureConfig.
        
        Uses the same decoding logic as ArchitectureProblem._decode()
        
        Args:
            x: Normalized variables [0, 1]^4
            
        Returns:
            ArchitectureConfig instance
        """
        # Decode to actual parameter ranges (same as ArchitectureProblem._decode)
        # num_layers: 4-12 layers
        num_layers = int(4 + x[0] * 8)
        
        # hidden_size: 512, 768, or 1024 (discrete choices)
        hidden_size_choices = [512, 768, 1024]
        hidden_size_idx = int(x[1] * len(hidden_size_choices))
        hidden_size_idx = min(hidden_size_idx, len(hidden_size_choices) - 1)
        hidden_size = hidden_size_choices[hidden_size_idx]
        
        # num_attention_heads: 8, 12, or 16 (discrete choices)
        num_heads_choices = [8, 12, 16]
        num_heads_idx = int(x[2] * len(num_heads_choices))
        num_heads_idx = min(num_heads_idx, len(num_heads_choices) - 1)
        num_heads = num_heads_choices[num_heads_idx]
        
        # dropout_rate: 0.1 to 0.3
        dropout_rate = 0.1 + x[3] * 0.2
        
        # Ensure hidden_size is divisible by num_attention_heads
        if hidden_size % num_heads != 0:
            # Adjust to nearest valid value
            valid_heads = [h for h in num_heads_choices if hidden_size % h == 0]
            if valid_heads:
                num_heads = min(valid_heads, key=lambda h: abs(h - num_heads))
            else:
                # Adjust hidden_size
                hidden_size = (hidden_size // num_heads) * num_heads
                if hidden_size == 0:
                    hidden_size = num_heads
        
        # Map hidden_size to model name
        if hidden_size == 768:
            model_name = 'bert-base-uncased'
        elif hidden_size == 1024:
            model_name = 'bert-large-uncased'
        else:
            model_name = 'distilbert-base-uncased'
        
        # Calculate intermediate_size (typically 4x hidden_size for BERT)
        intermediate_size = hidden_size * 4
        
        return ArchitectureConfig(
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            intermediate_size=intermediate_size,
            dropout_rate=dropout_rate,
            model_name=model_name
        )
    
    def _find_common_parameters(self, decoded_configs: List[ArchitectureConfig], 
                                variance_threshold: float) -> Dict[str, Any]:
        """
        Find parameters that are consistent across all solutions.
        
        Args:
            decoded_configs: List of decoded ArchitectureConfig objects
            variance_threshold: Maximum variance to consider parameter as "common"
            
        Returns:
            Dictionary of common parameters
        """
        # Extract parameter values
        num_layers = np.array([c.num_layers for c in decoded_configs])
        hidden_sizes = np.array([c.hidden_size for c in decoded_configs])
        num_heads = np.array([c.num_attention_heads for c in decoded_configs])
        dropouts = np.array([c.dropout_rate for c in decoded_configs])
        intermediate_sizes = np.array([c.intermediate_size for c in decoded_configs])
        
        # Normalize for variance calculation (each parameter to [0, 1])
        bounds = ArchitectureConfig().get_search_space_bounds()
        
        def normalize_param(value, param_name):
            bound = bounds[param_name]
            return (value - bound[0]) / (bound[1] - bound[0])
        
        num_layers_norm = np.array([normalize_param(v, 'num_layers') for v in num_layers])
        hidden_sizes_norm = np.array([normalize_param(v, 'hidden_size') for v in hidden_sizes])
        num_heads_norm = np.array([normalize_param(v, 'num_attention_heads') for v in num_heads])
        dropouts_norm = np.array([normalize_param(v, 'dropout_rate') for v in dropouts])
        
        # Calculate variances (using normalized values for fair comparison)
        variances = {
            'num_layers': np.var(num_layers_norm),
            'hidden_size': np.var(hidden_sizes_norm),
            'num_attention_heads': np.var(num_heads_norm),
            'dropout_rate': np.var(dropouts_norm)
        }
        
        # Calculate means (using actual values)
        means = {
            'num_layers': np.mean(num_layers),
            'hidden_size': np.mean(hidden_sizes),
            'num_attention_heads': np.mean(num_heads),
            'dropout_rate': np.mean(dropouts),
            'intermediate_size': np.mean(intermediate_sizes)
        }
        
        # Find common parameters (low variance)
        common_params = {}
        for param_name, variance in variances.items():
            if variance < variance_threshold:
                # Parameter is consistent across solutions
                mean_value = means[param_name]
                
                # For discrete parameters, use most common value
                if param_name in ['hidden_size', 'num_attention_heads']:
                    values = num_layers if param_name == 'num_layers' else \
                            (hidden_sizes if param_name == 'hidden_size' else num_heads)
                    most_common = int(np.round(np.median(values)))
                    common_params[param_name] = most_common
                elif param_name == 'num_layers':
                    common_params[param_name] = int(np.round(mean_value))
                else:
                    common_params[param_name] = float(mean_value)
        
        # Also include intermediate_size if it's consistent
        intermediate_variance = np.var([normalize_param(v, 'intermediate_size') for v in intermediate_sizes])
        if intermediate_variance < variance_threshold:
            common_params['intermediate_size'] = int(np.round(means['intermediate_size']))
        
        logger.info(f"Found {len(common_params)} common parameters: {list(common_params.keys())}")
        
        return common_params
    
    def _extract_regularity(self, clusters: Dict[str, Any], 
                           decoded_configs: List[ArchitectureConfig],
                           common_params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract regularity patterns from clusters.
        
        Args:
            clusters: Cluster information
            decoded_configs: All decoded configurations
            common_params: Common parameters found
            
        Returns:
            Dictionary with regularity patterns
        """
        regularity = {
            'consistent_parameters': common_params,
            'cluster_characteristics': {},
            'parameter_statistics': {}
        }
        
        # Analyze each cluster
        for cluster_name, cluster_data in clusters.items():
            cluster_indices = [i for i, sol in enumerate(self.pareto_solutions) 
                             if sol.tolist() in cluster_data['solutions']]
            
            if cluster_indices:
                cluster_configs = [decoded_configs[i] for i in cluster_indices]
                
                cluster_params = {
                    'num_layers': [c.num_layers for c in cluster_configs],
                    'hidden_size': [c.hidden_size for c in cluster_configs],
                    'num_attention_heads': [c.num_attention_heads for c in cluster_configs],
                    'dropout_rate': [c.dropout_rate for c in cluster_configs],
                    'intermediate_size': [c.intermediate_size for c in cluster_configs]
                }
                
                regularity['cluster_characteristics'][cluster_name] = {
                    'size': len(cluster_configs),
                    'param_means': {k: float(np.mean(v)) for k, v in cluster_params.items()},
                    'param_stds': {k: float(np.std(v)) for k, v in cluster_params.items()},
                    'param_ranges': {k: (float(np.min(v)), float(np.max(v))) for k, v in cluster_params.items()}
                }
        
        # Overall statistics
        all_params = {
            'num_layers': [c.num_layers for c in decoded_configs],
            'hidden_size': [c.hidden_size for c in decoded_configs],
            'num_attention_heads': [c.num_attention_heads for c in decoded_configs],
            'dropout_rate': [c.dropout_rate for c in decoded_configs],
            'intermediate_size': [c.intermediate_size for c in decoded_configs]
        }
        
        regularity['parameter_statistics'] = {
            'overall_means': {k: float(np.mean(v)) for k, v in all_params.items()},
            'overall_stds': {k: float(np.std(v)) for k, v in all_params.items()},
            'overall_ranges': {k: (float(np.min(v)), float(np.max(v))) for k, v in all_params.items()}
        }
        
        return regularity
    
    def generate_regular_architectures(self, patterns: Dict[str, Any], 
                                      n_variations: int = 3) -> List[ArchitectureConfig]:
        """
        Generate regular architectures from extracted patterns.
        
        Uses common parameters to create simplified, regular architectures
        that maintain performance while being easier to understand and manage.
        
        Args:
            patterns: Extracted patterns from extract_patterns()
            n_variations: Number of regular architecture variations to generate
            
        Returns:
            List of regular ArchitectureConfig objects
        """
        regular_configs = []
        common_params = patterns.get('common_parameters', {})
        
        if not common_params:
            logger.warning("No common parameters found, using median values from all solutions")
            decoded_configs = self._decode_all_solutions()
            
            # Use median values as fallback
            common_params = {
                'num_layers': int(np.median([c.num_layers for c in decoded_configs])),
                'hidden_size': int(np.median([c.hidden_size for c in decoded_configs])),
                'num_attention_heads': int(np.median([c.num_attention_heads for c in decoded_configs])),
                'dropout_rate': float(np.median([c.dropout_rate for c in decoded_configs])),
                'intermediate_size': int(np.median([c.intermediate_size for c in decoded_configs]))
            }
        
        # Generate base regular architecture with common parameters
        base_config = ArchitectureConfig(
            num_layers=common_params.get('num_layers', 6),
            hidden_size=common_params.get('hidden_size', 768),
            num_attention_heads=common_params.get('num_attention_heads', 12),
            intermediate_size=common_params.get('intermediate_size', 3072),
            dropout_rate=common_params.get('dropout_rate', 0.1),
            model_name='bert-base-uncased' if common_params.get('hidden_size', 768) == 768 else 'bert-large-uncased'
        )
        
        # Adjust model_name based on hidden_size
        if base_config.hidden_size == 1024:
            base_config.model_name = 'bert-large-uncased'
        elif base_config.hidden_size == 512:
            base_config.model_name = 'distilbert-base-uncased'
        
        regular_configs.append(base_config)
        
        # Generate variations if requested
        if n_variations > 1:
            # Create variations by slightly modifying non-common parameters
            for i in range(1, n_variations):
                variation = ArchitectureConfig(
                    num_layers=base_config.num_layers + (i - 1) * 2,
                    hidden_size=base_config.hidden_size,
                    num_attention_heads=base_config.num_attention_heads,
                    intermediate_size=base_config.intermediate_size,
                    dropout_rate=base_config.dropout_rate + (i - 1) * 0.05,
                    model_name=base_config.model_name
                )
                
                # Ensure validity
                if variation.validate():
                    regular_configs.append(variation)
        
        logger.info(f"Generated {len(regular_configs)} regular architectures")
        
        return regular_configs
    
    def save_patterns(self, patterns: Dict[str, Any], save_path: str):
        """
        Save extracted patterns to JSON file.
        
        Args:
            patterns: Patterns dictionary from extract_patterns()
            save_path: Path to save JSON file
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Convert numpy types to native Python types for JSON serialization
        def convert_to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.floating)):
                return obj.item()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            return obj
        
        serializable_patterns = convert_to_serializable(patterns)
        
        with open(save_path, 'w') as f:
            json.dump(serializable_patterns, f, indent=2)
        
        logger.info(f"Patterns saved to {save_path}")
    
    @classmethod
    def load_patterns(cls, load_path: str) -> Dict[str, Any]:
        """
        Load extracted patterns from JSON file.
        
        Args:
            load_path: Path to load JSON file from
            
        Returns:
            Patterns dictionary
        """
        with open(load_path, 'r') as f:
            patterns = json.load(f)
        
        logger.info(f"Patterns loaded from {load_path}")
        
        return patterns

