"""
Architecture Configuration Module

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This module defines the configuration class for neural architecture search space.
"""

from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any
import json
import logging

logger = logging.getLogger(__name__)


@dataclass
class ArchitectureConfig:
    """
    Configuration for neural architecture.
    
    This class defines the search space for neural architecture search (NAS).
    Each instance represents a different architecture configuration.
    
    Args:
        num_layers: Number of transformer layers (default: 6)
        hidden_size: Hidden dimension size (default: 768)
        num_attention_heads: Number of attention heads (default: 12)
        intermediate_size: Intermediate layer size in FFN (default: 3072)
        dropout_rate: Dropout probability (default: 0.1)
        model_name: Pre-trained model name (default: 'bert-base-uncased')
    """
    num_layers: int = 6
    hidden_size: int = 768
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    dropout_rate: float = 0.1
    model_name: str = 'bert-base-uncased'
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary.
        
        Returns:
            Dictionary representation of the configuration
        """
        return {
            'num_layers': self.num_layers,
            'hidden_size': self.hidden_size,
            'num_attention_heads': self.num_attention_heads,
            'intermediate_size': self.intermediate_size,
            'dropout_rate': self.dropout_rate,
            'model_name': self.model_name
        }
    
    def to_json(self) -> str:
        """
        Convert configuration to JSON string.
        
        Returns:
            JSON string representation
        """
        return json.dumps(self.to_dict(), indent=2)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ArchitectureConfig':
        """
        Create ArchitectureConfig from dictionary.
        
        Args:
            config_dict: Dictionary with configuration parameters
            
        Returns:
            ArchitectureConfig instance
        """
        # Extract only valid fields
        valid_fields = {
            'num_layers', 'hidden_size', 'num_attention_heads',
            'intermediate_size', 'dropout_rate', 'model_name'
        }
        filtered_dict = {k: v for k, v in config_dict.items() if k in valid_fields}
        return cls(**filtered_dict)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'ArchitectureConfig':
        """
        Create ArchitectureConfig from JSON string.
        
        Args:
            json_str: JSON string representation
            
        Returns:
            ArchitectureConfig instance
        """
        config_dict = json.loads(json_str)
        return cls.from_dict(config_dict)
    
    def validate(self) -> bool:
        """
        Validate configuration parameters.
        
        Returns:
            True if configuration is valid, False otherwise
        """
        valid = True
        
        if self.num_layers < 1:
            logger.warning(f"num_layers ({self.num_layers}) should be >= 1")
            valid = False
        
        if self.hidden_size < 64:
            logger.warning(f"hidden_size ({self.hidden_size}) should be >= 64")
            valid = False
        
        if self.num_attention_heads < 1:
            logger.warning(f"num_attention_heads ({self.num_attention_heads}) should be >= 1")
            valid = False
        
        if self.hidden_size % self.num_attention_heads != 0:
            logger.warning(f"hidden_size ({self.hidden_size}) must be divisible by num_attention_heads ({self.num_attention_heads})")
            valid = False
        
        if not 0.0 <= self.dropout_rate <= 1.0:
            logger.warning(f"dropout_rate ({self.dropout_rate}) should be in [0.0, 1.0]")
            valid = False
        
        if self.intermediate_size < self.hidden_size:
            logger.warning(f"intermediate_size ({self.intermediate_size}) should be >= hidden_size ({self.hidden_size})")
            valid = False
        
        return valid
    
    def __str__(self) -> str:
        """String representation of configuration."""
        return (f"ArchitectureConfig("
                f"layers={self.num_layers}, "
                f"hidden={self.hidden_size}, "
                f"heads={self.num_attention_heads}, "
                f"intermediate={self.intermediate_size}, "
                f"dropout={self.dropout_rate:.2f}, "
                f"model={self.model_name})")
    
    def __repr__(self) -> str:
        """Detailed representation of configuration."""
        return f"ArchitectureConfig({asdict(self)})"
    
    def get_search_space_bounds(self) -> Dict[str, tuple]:
        """
        Get bounds for architecture search space.
        
        Returns:
            Dictionary mapping parameter names to (min, max) tuples
        """
        return {
            'num_layers': (1, 24),
            'hidden_size': (128, 2048),
            'num_attention_heads': (1, 32),
            'intermediate_size': (128, 8192),
            'dropout_rate': (0.0, 0.5)
        }
    
    def normalize(self) -> Dict[str, float]:
        """
        Normalize configuration to [0, 1] range for optimization.
        
        Returns:
            Dictionary with normalized parameter values
        """
        bounds = self.get_search_space_bounds()
        normalized = {}
        
        normalized['num_layers'] = (self.num_layers - bounds['num_layers'][0]) / (bounds['num_layers'][1] - bounds['num_layers'][0])
        normalized['hidden_size'] = (self.hidden_size - bounds['hidden_size'][0]) / (bounds['hidden_size'][1] - bounds['hidden_size'][0])
        normalized['num_attention_heads'] = (self.num_attention_heads - bounds['num_attention_heads'][0]) / (bounds['num_attention_heads'][1] - bounds['num_attention_heads'][0])
        normalized['intermediate_size'] = (self.intermediate_size - bounds['intermediate_size'][0]) / (bounds['intermediate_size'][1] - bounds['intermediate_size'][0])
        normalized['dropout_rate'] = (self.dropout_rate - bounds['dropout_rate'][0]) / (bounds['dropout_rate'][1] - bounds['dropout_rate'][0])
        
        return normalized
    
    @classmethod
    def denormalize(cls, normalized: Dict[str, float], model_name: str = 'bert-base-uncased') -> 'ArchitectureConfig':
        """
        Create ArchitectureConfig from normalized values.
        
        Args:
            normalized: Dictionary with normalized parameter values [0, 1]
            model_name: Pre-trained model name
            
        Returns:
            ArchitectureConfig instance
        """
        bounds = cls(num_layers=6).get_search_space_bounds()
        
        num_layers = int(normalized['num_layers'] * (bounds['num_layers'][1] - bounds['num_layers'][0]) + bounds['num_layers'][0])
        hidden_size = int(normalized['hidden_size'] * (bounds['hidden_size'][1] - bounds['hidden_size'][0]) + bounds['hidden_size'][0])
        num_attention_heads = int(normalized['num_attention_heads'] * (bounds['num_attention_heads'][1] - bounds['num_attention_heads'][0]) + bounds['num_attention_heads'][0])
        intermediate_size = int(normalized['intermediate_size'] * (bounds['intermediate_size'][1] - bounds['intermediate_size'][0]) + bounds['intermediate_size'][0])
        dropout_rate = normalized['dropout_rate'] * (bounds['dropout_rate'][1] - bounds['dropout_rate'][0]) + bounds['dropout_rate'][0]
        
        return cls(
            num_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            dropout_rate=dropout_rate,
            model_name=model_name
        )


def get_default_config() -> ArchitectureConfig:
    """
    Get default architecture configuration.
    
    Returns:
        Default ArchitectureConfig instance
    """
    return ArchitectureConfig()


if __name__ == "__main__":
    # Test the configuration class
    print("=" * 70)
    print("Testing ArchitectureConfig")
    print("Author: Shashank Raj")
    print("=" * 70)
    
    # Test 1: Default config
    print("\n[Test 1] Default configuration:")
    config = ArchitectureConfig()
    print(config)
    print(f"Valid: {config.validate()}")
    
    # Test 2: Custom config
    print("\n[Test 2] Custom configuration:")
    custom_config = ArchitectureConfig(
        num_layers=12,
        hidden_size=1024,
        num_attention_heads=16,
        dropout_rate=0.2
    )
    print(custom_config)
    print(f"Valid: {custom_config.validate()}")
    
    # Test 3: Serialization
    print("\n[Test 3] Serialization:")
    config_dict = config.to_dict()
    print(f"Dictionary: {config_dict}")
    
    config_json = config.to_json()
    print(f"JSON length: {len(config_json)} characters")
    
    config_restored = ArchitectureConfig.from_dict(config_dict)
    print(f"Restored: {config_restored}")
    print(f"Match: {config == config_restored}")
    
    # Test 4: Normalization
    print("\n[Test 4] Normalization:")
    normalized = config.normalize()
    print(f"Normalized: {normalized}")
    
    denormalized = ArchitectureConfig.denormalize(normalized)
    print(f"Denormalized: {denormalized}")
    
    # Test 5: Invalid config
    print("\n[Test 5] Invalid configuration:")
    invalid_config = ArchitectureConfig(
        num_layers=0,
        hidden_size=50,
        dropout_rate=1.5
    )
    print(invalid_config)
    print(f"Valid: {invalid_config.validate()}")
    
    print("\n" + "=" * 70)
    print("All tests completed!")

