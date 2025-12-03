"""
Architecture Factory Module

Author: Shashank Raj
Department of Computer Science Engineering
Michigan State University

This module provides factory functions to create neural architectures from configurations.
"""

import random
import logging
from typing import Optional, List, Dict, Any
import torch.nn as nn

from models.architectures.config import ArchitectureConfig
from models.architectures.base_transformer import SimpleTransformer, create_simple_transformer

logger = logging.getLogger(__name__)


# Model name mappings for different hidden sizes
MODEL_NAME_MAP = {
    768: 'bert-base-uncased',  # 12 layers, 12 heads, 768 hidden
    1024: 'bert-large-uncased',  # 24 layers, 16 heads, 1024 hidden (if available)
    512: 'distilbert-base-uncased',  # 6 layers, 12 heads, 768 hidden (smaller variant)
}


def get_model_name_for_hidden_size(hidden_size: int) -> str:
    """
    Get appropriate pre-trained model name for given hidden size.
    
    Args:
        hidden_size: Desired hidden dimension
        
    Returns:
        Model name that matches or is closest to the hidden size
    """
    # Find closest match
    closest_size = min(MODEL_NAME_MAP.keys(), key=lambda x: abs(x - hidden_size))
    model_name = MODEL_NAME_MAP[closest_size]
    
    if hidden_size != closest_size:
        logger.warning(f"Requested hidden_size={hidden_size}, but using model with hidden_size={closest_size}: {model_name}")
    
    return model_name


def create_architecture(config: ArchitectureConfig, num_classes: int = 25) -> nn.Module:
    """
    Create architecture from configuration.
    
    Args:
        config: ArchitectureConfig instance
        num_classes: Number of output classes
        
    Returns:
        Neural network model instance
    """
    # Validate configuration
    if not config.validate():
        logger.warning("Configuration validation failed, using defaults for invalid parameters")
    
    # Get appropriate model name based on hidden size
    model_name = config.model_name
    if config.model_name == 'bert-base-uncased' and config.hidden_size != 768:
        model_name = get_model_name_for_hidden_size(config.hidden_size)
    
    try:
        # Create model with configuration
        model = SimpleTransformer(
            num_classes=num_classes,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,  # Note: may be ignored for pre-trained models
            dropout=config.dropout_rate,
            model_name=model_name
        )
        
        logger.info(f"Created architecture with config: {config}")
        return model
    
    except Exception as e:
        logger.error(f"Failed to create architecture with config {config}: {e}")
        # Fallback to default
        return create_simple_transformer(num_classes=num_classes)


def generate_random_config(
    num_layers_options: Optional[List[int]] = None,
    hidden_size_options: Optional[List[int]] = None,
    num_attention_heads_options: Optional[List[int]] = None,
    dropout_range: tuple = (0.1, 0.3),
    model_name: Optional[str] = None
) -> ArchitectureConfig:
    """
    Generate random architecture configuration.
    
    Args:
        num_layers_options: List of possible layer counts (default: [4, 6, 8, 12])
        hidden_size_options: List of possible hidden sizes (default: [512, 768, 1024])
        num_attention_heads_options: List of possible attention head counts (default: [8, 12, 16])
        dropout_range: Tuple of (min, max) dropout values
        model_name: Specific model name to use (optional)
        
    Returns:
        Random ArchitectureConfig instance
    """
    if num_layers_options is None:
        num_layers_options = [4, 6, 8, 12]
    
    if hidden_size_options is None:
        hidden_size_options = [512, 768, 1024]
    
    if num_attention_heads_options is None:
        num_attention_heads_options = [8, 12, 16]
    
    # Generate random values
    num_layers = random.choice(num_layers_options)
    hidden_size = random.choice(hidden_size_options)
    num_attention_heads = random.choice(num_attention_heads_options)
    
    # Ensure hidden_size is divisible by num_attention_heads
    if hidden_size % num_attention_heads != 0:
        # Adjust to nearest valid value
        num_attention_heads = max(num_attention_heads_options, 
                                key=lambda x: x if hidden_size % x == 0 else 0)
        if hidden_size % num_attention_heads != 0:
            # Last resort: adjust hidden_size
            hidden_size = (hidden_size // num_attention_heads) * num_attention_heads
    
    dropout_rate = random.uniform(dropout_range[0], dropout_range[1])
    
    # Set intermediate size based on hidden size (typical BERT ratio is 4x)
    intermediate_size = hidden_size * 4
    
    # Determine model name
    if model_name is None:
        model_name = get_model_name_for_hidden_size(hidden_size)
    
    config = ArchitectureConfig(
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        intermediate_size=intermediate_size,
        dropout_rate=dropout_rate,
        model_name=model_name
    )
    
    return config


def generate_configs(count: int, **kwargs) -> List[ArchitectureConfig]:
    """
    Generate multiple random architecture configurations.
    
    Args:
        count: Number of configurations to generate
        **kwargs: Arguments passed to generate_random_config
        
    Returns:
        List of ArchitectureConfig instances
    """
    configs = []
    for i in range(count):
        config = generate_random_config(**kwargs)
        configs.append(config)
    
    return configs


def get_search_space_summary() -> Dict[str, Any]:
    """
    Get summary of the architecture search space.
    
    Returns:
        Dictionary with search space information
    """
    default_config = ArchitectureConfig()
    bounds = default_config.get_search_space_bounds()
    
    return {
        'num_layers_range': bounds['num_layers'],
        'hidden_size_range': bounds['hidden_size'],
        'num_attention_heads_range': bounds['num_attention_heads'],
        'intermediate_size_range': bounds['intermediate_size'],
        'dropout_rate_range': bounds['dropout_rate'],
        'available_models': list(MODEL_NAME_MAP.values()),
        'model_name_map': MODEL_NAME_MAP
    }


def create_architecture_from_dict(config_dict: Dict[str, Any], num_classes: int = 25) -> nn.Module:
    """
    Create architecture from dictionary configuration.
    
    Args:
        config_dict: Dictionary with architecture parameters
        num_classes: Number of output classes
        
    Returns:
        Neural network model instance
    """
    config = ArchitectureConfig.from_dict(config_dict)
    return create_architecture(config, num_classes=num_classes)


if __name__ == "__main__":
    # Test the factory functions
    print("=" * 70)
    print("Testing Architecture Factory")
    print("Author: Shashank Raj")
    print("=" * 70)
    
    # Test 1: Create architecture from config
    print("\n[Test 1] Creating architecture from configuration:")
    config = ArchitectureConfig(
        num_layers=6,
        hidden_size=768,
        num_attention_heads=12,
        dropout_rate=0.1
    )
    model = create_architecture(config, num_classes=17)
    print(f"Config: {config}")
    print(f"Model created: {type(model).__name__}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test 2: Generate random config
    print("\n[Test 2] Generating random configuration:")
    random_config = generate_random_config()
    print(f"Random config: {random_config}")
    print(f"Valid: {random_config.validate()}")
    
    # Test 3: Generate multiple configs
    print("\n[Test 3] Generating 5 random configurations:")
    configs = generate_configs(5)
    for i, cfg in enumerate(configs, 1):
        print(f"  {i}. {cfg}")
    
    # Test 4: Search space summary
    print("\n[Test 4] Search space summary:")
    summary = get_search_space_summary()
    for key, value in summary.items():
        print(f"  {key}: {value}")
    
    # Test 5: Create from dict
    print("\n[Test 5] Creating architecture from dictionary:")
    config_dict = config.to_dict()
    model2 = create_architecture_from_dict(config_dict, num_classes=17)
    print(f"Model created: {type(model2).__name__}")
    
    print("\n" + "=" * 70)
    print("All tests completed!")

