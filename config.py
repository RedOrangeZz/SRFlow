"""
Configuration management for the Flow Matching Electromagnetic Spectrum Reconstruction system.
"""
import argparse
import json
import os
from dataclasses import dataclass, asdict, field
from typing import List, Tuple, Optional


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    # UNet architecture
    base_channels: int = 32
    channel_multipliers: List[int] = field(default_factory=lambda: [1, 2, 4, 8])
    attention_layers: List[int] = field(default_factory=lambda: [3])
    num_res_blocks: int = 2
    dropout_rate: float = 0.1
    time_steps: int = 1000

    # Conditional encoder
    conditional_channels: int = 5  # mask, x_known, sampled_eirp, sampled_alt, target_matrix
    cond_base_channels: int = 16
    cond_res_blocks: int = 4

    # Flow matching
    flow_matching_steps: int = 1000
    use_optimal_transport: bool = True

    # Training
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.999
    gradient_clip: Optional[float] = 1.0


@dataclass
class DataConfig:
    """Dataset and data loading configuration."""
    data_directory: str = "E:/GriddedData_Grayscale"
    resolution: Tuple[int, int] = (512, 1024)
    sampling_strategy: str = "fixed"  # "fixed", "random", "none"
    fixed_samples: int = 1000
    random_min: int = 800
    random_max: int = 1200
    batch_size: int = 2
    num_workers: int = 4
    normalization: bool = True

    # Dataset split
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    random_seed: int = 42


@dataclass
class TrainingConfig:
    """Training hyperparameters configuration."""
    epochs: int = 150
    validation_interval: int = 3
    checkpoint_interval: int = 15
    early_stopping_patience: int = 20
    mixed_precision: bool = True
    gradient_accumulation_steps: int = 1

    # Learning rate scheduler
    scheduler_type: str = "plateau"  # "plateau", "cosine", "linear"
    scheduler_factor: float = 0.5
    scheduler_patience: int = 5
    scheduler_min_lr: float = 1e-6

    # Logging and visualization
    log_interval: int = 10
    visualize_interval: int = 3
    save_visualizations: bool = True
    metrics_calculation: bool = True


@dataclass
class ExperimentConfig:
    """Experiment tracking and output configuration."""
    experiment_name: str = "flow_matching_spectrum_reconstruction"
    output_directory: str = "./experiments"
    checkpoint_directory: str = "./checkpoints"
    tensorboard_logging: bool = True
    wandb_logging: bool = False
    wandb_project: str = "spectrum_reconstruction"
    wandb_entity: Optional[str] = None

    # Evaluation
    evaluation_metrics: List[str] = field(default_factory=lambda: ["RMSE", "PSNR", "NMSE", "SSIM"])
    confidence_intervals: bool = True
    num_evaluation_runs: int = 3


@dataclass
class HardwareConfig:
    """Hardware and device configuration."""
    device: str = "cuda:0"
    cuda_visible_devices: str = "0"
    mixed_precision_dtype: str = "fp16"  # "fp16", "bf16", "fp32"
    benchmark_mode: bool = True
    deterministic: bool = False


@dataclass
class FullConfig:
    """Complete configuration for the system."""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Flow Matching for Electromagnetic Spectrum Reconstruction"
    )

    # Model arguments
    parser.add_argument("--base_channels", type=int, default=32, help="Base channels for UNet")
    parser.add_argument("--ch_mult", type=int, nargs="+", default=[1, 2, 4, 8], help="Channel multipliers")
    parser.add_argument("--attention_layers", type=int, nargs="+", default=[3], help="Layers with attention")
    parser.add_argument("--time_steps", type=int, default=1000, help="Number of time steps")

    # Data arguments
    parser.add_argument("--data_dir", type=str, default="E:/GriddedData_Grayscale", help="Data directory")
    parser.add_argument("--resolution", type=int, nargs=2, default=[512, 1024], help="Image resolution")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of data loader workers")

    # Training arguments
    parser.add_argument("--epochs", type=int, default=150, help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--mixed_precision", action="store_true", default=True, help="Use mixed precision")

    # Experiment arguments
    parser.add_argument("--exp_name", type=str, default="flow_matching_spectrum", help="Experiment name")
    parser.add_argument("--output_dir", type=str, default="./experiments", help="Output directory")

    # Hardware arguments
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use")
    parser.add_argument("--cuda_devices", type=str, default="0", help="CUDA visible devices")

    return parser.parse_args()


def create_config_from_args(args: argparse.Namespace) -> FullConfig:
    """Create FullConfig from command line arguments."""
    config = FullConfig()

    # Update model config
    config.model.base_channels = args.base_channels
    config.model.channel_multipliers = args.ch_mult
    config.model.attention_layers = args.attention_layers
    config.model.time_steps = args.time_steps
    config.model.learning_rate = args.learning_rate

    # Update data config
    config.data.data_directory = args.data_dir
    config.data.resolution = tuple(args.resolution)
    config.data.batch_size = args.batch_size
    config.data.num_workers = args.num_workers

    # Update training config
    config.training.epochs = args.epochs
    config.training.mixed_precision = args.mixed_precision

    # Update experiment config
    config.experiment.experiment_name = args.exp_name
    config.experiment.output_directory = args.output_dir

    # Update hardware config
    config.hardware.device = args.device
    config.hardware.cuda_visible_devices = args.cuda_devices

    return config


def save_config(config: FullConfig, path: str) -> None:
    """Save configuration to JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(asdict(config), f, indent=2, default=str)


def load_config(path: str) -> FullConfig:
    """Load configuration from JSON file."""
    with open(path, 'r') as f:
        data = json.load(f)

    # Reconstruct nested dataclasses
    config = FullConfig(
        model=ModelConfig(**data['model']),
        data=DataConfig(**data['data']),
        training=TrainingConfig(**data['training']),
        experiment=ExperimentConfig(**data['experiment']),
        hardware=HardwareConfig(**data['hardware'])
    )
    return config