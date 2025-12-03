"""
Advanced Training Pipeline for Flow Matching Spectrum Reconstruction.
Implements distributed training, mixed precision, gradient accumulation,
and comprehensive logging.
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
import json
import warnings
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import logging
from accelerate import Accelerator
from accelerate.logging import get_logger

from config import FullConfig
from conditional_encoder import ConditionalFeatureEncoder, ConditionalEncoderConfig
from unet import ConditionalUNet, UNetConfig
from flow_matcher import FlowMatcher, FlowMatchingConfig
from data_loader import ElectromagneticSpectrumDataset, DataLoaderConfig

warnings.filterwarnings("ignore")

# Setup logging
logger = get_logger(__name__)


@dataclass
class TrainingMetrics:
    """Container for training metrics."""
    train_losses: List[float]
    val_losses: List[float]
    learning_rates: List[float]
    gradient_norms: List[float]
    epoch_times: List[float]

    def __init__(self):
        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []
        self.gradient_norms = []
        self.epoch_times = []

    def update(self, train_loss: float, val_loss: float,
               lr: float, grad_norm: float, epoch_time: float):
        """Update all metrics."""
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.learning_rates.append(lr)
        self.gradient_norms.append(grad_norm)
        self.epoch_times.append(epoch_time)

    def to_dict(self) -> Dict[str, List[float]]:
        """Convert metrics to dictionary."""
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'learning_rates': self.learning_rates,
            'gradient_norms': self.gradient_norms,
            'epoch_times': self.epoch_times
        }


class SpectrumReconstructionTrainer:
    """
    Main trainer class for electromagnetic spectrum reconstruction.
    Handles training, validation, and model checkpointing.
    """

    def __init__(self, config: FullConfig):
        self.config = config
        self.device = torch.device(config.hardware.device)

        # Setup directories
        self._setup_directories()

        # Setup logging
        self._setup_logging()

        # Initialize models
        self._initialize_models()

        # Setup accelerator for distributed training
        self.accelerator = Accelerator(
            mixed_precision=config.hardware.mixed_precision_dtype if config.training.mixed_precision else "no",
            gradient_accumulation_steps=config.training.gradient_accumulation_steps
        )

        # Metrics tracking
        self.metrics = TrainingMetrics()
        self.best_val_loss = float('inf')
        self.current_epoch = 0

        logger.info(f"Initialized trainer with config: {config}")

    def _setup_directories(self):
        """Create necessary directories for the experiment."""
        base_dir = Path(self.config.experiment.output_directory)
        self.exp_dir = base_dir / self.config.experiment.experiment_name / datetime.now().strftime("%Y%m%d_%H%M%S")

        self.checkpoint_dir = self.exp_dir / "checkpoints"
        self.log_dir = self.exp_dir / "logs"
        self.visualization_dir = self.exp_dir / "visualizations"
        self.results_dir = self.exp_dir / "results"

        for directory in [self.checkpoint_dir, self.log_dir,
                          self.visualization_dir, self.results_dir]:
            directory.mkdir(parents=True, exist_ok=True)

        logger.info(f"Experiment directory: {self.exp_dir}")

    def _setup_logging(self):
        """Setup file logging."""
        log_file = self.log_dir / "training.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        logger.logger.addHandler(file_handler)

    def _initialize_models(self):
        """Initialize conditional encoder and UNet models."""
        # Conditional encoder
        encoder_config = ConditionalEncoderConfig(
            input_channels=self.config.model.conditional_channels,
            base_channels=self.config.model.cond_base_channels,
            num_residual_blocks=self.config.model.cond_res_blocks,
            dropout_rate=self.config.model.dropout_rate
        )
        self.conditional_encoder = ConditionalFeatureEncoder(encoder_config)

        # UNet
        unet_config = UNetConfig(
            base_channels=self.config.model.base_channels,
            channel_multipliers=self.config.model.channel_multipliers,
            attention_layers=self.config.model.attention_layers,
            num_res_blocks=self.config.model.num_res_blocks,
            dropout_rate=self.config.model.dropout_rate,
            time_steps=self.config.model.time_steps
        )
        self.unet = ConditionalUNet(unet_config)

        # Flow matcher
        flow_config = FlowMatchingConfig(
            total_time_steps=self.config.model.flow_matching_steps,
            use_optimal_transport=self.config.model.use_optimal_transport
        )
        self.flow_matcher = FlowMatcher(self.unet, flow_config)

        # Move to device
        self.conditional_encoder.to(self.device)
        self.unet.to(self.device)

        logger.info(
            f"Conditional encoder parameters: {sum(p.numel() for p in self.conditional_encoder.parameters()):,}")
        logger.info(f"UNet parameters: {sum(p.numel() for p in self.unet.parameters()):,}")

    def _prepare_dataloaders(self) -> Dict[str, DataLoader]:
        """Prepare train, validation, and test dataloaders."""
        data_config = DataLoaderConfig(
            data_directory=self.config.data.data_directory,
            resolution=self.config.data.resolution,
            sampling_strategy=self.config.data.sampling_strategy,
            fixed_samples=self.config.data.fixed_samples,
            random_min=self.config.data.random_min,
            random_max=self.config.data.random_max,
            normalization=self.config.data.normalization,
            augmentation=True if self.config.training.phase == 'train' else False,
            batch_size=self.config.data.batch_size,
            num_workers=self.config.data.num_workers
        )

        datasets = {}
        dataloaders = {}

        for phase in ['train', 'val', 'test']:
            dataset = ElectromagneticSpectrumDataset(data_config, phase=phase)
            datasets[phase] = dataset
            dataloaders[phase] = dataset.get_dataloader(
                shuffle=(phase == 'train'),
                drop_last=(phase == 'train')
            )

        self.datasets = datasets
        return dataloaders

    def _setup_optimizer(self):
        """Setup optimizer and learning rate scheduler."""
        # Combine parameters from both models
        parameters = list(self.conditional_encoder.parameters()) + list(self.unet.parameters())

        self.optimizer = AdamW(
            parameters,
            lr=self.config.model.learning_rate,
            betas=(self.config.model.beta1, self.config.model.beta2),
            weight_decay=self.config.model.weight_decay
        )

        # Learning rate scheduler
        if self.config.training.scheduler_type == "plateau":
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=self.config.training.scheduler_factor,
                patience=self.config.training.scheduler_patience,
                min_lr=self.config.training.scheduler_min_lr
            )
        elif self.config.training.scheduler_type == "cosine":
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.training.epochs,
                eta_min=self.config.training.scheduler_min_lr
            )
        else:
            self.scheduler = None

    def _compute_validation_metrics(self, dataloader: DataLoader) -> Dict[str, float]:
        """Compute validation metrics."""
        self.conditional_encoder.eval()
        self.unet.eval()

        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Validation", leave=False):
                inputs, gt, target_matrix = batch

                # Move to device
                inputs = inputs.to(self.device)
                gt = gt.to(self.device)
                target_matrix = target_matrix.to(self.device)

                # Extract data
                x_1_power = gt[:, 0:1, :, :]
                sampled_power = inputs[:, 0:1, :, :]
                sampled_eirp = inputs[:, 1:2, :, :]
                sampled_alt = inputs[:, 2:3, :, :]

                # Generate mask
                mask = (sampled_power != 0).float()

                # Get training tuple
                x_t, t_idx, x_known, u_t_target = self.flow_matcher.get_conditional_flow_tuple(
                    x_1_power, mask
                )

                # Extract conditional features
                cond_features, _ = self.conditional_encoder(
                    mask, x_known, sampled_eirp, sampled_alt, target_matrix
                )

                # Forward pass
                predicted_v = self.unet(
                    x_t, t_idx, mask, x_known,
                    sampled_eirp, sampled_alt, target_matrix, cond_features
                )

                # Compute loss
                mask_unknown = 1 - mask
                loss = self.flow_matcher.compute_loss(
                    predicted_v, u_t_target, mask_unknown, reduction='mean'
                )

                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)

        return {'val_loss': avg_loss}

    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'conditional_encoder_state_dict': self.conditional_encoder.state_dict(),
            'unet_state_dict': self.unet.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'metrics': self.metrics.to_dict(),
            'config': self.config
        }

        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch:04d}.pt"
        torch.save(checkpoint, checkpoint_path)

        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model with validation loss: {self.best_val_loss:.6f}")

    def _load_checkpoint(self, checkpoint_path: Path) -> int:
        """Load model checkpoint."""
        if not checkpoint_path.exists():
            logger.warning(f"Checkpoint not found: {checkpoint_path}")
            return 0

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.conditional_encoder.load_state_dict(checkpoint['conditional_encoder_state_dict'])
        self.unet.load_state_dict(checkpoint['unet_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.best_val_loss = checkpoint['best_val_loss']
        self.current_epoch = checkpoint['epoch']

        logger.info(f"Loaded checkpoint from epoch {self.current_epoch}")
        return self.current_epoch

    def _visualize_training_progress(self, epoch: int, dataloader: DataLoader):
        """Generate visualization of training progress."""
        self.conditional_encoder.eval()
        self.unet.eval()

        # Get a sample batch
        sample_batch = next(iter(dataloader))
        inputs, gt, target_matrix = sample_batch

        # Move to device
        inputs = inputs.to(self.device)
        gt = gt.to(self.device)
        target_matrix = target_matrix.to(self.device)

        # Process first sample
        idx = 0
        x_1_power = gt[idx:idx + 1, 0:1, :, :]
        sampled_power = inputs[idx:idx + 1, 0:1, :, :]
        sampled_eirp = inputs[idx:idx + 1, 1:2, :, :]
        sampled_alt = inputs[idx:idx + 1, 2:3, :, :]
        target = target_matrix[idx:idx + 1]

        # Generate mask
        mask = (sampled_power != 0).float()

        # Create noisy input for sampling
        noisy_input = x_1_power * mask + (1 - mask) * torch.randn_like(x_1_power)

        # Extract conditional features
        cond_features, _ = self.conditional_encoder(
            mask, x_1_power * mask, sampled_eirp, sampled_alt, target
        )

        # Perform sampling
        conditions = [mask, x_1_power * mask, sampled_eirp, sampled_alt, target]
        intermediate_steps, final_output = self.flow_matcher.sample_ode(
            initial_state=noisy_input,
            mask=mask,
            x_known=x_1_power * mask,
            additional_conditions=conditions,
            num_steps=100,
            method="euler",
            save_intermediate=True
        )

        # Create visualization
        self._create_visualization_figure(
            epoch=epoch,
            original=x_1_power[0, 0].cpu().numpy(),
            sampled=sampled_power[0, 0].cpu().numpy(),
            final=final_output[0, 0].cpu().numpy(),
            intermediates=[step[0, 0].cpu().numpy() for step in intermediate_steps[::20]],
            mask=mask[0, 0].cpu().numpy()
        )

    def _create_visualization_figure(self, epoch: int, original: np.ndarray,
                                     sampled: np.ndarray, final: np.ndarray,
                                     intermediates: List[np.ndarray], mask: np.ndarray):
        """Create and save visualization figure."""
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))

        # Plot images
        images = [
            (original, "Original"),
            (sampled, "Sampled Input"),
            (final, f"Epoch {epoch} Output"),
            (mask, "Sampling Mask")
        ]

        for idx, (img, title) in enumerate(images[:4]):
            ax = axes[0, idx]
            im = ax.imshow(img, cmap='viridis', vmin=0, vmax=1)
            ax.set_title(title, fontsize=12)
            ax.axis('off')
            plt.colorbar(im, ax=ax)

        # Plot intermediate steps
        for idx, img in enumerate(intermediates[:4]):
            ax = axes[1, idx]
            im = ax.imshow(img, cmap='viridis', vmin=0, vmax=1)
            ax.set_title(f"Step {idx * 20}", fontsize=12)
            ax.axis('off')
            plt.colorbar(im, ax=ax)

        plt.tight_layout()
        viz_path = self.visualization_dir / f"epoch_{epoch:04d}_visualization.png"
        plt.savefig(viz_path, dpi=150, bbox_inches='tight')
        plt.close()

        logger.info(f"Saved visualization to {viz_path}")

    def train_epoch(self, dataloader: DataLoader) -> float:
        """Train for one epoch."""
        self.conditional_encoder.train()
        self.unet.train()

        total_loss = 0.0
        num_batches = len(dataloader)

        progress_bar = tqdm(dataloader, desc=f"Epoch {self.current_epoch}")

        for batch_idx, (inputs, gt, target_matrix) in enumerate(progress_bar):
            # Move to device
            inputs = inputs.to(self.device)
            gt = gt.to(self.device)
            target_matrix = target_matrix.to(self.device)

            # Extract data
            x_1_power = gt[:, 0:1, :, :]
            sampled_power = inputs[:, 0:1, :, :]
            sampled_eirp = inputs[:, 1:2, :, :]
            sampled_alt = inputs[:, 2:3, :, :]

            # Generate mask
            mask = (sampled_power != 0).float()

            # Get training tuple
            x_t, t_idx, x_known, u_t_target = self.flow_matcher.get_conditional_flow_tuple(
                x_1_power, mask
            )

            # Extract conditional features
            cond_features, _ = self.conditional_encoder(
                mask, x_known, sampled_eirp, sampled_alt, target_matrix
            )

            # Forward pass
            predicted_v = self.unet(
                x_t, t_idx, mask, x_known,
                sampled_eirp, sampled_alt, target_matrix, cond_features
            )

            # Compute loss
            mask_unknown = 1 - mask
            loss = self.flow_matcher.compute_loss(
                predicted_v, u_t_target, mask_unknown, reduction='mean'
            )

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            if self.config.model.gradient_clip:
                torch.nn.utils.clip_grad_norm_(
                    list(self.conditional_encoder.parameters()) + list(self.unet.parameters()),
                    self.config.model.gradient_clip
                )

            self.optimizer.step()

            # Update metrics
            total_loss += loss.item()
            avg_loss = total_loss / (batch_idx + 1)

            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{avg_loss:.4f}',
                'lr': self.optimizer.param_groups[0]['lr']
            })

            # Log every N batches
            if batch_idx % self.config.training.log_interval == 0:
                logger.info(
                    f"Epoch {self.current_epoch}, Batch {batch_idx}: "
                    f"Loss={loss.item():.4f}, Avg Loss={avg_loss:.4f}"
                )

        epoch_loss = total_loss / num_batches
        return epoch_loss

    def train(self, resume_from: Optional[str] = None):
        """Main training loop."""
        logger.info("Starting training...")

        # Prepare dataloaders
        dataloaders = self._prepare_dataloaders()
        train_loader = dataloaders['train']
        val_loader = dataloaders['val']

        # Setup optimizer
        self._setup_optimizer()

        # Load checkpoint if resuming
        start_epoch = 0
        if resume_from:
            checkpoint_path = Path(resume_from)
            start_epoch = self._load_checkpoint(checkpoint_path)

        # Prepare with accelerator
        self.conditional_encoder, self.unet, self.optimizer, train_loader = self.accelerator.prepare(
            self.conditional_encoder, self.unet, self.optimizer, train_loader
        )

        # Training loop
        for epoch in range(start_epoch, self.config.training.epochs):
            self.current_epoch = epoch
            epoch_start_time = datetime.now()

            # Train for one epoch
            train_loss = self.train_epoch(train_loader)

            # Compute validation metrics
            val_metrics = self._compute_validation_metrics(val_loader)
            val_loss = val_metrics['val_loss']

            # Update learning rate
            if self.scheduler:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # Update metrics
            epoch_time = (datetime.now() - epoch_start_time).total_seconds()
            self.metrics.update(
                train_loss, val_loss,
                self.optimizer.param_groups[0]['lr'],
                0.0,  # gradient norm placeholder
                epoch_time
            )

            # Log epoch results
            logger.info(
                f"Epoch {epoch}: Train Loss={train_loss:.6f}, "
                f"Val Loss={val_loss:.6f}, Time={epoch_time:.1f}s"
            )

            # Save checkpoint
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss

            if self.accelerator.is_main_process:
                self._save_checkpoint(epoch, is_best)

                # Visualize progress
                if epoch % self.config.training.visualize_interval == 0:
                    self._visualize_training_progress(epoch, val_loader)

            # Early stopping check
            if self._check_early_stopping():
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break

        logger.info("Training completed!")

        # Save final model
        self._save_checkpoint(self.current_epoch)

        # Generate final visualizations
        self._visualize_training_progress(self.current_epoch, val_loader)

    def _check_early_stopping(self) -> bool:
        """Check if early stopping criteria are met."""
        if len(self.metrics.val_losses) < self.config.training.early_stopping_patience:
            return False

        recent_losses = self.metrics.val_losses[-self.config.training.early_stopping_patience:]
        if min(recent_losses) > self.best_val_loss:
            return True

        return False

    def evaluate(self, checkpoint_path: Optional[str] = None):
        """Evaluate the model on test set."""
        logger.info("Starting evaluation...")

        # Load checkpoint if provided
        if checkpoint_path:
            self._load_checkpoint(Path(checkpoint_path))

        # Prepare dataloaders
        dataloaders = self._prepare_dataloaders()
        test_loader = dataloaders['test']

        # Evaluation metrics
        test_metrics = self._compute_validation_metrics(test_loader)

        logger.info(f"Test Results: {test_metrics}")

        # Save evaluation results
        results_path = self.results_dir / "evaluation_results.json"
        with open(results_path, 'w') as f:
            json.dump(test_metrics, f, indent=2)

        logger.info(f"Saved evaluation results to {results_path}")

        return test_metrics