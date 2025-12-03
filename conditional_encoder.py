"""
Conditional Encoder Module for multi-modal feature extraction and fusion.
Implements a hierarchical feature encoder with PixelUnshuffle, residual blocks,
and multi-scale feature extraction for conditioning the generative model.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class ConditionalEncoderConfig:
    """Configuration for the conditional encoder."""
    input_channels: int = 5  # mask, x_known, sampled_eirp, sampled_alt, target_matrix
    base_channels: int = 16
    num_residual_blocks: int = 4
    compression_ratio: int = 2
    use_skip_connections: bool = True
    normalize_features: bool = True
    activation_type: str = "relu"  # "relu", "leaky_relu", "silu"
    dropout_rate: float = 0.1


class HierarchicalResidualBlock(nn.Module):
    """
    Hierarchical residual block with optional feature conditioning.
    Implements a modified ResNet block with channel attention.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 config: ConditionalEncoderConfig):
        super().__init__()
        self.config = config
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Main convolutional path
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(8, out_channels)

        # Channel attention mechanism
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, out_channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 8, out_channels, 1),
            nn.Sigmoid()
        )

        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(8, out_channels)

        # Activation function
        if config.activation_type == "relu":
            self.activation = nn.ReLU(inplace=True)
        elif config.activation_type == "leaky_relu":
            self.activation = nn.LeakyReLU(0.2, inplace=True)
        elif config.activation_type == "silu":
            self.activation = nn.SiLU(inplace=True)
        else:
            raise ValueError(f"Unknown activation: {config.activation_type}")

        # Dropout
        self.dropout = nn.Dropout2d(config.dropout_rate) if config.dropout_rate > 0 else nn.Identity()

        # Shortcut connection
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, 1, bias=False)
            if in_channels != out_channels else nn.Identity()
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Xavier initialization for convolutional layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connection."""
        identity = self.shortcut(x)

        # First convolution
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.activation(out)

        # Channel attention
        attention_weights = self.channel_attention(out)
        out = out * attention_weights

        # Second convolution
        out = self.conv2(out)
        out = self.norm2(out)

        # Apply activation and dropout
        out = self.activation(out)
        out = self.dropout(out)

        # Residual connection
        if self.config.use_skip_connections:
            out = out + identity

        return out


class MultiScaleFeatureProjector(nn.Module):
    """
    Projects encoded features to multiple scales for UNet conditioning.
    Implements feature pyramid network with learnable upsampling.
    """

    def __init__(self, in_channels: int, base_channels: int, num_scales: int = 4):
        super().__init__()
        self.num_scales = num_scales
        self.projectors = nn.ModuleList()

        # Create projectors for each scale
        for i in range(num_scales):
            out_channels = base_channels * (2 ** (num_scales - i - 1))
            projector = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.GroupNorm(8, out_channels),
                nn.ReLU(inplace=True),
                nn.Upsample(scale_factor=2 ** (num_scales - i - 1),
                            mode='bilinear', align_corners=False)
            )
            self.projectors.append(projector)

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize projector weights."""
        for projector in self.projectors:
            nn.init.xavier_uniform_(projector[0].weight)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Generate multi-scale features."""
        features = []
        for projector in self.projectors:
            features.append(projector(x))
        return features


class ConditionalFeatureEncoder(nn.Module):
    """
    Hierarchical Conditional Feature Encoder for multi-modal input fusion.
    Processes multiple conditioning matrices and extracts multi-scale features.
    """

    def __init__(self, config: ConditionalEncoderConfig):
        super().__init__()
        self.config = config

        # Input processing
        self.input_projection = nn.Sequential(
            nn.Conv2d(config.input_channels, config.base_channels, 3, padding=1),
            nn.GroupNorm(8, config.base_channels),
            nn.ReLU(inplace=True)
        )

        # Spatial compression with PixelUnshuffle
        self.spatial_compressor = nn.PixelUnshuffle(downscale_factor=config.compression_ratio)

        # Calculate channels after compression
        compressed_channels = config.base_channels * (config.compression_ratio ** 2)

        # Hierarchical residual blocks
        self.residual_blocks = nn.ModuleList()
        for i in range(config.num_residual_blocks):
            in_ch = compressed_channels * (2 ** max(0, i - 1))
            out_ch = compressed_channels * (2 ** i)

            block = HierarchicalResidualBlock(
                in_ch if i > 0 else compressed_channels,
                out_ch,
                config
            )
            self.residual_blocks.append(block)

            # Add downsampling between blocks (except last)
            if i < config.num_residual_blocks - 1:
                self.residual_blocks.append(nn.MaxPool2d(2))

        # Global context extractor
        final_channels = compressed_channels * (2 ** (config.num_residual_blocks - 1))
        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(final_channels, final_channels // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(config.dropout_rate),
            nn.Linear(final_channels // 2, final_channels // 4),
            nn.ReLU(inplace=True)
        )

        # Multi-scale feature projector
        self.feature_projector = MultiScaleFeatureProjector(
            final_channels, config.base_channels, num_scales=4
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize all weights using Xavier uniform initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self,
                mask: torch.Tensor,
                x_known: torch.Tensor,
                sampled_eirp: torch.Tensor,
                sampled_alt: torch.Tensor,
                target_matrix: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Forward pass through the conditional encoder.

        Args:
            mask: Binary mask tensor [B, 1, H, W]
            x_known: Known values tensor [B, 1, H, W]
            sampled_eirp: Sampled EIRP tensor [B, 1, H, W]
            sampled_alt: Sampled altitude tensor [B, 1, H, W]
            target_matrix: Target matrix tensor [B, 1, H, W]

        Returns:
            Tuple of (multi_scale_features, global_context)
            - multi_scale_features: List of tensors at different scales
            - global_context: Global feature vector [B, C]
        """
        # Concatenate all conditioning inputs
        x = torch.cat([mask, x_known, sampled_eirp, sampled_alt, target_matrix], dim=1)

        # Initial projection
        x = self.input_projection(x)

        # Spatial compression
        x = self.spatial_compressor(x)

        # Process through residual blocks
        for block in self.residual_blocks:
            x = block(x)

        # Extract global context
        global_context = self.global_context(x)

        # Generate multi-scale features
        multi_scale_features = self.feature_projector(x)

        # Apply feature normalization if enabled
        if self.config.normalize_features:
            multi_scale_features = [
                F.layer_norm(feat.permute(0, 2, 3, 1), feat.shape[1:]).permute(0, 3, 1, 2)
                for feat in multi_scale_features
            ]

        return multi_scale_features, global_context