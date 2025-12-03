"""
Modified U-Net Architecture with Conditional Feature Fusion.
Implements a conditional generative model with hierarchical feature injection.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Union
from dataclasses import dataclass


@dataclass
class UNetConfig:
    """Configuration for the modified UNet architecture."""
    base_channels: int = 32
    channel_multipliers: List[int] = None
    attention_layers: List[int] = None
    num_res_blocks: int = 2
    dropout_rate: float = 0.1
    time_steps: int = 1000
    time_embed_dim: int = 128
    activation_type: str = "swish"  # "swish", "relu", "gelu"
    use_group_norm: bool = True
    num_groups: int = 32

    def __post_init__(self):
        if self.channel_multipliers is None:
            self.channel_multipliers = [1, 2, 4, 8]
        if self.attention_layers is None:
            self.attention_layers = [3]


class SinusoidalPositionEmbedding(nn.Module):
    """
    Sinusoidal position embedding for time steps.
    Implements continuous time embedding with learnable projection.
    """

    def __init__(self, embedding_dim: int, max_period: int = 10000):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.max_period = max_period

        # Learnable MLP for embedding projection
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 2),
            nn.SiLU(),
            nn.Linear(embedding_dim * 2, embedding_dim)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize MLP weights."""
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def _timestep_embedding(self, t: torch.Tensor, dim: int) -> torch.Tensor:
        """
        Create sinusoidal embeddings for time steps.

        Args:
            t: Time tensor of shape [B]
            dim: Embedding dimension

        Returns:
            Sinusoidal embeddings of shape [B, dim]
        """
        half_dim = dim // 2
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(0, half_dim, dtype=torch.float32) / half_dim
        ).to(t.device)

        args = t[:, None] * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

        # Handle odd dimensions
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)

        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for time embedding.

        Args:
            t: Time tensor in [0, 1] of shape [B]

        Returns:
            Time embeddings of shape [B, embedding_dim]
        """
        # Scale time for better numerical stability
        t_scaled = t * 1000

        # Generate sinusoidal embeddings
        emb = self._timestep_embedding(t_scaled, self.embedding_dim)

        # Project through MLP
        emb = self.mlp(emb)

        return emb


class MultiHeadCrossAttention(nn.Module):
    """
    Multi-head cross-attention mechanism for conditional feature fusion.
    """

    def __init__(self, query_dim: int, context_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = query_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Projection layers
        self.to_q = nn.Linear(query_dim, query_dim, bias=False)
        self.to_k = nn.Linear(context_dim, query_dim, bias=False)
        self.to_v = nn.Linear(context_dim, query_dim, bias=False)

        # Output projection
        self.to_out = nn.Sequential(
            nn.Linear(query_dim, query_dim),
            nn.Dropout(dropout)
        )

        # Layer normalization
        self.norm = nn.LayerNorm(query_dim)

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize attention weights."""
        nn.init.xavier_uniform_(self.to_q.weight)
        nn.init.xavier_uniform_(self.to_k.weight)
        nn.init.xavier_uniform_(self.to_v.weight)
        nn.init.xavier_uniform_(self.to_out[0].weight)
        nn.init.zeros_(self.to_out[0].bias)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with cross-attention.

        Args:
            x: Query tensor [B, C, H, W]
            context: Context tensor [B, C_context, H, W]

        Returns:
            Attended features [B, C, H, W]
        """
        batch_size, channels, height, width = x.shape

        # Reshape for attention
        x_flat = x.flatten(2).permute(0, 2, 1)  # [B, N, C]
        context_flat = context.flatten(2).permute(0, 2, 1)  # [B, N_context, C_context]

        # Apply layer norm
        x_norm = self.norm(x_flat)

        # Compute queries, keys, values
        q = self.to_q(x_norm).reshape(batch_size, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.to_k(context_flat).reshape(batch_size, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.to_v(context_flat).reshape(batch_size, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Compute attention scores
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_probs = F.softmax(attn_scores, dim=-1)

        # Apply attention to values
        attended = torch.matmul(attn_probs, v)
        attended = attended.permute(0, 2, 1, 3).reshape(batch_size, -1, channels)

        # Project and add residual
        out = self.to_out(attended)
        out = out.permute(0, 2, 1).reshape(batch_size, channels, height, width)

        return out + x


class ConditionalResidualBlock(nn.Module):
    """
    Residual block with conditional feature injection and time embedding.
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 time_dim: int,
                 cond_channels: int,
                 dropout: float = 0.1,
                 use_attention: bool = False,
                 num_attention_heads: int = 8):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # First normalization and convolution
        self.norm1 = nn.GroupNorm(32, in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)

        # Time embedding projection
        self.time_emb_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_channels)
        )

        # Conditional feature fusion
        self.cond_fusion = nn.Conv2d(cond_channels, out_channels, 1) if cond_channels > 0 else None

        # Second normalization and convolution
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.act2 = nn.SiLU()
        self.dropout = nn.Dropout2d(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        # Attention mechanism
        self.attention = None
        if use_attention:
            self.attention = MultiHeadCrossAttention(
                query_dim=out_channels,
                context_dim=out_channels,
                num_heads=num_attention_heads,
                dropout=dropout
            )

        # Skip connection
        self.skip_connection = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels else nn.Identity()
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights for all layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self,
                x: torch.Tensor,
                time_emb: torch.Tensor,
                cond_feature: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass with conditional feature fusion.

        Args:
            x: Input tensor [B, C, H, W]
            time_emb: Time embeddings [B, time_dim]
            cond_feature: Conditional features [B, C_cond, H, W]

        Returns:
            Output tensor [B, C_out, H, W]
        """
        # Store for residual connection
        identity = self.skip_connection(x)

        # First block
        h = self.norm1(x)
        h = self.act1(h)
        h = self.conv1(h)

        # Add time embedding
        time_proj = self.time_emb_proj(time_emb)
        h = h + time_proj[:, :, None, None]

        # Add conditional features
        if self.cond_fusion is not None and cond_feature is not None:
            cond_proj = self.cond_fusion(cond_feature)
            h = h + cond_proj

        # Second block
        h = self.norm2(h)
        h = self.act2(h)
        h = self.dropout(h)
        h = self.conv2(h)

        # Apply attention if available
        if self.attention is not None:
            h = self.attention(h, h)

        # Residual connection
        return h + identity


class HierarchicalUpsampleBlock(nn.Module):
    """
    Hierarchical upsampling block with feature concatenation.
    """

    def __init__(self, in_channels: int, out_channels: int, scale_factor: int = 2):
        super().__init__()
        self.scale_factor = scale_factor

        self.conv = nn.Sequential(
            nn.Upsample(scale_factor=scale_factor, mode='nearest'),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(32, out_channels),
            nn.SiLU()
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize convolutional weights."""
        nn.init.xavier_uniform_(self.conv[1].weight)
        nn.init.zeros_(self.conv[1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with upsampling."""
        return self.conv(x)


class HierarchicalDownsampleBlock(nn.Module):
    """
    Hierarchical downsampling block.
    """

    def __init__(self, in_channels: int, out_channels: int, scale_factor: int = 2):
        super().__init__()
        self.scale_factor = scale_factor

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=scale_factor, padding=1),
            nn.GroupNorm(32, out_channels),
            nn.SiLU()
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize convolutional weights."""
        nn.init.xavier_uniform_(self.conv[0].weight)
        nn.init.zeros_(self.conv[0].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with downsampling."""
        return self.conv(x)


class ConditionalUNet(nn.Module):
    """
    Hierarchical Conditional U-Net with multi-scale feature injection.
    Implements the SRFlow architecture for electromagnetic spectrum reconstruction.
    """

    def __init__(self, config: UNetConfig):
        super().__init__()
        self.config = config

        # Time embedding
        self.time_embedding = SinusoidalPositionEmbedding(config.time_embed_dim)
        time_dim = config.time_embed_dim

        # Input convolution (only processes x_t)
        self.input_conv = nn.Conv2d(1, config.base_channels, 3, padding=1)

        # Build downsampling path
        self.down_blocks = nn.ModuleList()
        self.downsample_blocks = nn.ModuleList()

        current_channels = config.base_channels
        input_channels_list = [current_channels]

        # Calculate conditional feature channels for each level
        cond_channels_list = [config.base_channels // 2 * (2 ** i) for i in range(len(config.channel_multipliers))]

        for i, mult in enumerate(config.channel_multipliers):
            out_channels = config.base_channels * mult

            # Add residual blocks for this level
            for j in range(config.num_res_blocks):
                use_attention = (i in config.attention_layers) and (j == config.num_res_blocks - 1)

                block = ConditionalResidualBlock(
                    in_channels=current_channels if j == 0 else out_channels,
                    out_channels=out_channels,
                    time_dim=time_dim,
                    cond_channels=cond_channels_list[i],
                    dropout=config.dropout_rate,
                    use_attention=use_attention
                )
                self.down_blocks.append(block)

                if j == 0 and i > 0:
                    current_channels = out_channels
                input_channels_list.append(out_channels)

            # Add downsampling block (except last level)
            if i != len(config.channel_multipliers) - 1:
                downsample = HierarchicalDownsampleBlock(out_channels, out_channels)
                self.downsample_blocks.append(downsample)
                input_channels_list.append(out_channels)

        # Middle blocks
        self.middle_blocks = nn.ModuleList([
            ConditionalResidualBlock(
                current_channels, current_channels, time_dim, 0,
                config.dropout_rate, use_attention=True
            ),
            ConditionalResidualBlock(
                current_channels, current_channels, time_dim, 0,
                config.dropout_rate, use_attention=False
            )
        ])

        # Build upsampling path
        self.up_blocks = nn.ModuleList()
        self.upsample_blocks = nn.ModuleList()

        for i, mult in reversed(list(enumerate(config.channel_multipliers))):
            out_channels = config.base_channels * mult

            # Skip connections from downsampling path
            skip_channels = input_channels_list.pop()

            for j in range(config.num_res_blocks + 1):
                in_channels = skip_channels + current_channels

                use_attention = (i in config.attention_layers) and (j == 0)

                block = ConditionalResidualBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    time_dim=time_dim,
                    cond_channels=cond_channels_list[i],
                    dropout=config.dropout_rate,
                    use_attention=use_attention
                )
                self.up_blocks.append(block)
                current_channels = out_channels

            # Add upsampling block (except first level)
            if i != 0:
                upsample = HierarchicalUpsampleBlock(current_channels, current_channels)
                self.upsample_blocks.append(upsample)

        # Output convolution
        self.output_conv = nn.Sequential(
            nn.GroupNorm(32, current_channels),
            nn.SiLU(),
            nn.Conv2d(current_channels, 1, 3, padding=1)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize all weights in the network."""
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
                x_t: torch.Tensor,
                t: torch.Tensor,
                mask: torch.Tensor,
                x_known: torch.Tensor,
                sampled_eirp: torch.Tensor,
                sampled_alt: torch.Tensor,
                target_matrix: torch.Tensor,
                cond_features: List[torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through the conditional UNet.

        Args:
            x_t: Noisy input tensor [B, 1, H, W]
            t: Time tensor [B]
            mask: Binary mask [B, 1, H, W]
            x_known: Known values [B, 1, H, W]
            sampled_eirp: Sampled EIRP [B, 1, H, W]
            sampled_alt: Sampled altitude [B, 1, H, W]
            target_matrix: Target matrix [B, 1, H, W]
            cond_features: List of conditional features from encoder

        Returns:
            Predicted velocity field [B, 1, H, W]
        """
        # Time embedding
        time_emb = self.time_embedding(t)

        # Initial convolution
        h = self.input_conv(x_t)
        skip_connections = [h]

        # Downsampling path with conditional feature injection
        cond_idx = 0
        down_idx = 0

        for i, mult in enumerate(self.config.channel_multipliers):
            # Residual blocks at this level
            for j in range(self.config.num_res_blocks):
                # Get conditional features for this level
                cond_feat = cond_features[cond_idx]

                # Ensure spatial dimensions match
                if cond_feat.shape[-2:] != h.shape[-2:]:
                    cond_feat = F.interpolate(cond_feat, size=h.shape[-2:], mode='bilinear')

                # Apply residual block
                h = self.down_blocks[down_idx](h, time_emb, cond_feat)
                skip_connections.append(h)
                down_idx += 1

            # Downsample (except last level)
            if i != len(self.config.channel_multipliers) - 1:
                h = self.downsample_blocks[cond_idx](h)
                skip_connections.append(h)
                cond_idx += 1

        # Middle blocks
        for block in self.middle_blocks:
            h = block(h, time_emb)

        # Upsampling path with skip connections
        cond_idx = len(self.config.channel_multipliers) - 2

        for i, mult in reversed(list(enumerate(self.config.channel_multipliers))):
            # Residual blocks at this level
            for j in range(self.config.num_res_blocks + 1):
                # Concatenate skip connection
                skip = skip_connections.pop()
                h = torch.cat([h, skip], dim=1)

                # Get conditional features
                cond_feat = cond_features[cond_idx + 1] if cond_idx >= 0 else None
                if cond_feat is not None and cond_feat.shape[-2:] != h.shape[-2:]:
                    cond_feat = F.interpolate(cond_feat, size=h.shape[-2:], mode='bilinear')

                # Apply residual block
                h = self.up_blocks[down_idx - 1](h, time_emb, cond_feat)
                down_idx -= 1

            # Upsample (except first level)
            if i != 0:
                h = self.upsample_blocks[cond_idx](h)
                cond_idx -= 1

        # Output convolution
        output = self.output_conv(h)

        return output