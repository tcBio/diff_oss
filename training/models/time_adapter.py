"""
Time-Step Conditioning Adapters for Hybrid Diffusion-Transformer

Lightweight LoRA-style adapters that inject timestep information into
frozen GPT-OSS-20B transformer layers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SinusoidalEmbedding(nn.Module):
    """Sinusoidal timestep embeddings (from Attention is All You Need)"""

    def __init__(self, dim, max_period=10000):
        super().__init__()
        self.dim = dim
        self.max_period = max_period

    def forward(self, timesteps):
        """
        Args:
            timesteps: (batch_size,) tensor of timestep indices [0, T-1]
        Returns:
            embeddings: (batch_size, dim) tensor of sinusoidal embeddings
        """
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device) / half
        )
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding


class TimeAdapter(nn.Module):
    """
    FiLM-style time-conditioned adapter for a single transformer layer.

    Applies affine transformation conditioned on timestep:
        h' = gamma(t) * h + beta(t)

    Uses LoRA-style bottleneck for parameter efficiency.
    """

    def __init__(self, hidden_dim, bottleneck_dim=256, time_embed_dim=256):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim

        # Time embedding MLP
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, bottleneck_dim),
            nn.SiLU(),
            nn.Linear(bottleneck_dim, bottleneck_dim),
        )

        # FiLM parameters (gamma and beta)
        self.to_gamma = nn.Linear(bottleneck_dim, hidden_dim)
        self.to_beta = nn.Linear(bottleneck_dim, hidden_dim)

        # Initialize gamma to 1, beta to 0 (identity initialization)
        nn.init.zeros_(self.to_gamma.weight)
        nn.init.ones_(self.to_gamma.bias)
        nn.init.zeros_(self.to_beta.weight)
        nn.init.zeros_(self.to_beta.bias)

    def forward(self, hidden_states, time_embed):
        """
        Args:
            hidden_states: (batch_size, seq_len, hidden_dim)
            time_embed: (batch_size, time_embed_dim) - sinusoidal time embedding
        Returns:
            modulated_states: (batch_size, seq_len, hidden_dim)
        """
        # Process time embedding
        time_features = self.time_mlp(time_embed)  # (batch, bottleneck_dim)

        # Generate FiLM parameters
        gamma = self.to_gamma(time_features)  # (batch, hidden_dim)
        beta = self.to_beta(time_features)    # (batch, hidden_dim)

        # Apply affine transformation
        # Broadcast over sequence length dimension
        gamma = gamma.unsqueeze(1)  # (batch, 1, hidden_dim)
        beta = beta.unsqueeze(1)    # (batch, 1, hidden_dim)

        return gamma * hidden_states + beta


class MultiLayerTimeAdapter(nn.Module):
    """
    Wrapper that applies time adapters to multiple transformer layers.
    """

    def __init__(self, num_layers, hidden_dim, bottleneck_dim=256, time_embed_dim=256):
        super().__init__()
        self.num_layers = num_layers
        self.time_embedding = SinusoidalEmbedding(time_embed_dim)

        # Create adapter for each layer
        self.adapters = nn.ModuleList([
            TimeAdapter(hidden_dim, bottleneck_dim, time_embed_dim)
            for _ in range(num_layers)
        ])

    def forward(self, hidden_states_per_layer, timesteps):
        """
        Args:
            hidden_states_per_layer: List of (batch, seq_len, hidden_dim) tensors, one per layer
            timesteps: (batch_size,) tensor of timestep indices
        Returns:
            modulated_states: List of modulated hidden states
        """
        time_embed = self.time_embedding(timesteps)  # (batch, time_embed_dim)

        modulated_states = []
        for layer_idx, hidden_states in enumerate(hidden_states_per_layer):
            if layer_idx < len(self.adapters):
                modulated = self.adapters[layer_idx](hidden_states, time_embed)
                modulated_states.append(modulated)
            else:
                modulated_states.append(hidden_states)

        return modulated_states

    def get_num_parameters(self):
        """Calculate total number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# For backward compatibility
def create_time_adapter(num_layers, hidden_dim, **kwargs):
    """Factory function to create multi-layer time adapter"""
    return MultiLayerTimeAdapter(num_layers, hidden_dim, **kwargs)


if __name__ == "__main__":
    # Test the adapter
    print("Testing TimeAdapter...")

    batch_size = 4
    seq_len = 128
    hidden_dim = 768  # GPT-2 hidden dim
    num_layers = 12

    # Create adapter
    adapter = MultiLayerTimeAdapter(
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        bottleneck_dim=256,
        time_embed_dim=256
    )

    print(f"Parameters: {adapter.get_num_parameters():,}")

    # Test forward pass
    hidden_states = [torch.randn(batch_size, seq_len, hidden_dim) for _ in range(num_layers)]
    timesteps = torch.randint(0, 50, (batch_size,))

    modulated = adapter(hidden_states, timesteps)

    print(f"Input shape: {hidden_states[0].shape}")
    print(f"Output shape: {modulated[0].shape}")
    print("✓ TimeAdapter test passed!")
