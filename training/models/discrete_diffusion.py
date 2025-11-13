"""
Discrete Token Diffusion Process

Implements forward (noising) and reverse (denoising) processes for discrete tokens.
Adapted for language modeling with masking and token replacement strategies.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class DiscreteTokenDiffusion(nn.Module):
    """
    Discrete diffusion process for language modeling.

    Forward process: Gradually corrupt tokens by masking or random replacement
    Reverse process: Iteratively denoise to recover original tokens

    Supports multiple noise strategies:
    - 'mask': Replace tokens with [MASK] token
    - 'random': Replace with random vocabulary tokens
    - 'hybrid': Mix of masking and random replacement
    """

    def __init__(
        self,
        num_timesteps=50,
        noise_schedule='cosine',
        noise_strategy='hybrid',
        mask_token_id=None,
        vocab_size=50257,  # GPT-2 vocab size
    ):
        super().__init__()
        self.num_timesteps = num_timesteps
        self.noise_strategy = noise_strategy
        self.mask_token_id = mask_token_id if mask_token_id is not None else vocab_size - 1
        self.vocab_size = vocab_size

        # Create noise schedule (beta values)
        betas = self._create_noise_schedule(num_timesteps, noise_schedule)
        self.register_buffer('betas', betas)

        # Cumulative products
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer('alphas_cumprod', alphas_cumprod)

    def _create_noise_schedule(self, num_timesteps, schedule_type):
        """
        Create noise schedule (beta values for each timestep).

        Args:
            num_timesteps: Total number of diffusion steps
            schedule_type: 'linear', 'cosine', or 'sqrt'
        Returns:
            betas: (num_timesteps,) tensor of beta values
        """
        if schedule_type == 'linear':
            # Linear schedule from 0.0001 to 0.02
            return torch.linspace(0.0001, 0.02, num_timesteps)

        elif schedule_type == 'cosine':
            # Cosine schedule (from Improved DDPM paper)
            s = 0.008  # offset
            steps = num_timesteps + 1
            x = torch.linspace(0, num_timesteps, steps)
            alphas_cumprod = torch.cos(((x / num_timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            return torch.clip(betas, 0.0001, 0.9999)

        elif schedule_type == 'sqrt':
            # Square root schedule
            return torch.linspace(0.0001, 0.02, num_timesteps) ** 0.5

        else:
            raise ValueError(f"Unknown schedule type: {schedule_type}")

    def q_sample(self, x_0, t):
        """
        Forward diffusion process: Add noise to clean tokens.

        Args:
            x_0: (batch, seq_len) - clean token IDs
            t: (batch,) - timestep indices [0, T-1]
        Returns:
            x_t: (batch, seq_len) - noisy token IDs
            noise_mask: (batch, seq_len) - binary mask indicating which tokens were noised
        """
        batch_size, seq_len = x_0.shape
        device = x_0.device

        # Get noise level for each sample in batch
        noise_rate = 1.0 - self.alphas_cumprod[t]  # (batch,)

        # Create noise mask (which tokens to corrupt)
        noise_mask = torch.rand(batch_size, seq_len, device=device) < noise_rate.unsqueeze(1)

        # Apply noise according to strategy
        if self.noise_strategy == 'mask':
            # Replace with mask token
            x_t = torch.where(noise_mask, self.mask_token_id, x_0)

        elif self.noise_strategy == 'random':
            # Replace with random tokens
            random_tokens = torch.randint(0, self.vocab_size, (batch_size, seq_len), device=device)
            x_t = torch.where(noise_mask, random_tokens, x_0)

        elif self.noise_strategy == 'hybrid':
            # 50% mask, 50% random
            mask_prob = torch.rand(batch_size, seq_len, device=device) < 0.5
            random_tokens = torch.randint(0, self.vocab_size, (batch_size, seq_len), device=device)

            x_t = x_0.clone()
            x_t[noise_mask & mask_prob] = self.mask_token_id
            x_t[noise_mask & ~mask_prob] = random_tokens[noise_mask & ~mask_prob]

        else:
            raise ValueError(f"Unknown noise strategy: {self.noise_strategy}")

        return x_t, noise_mask

    def p_sample(self, model_fn, x_t, t, temperature=1.0, top_k=None):
        """
        Reverse diffusion step: Denoise one step.

        Args:
            model_fn: Function that takes (x_t, t) and returns logits (batch, seq_len, vocab_size)
            x_t: (batch, seq_len) - noisy tokens at timestep t
            t: (batch,) - current timestep indices
            temperature: Sampling temperature (higher = more random)
            top_k: If set, only sample from top k tokens
        Returns:
            x_t_minus_1: (batch, seq_len) - denoised tokens
        """
        batch_size, seq_len = x_t.shape

        # Get model prediction
        logits = model_fn(x_t, t)  # (batch, seq_len, vocab_size)

        # Apply temperature
        if temperature != 1.0:
            logits = logits / temperature

        # Apply top-k filtering if specified
        if top_k is not None and top_k > 0:
            top_k = min(top_k, logits.size(-1))
            indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
            logits[indices_to_remove] = float('-inf')

        # Sample from distribution
        probs = F.softmax(logits, dim=-1)
        x_t_minus_1 = torch.multinomial(probs.view(-1, self.vocab_size), num_samples=1).view(batch_size, seq_len)

        return x_t_minus_1

    def p_sample_loop(self, model_fn, shape, temperature=1.0, top_k=None, return_intermediates=False):
        """
        Full reverse diffusion process: Start from pure noise and iteratively denoise.

        Args:
            model_fn: Model function (x_t, t) -> logits
            shape: (batch_size, seq_len) - shape of tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling
            return_intermediates: If True, return all intermediate steps
        Returns:
            x_0: (batch, seq_len) - final denoised tokens
            intermediates: List of intermediate x_t (if return_intermediates=True)
        """
        batch_size, seq_len = shape
        device = next(model_fn.parameters()).device if hasattr(model_fn, 'parameters') else 'cuda'

        # Start from pure noise (all mask tokens or random)
        if self.noise_strategy == 'mask':
            x_t = torch.full((batch_size, seq_len), self.mask_token_id, dtype=torch.long, device=device)
        else:
            x_t = torch.randint(0, self.vocab_size, (batch_size, seq_len), device=device)

        intermediates = [x_t.clone()] if return_intermediates else None

        # Iteratively denoise from T-1 down to 0
        for t_idx in reversed(range(self.num_timesteps)):
            t = torch.full((batch_size,), t_idx, dtype=torch.long, device=device)
            x_t = self.p_sample(model_fn, x_t, t, temperature, top_k)

            if return_intermediates:
                intermediates.append(x_t.clone())

        if return_intermediates:
            return x_t, intermediates
        return x_t

    def compute_loss(self, model_fn, x_0, reduction='mean'):
        """
        Compute diffusion loss (cross-entropy between predicted and true tokens).

        Args:
            model_fn: Model function (x_t, t) -> logits
            x_0: (batch, seq_len) - clean tokens
            reduction: 'mean', 'sum', or 'none'
        Returns:
            loss: Scalar loss value (if reduction != 'none')
        """
        batch_size = x_0.shape[0]
        device = x_0.device

        # Sample random timesteps
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=device)

        # Forward diffusion (add noise)
        x_t, noise_mask = self.q_sample(x_0, t)

        # Get model predictions
        logits = model_fn(x_t, t)  # (batch, seq_len, vocab_size)

        # Compute loss (only on noised positions)
        loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            x_0.reshape(-1),
            reduction='none'
        ).reshape(batch_size, -1)

        # Mask out non-noised positions (only learn to denoise corrupted tokens)
        loss = loss * noise_mask.float()

        if reduction == 'mean':
            return loss.sum() / noise_mask.sum().clamp(min=1)
        elif reduction == 'sum':
            return loss.sum()
        else:
            return loss


if __name__ == "__main__":
    print("Testing DiscreteTokenDiffusion...")

    # Create diffusion process
    diffusion = DiscreteTokenDiffusion(
        num_timesteps=50,
        noise_schedule='cosine',
        noise_strategy='hybrid',
        vocab_size=50257
    )

    # Test forward process
    batch_size = 4
    seq_len = 128
    x_0 = torch.randint(0, 50257, (batch_size, seq_len))
    t = torch.randint(0, 50, (batch_size,))

    x_t, noise_mask = diffusion.q_sample(x_0, t)

    print(f"Original tokens: {x_0.shape}")
    print(f"Noisy tokens: {x_t.shape}")
    print(f"Noise mask: {noise_mask.shape}, noised ratio: {noise_mask.float().mean():.2%}")
    print("✓ DiscreteTokenDiffusion test passed!")
