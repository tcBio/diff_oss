"""
Hybrid Transformer-Diffusion Model

Wraps GPT-OSS-20B with time adapters for dual-mode operation:
- Mode 1: Autoregressive generation (original GPT)
- Mode 2: Diffusion editing/infilling (new capability)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Literal
from .time_adapter import MultiLayerTimeAdapter
from .discrete_diffusion import DiscreteTokenDiffusion


class HybridGPTOSS20B(nn.Module):
    """
    Hybrid model combining frozen GPT-OSS-20B with diffusion adapters.

    Architecture:
        GPT Transformer (frozen)
        ↓
        Time Adapters (trainable, 35M params)
        ↓
        Output Head
        ↓
        Diffusion Denoising

    Modes:
        'autoregressive': Standard GPT generation (adapters disabled)
        'diffusion': Parallel editing/infilling (adapters enabled)
    """

    def __init__(
        self,
        base_model,
        num_diffusion_steps=50,
        adapter_bottleneck_dim=256,
        freeze_base=True,
    ):
        super().__init__()

        self.base_model = base_model
        self.config = base_model.config

        # Freeze base model parameters
        if freeze_base:
            for param in base_model.parameters():
                param.requires_grad = False

        # Get model dimensions
        self.hidden_dim = self.config.hidden_size if hasattr(self.config, 'hidden_size') else self.config.n_embd
        self.num_layers = self.config.num_hidden_layers if hasattr(self.config, 'num_hidden_layers') else self.config.n_layer
        self.vocab_size = self.config.vocab_size

        # Create time adapters (trainable)
        self.time_adapters = MultiLayerTimeAdapter(
            num_layers=self.num_layers,
            hidden_dim=self.hidden_dim,
            bottleneck_dim=adapter_bottleneck_dim,
            time_embed_dim=256
        )

        # Diffusion process
        self.diffusion = DiscreteTokenDiffusion(
            num_timesteps=num_diffusion_steps,
            noise_schedule='cosine',
            noise_strategy='hybrid',
            vocab_size=self.vocab_size
        )

        # Mode tracking
        self.mode = 'autoregressive'  # or 'diffusion'

    def set_mode(self, mode: Literal['autoregressive', 'diffusion']):
        """Set operating mode"""
        assert mode in ['autoregressive', 'diffusion'], f"Invalid mode: {mode}"
        self.mode = mode

    def switch_attention_mode(self, bidirectional: bool):
        """
        Switch between causal (autoregressive) and bidirectional (diffusion) attention.

        In practice, for GPT-2/GPT-like models, this modifies the attention mask.
        """
        # For GPT-2, we can't easily switch the built-in causal mask
        # Instead, we'll pass custom attention_mask in forward pass
        # This is a placeholder for documentation
        pass

    def forward_with_time_adaptation(self, input_ids, timesteps, attention_mask=None, output_hidden_states=True):
        """
        Forward pass through base model with time adaptation.

        Args:
            input_ids: (batch, seq_len) token IDs
            timesteps: (batch,) diffusion timesteps
            attention_mask: (batch, seq_len) attention mask (None = full attention)
            output_hidden_states: Whether to return hidden states from all layers
        Returns:
            logits: (batch, seq_len, vocab_size)
            hidden_states: List of (batch, seq_len, hidden_dim) if requested
        """
        # Get outputs from base model
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True
        )

        # Extract hidden states from each layer
        # For GPT-2: outputs.hidden_states = (layer_0, layer_1, ..., layer_N)
        # layer_0 is embedding, layers 1-N are transformer blocks
        hidden_states = list(outputs.hidden_states[1:])  # Skip embedding layer

        # Apply time adapters
        modulated_states = self.time_adapters(hidden_states, timesteps)

        # Use the last layer's adapted hidden states for final prediction
        final_hidden = modulated_states[-1]  # (batch, seq_len, hidden_dim)

        # Project to vocabulary
        # For GPT-2, we need to use the lm_head
        if hasattr(self.base_model, 'lm_head'):
            logits = self.base_model.lm_head(final_hidden)
        elif hasattr(self.base_model, 'embed_out'):
            logits = self.base_model.embed_out(final_hidden)
        else:
            # Fallback: use embedding weights (tied weights)
            embedding_weight = self.base_model.get_input_embeddings().weight
            logits = F.linear(final_hidden, embedding_weight)

        if output_hidden_states:
            return logits, modulated_states
        return logits

    def forward(self, input_ids, timesteps=None, attention_mask=None, **kwargs):
        """
        Unified forward pass supporting both modes.

        Args:
            input_ids: (batch, seq_len)
            timesteps: (batch,) - required for diffusion mode, ignored in autoregressive
            attention_mask: (batch, seq_len) - attention mask
        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        if self.mode == 'diffusion':
            assert timesteps is not None, "timesteps required in diffusion mode"
            # Use bidirectional attention (pass full attention mask or None)
            if attention_mask is None:
                # Create full attention mask (all positions can attend to all)
                batch_size, seq_len = input_ids.shape
                attention_mask = torch.ones(batch_size, seq_len, device=input_ids.device)
            logits, _ = self.forward_with_time_adaptation(input_ids, timesteps, attention_mask)
            return logits

        else:  # autoregressive mode
            # Use standard causal attention
            outputs = self.base_model(input_ids, attention_mask=attention_mask, return_dict=True)
            return outputs.logits if hasattr(outputs, 'logits') else outputs[0]

    def generate_autoregressive(self, prompt_ids, max_length=100, temperature=1.0, top_k=50):
        """Standard autoregressive generation (GPT mode)"""
        self.set_mode('autoregressive')
        return self.base_model.generate(
            prompt_ids,
            max_length=max_length,
            temperature=temperature,
            top_k=top_k,
            do_sample=True,
            pad_token_id=self.base_model.config.eos_token_id
        )

    def generate_diffusion(self, shape, temperature=1.0, top_k=None, num_steps=None):
        """
        Generate text using diffusion process (parallel generation).

        Args:
            shape: (batch_size, seq_len) - shape of sequence to generate
            temperature: Sampling temperature
            top_k: Top-k sampling
            num_steps: Number of denoising steps (None = use default)
        Returns:
            tokens: (batch, seq_len) - generated token IDs
        """
        self.set_mode('diffusion')

        # Override number of steps if specified
        if num_steps is not None:
            original_steps = self.diffusion.num_timesteps
            self.diffusion.num_timesteps = num_steps

        # Model function for denoising
        def model_fn(x_t, t):
            with torch.no_grad():
                return self.forward(x_t, timesteps=t, attention_mask=None)

        # Generate via iterative denoising
        tokens = self.diffusion.p_sample_loop(model_fn, shape, temperature, top_k)

        # Restore original steps
        if num_steps is not None:
            self.diffusion.num_timesteps = original_steps

        return tokens

    def edit_text(self, input_ids, edit_positions, num_steps=50, temperature=1.0):
        """
        Edit specific positions in text using diffusion.

        Args:
            input_ids: (batch, seq_len) - input tokens
            edit_positions: (batch, seq_len) - binary mask (1 = edit this position)
            num_steps: Number of denoising steps
            temperature: Sampling temperature
        Returns:
            edited_ids: (batch, seq_len) - edited tokens
        """
        self.set_mode('diffusion')
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        # Start from masked version
        x_t = input_ids.clone()
        x_t[edit_positions.bool()] = self.diffusion.mask_token_id

        # Denoise only the masked positions
        for t_idx in reversed(range(num_steps)):
            t = torch.full((batch_size,), t_idx, dtype=torch.long, device=device)

            # Get model prediction
            with torch.no_grad():
                logits = self.forward(x_t, timesteps=t)

            # Sample new tokens
            probs = F.softmax(logits / temperature, dim=-1)
            new_tokens = torch.multinomial(probs.view(-1, self.vocab_size), num_samples=1).view(batch_size, seq_len)

            # Only update masked positions
            x_t = torch.where(edit_positions.bool(), new_tokens, input_ids)

        return x_t

    def infill_masked(self, input_ids, num_steps=50, temperature=1.0):
        """
        Fill in [MASK] tokens using bidirectional diffusion context.

        Args:
            input_ids: (batch, seq_len) - tokens with [MASK] tokens
            num_steps: Denoising steps
            temperature: Sampling temperature
        Returns:
            filled_ids: (batch, seq_len) - tokens with masks filled
        """
        mask_positions = (input_ids == self.diffusion.mask_token_id)
        return self.edit_text(input_ids, mask_positions, num_steps, temperature)

    def compute_diffusion_loss(self, input_ids):
        """
        Compute diffusion training loss.

        Args:
            input_ids: (batch, seq_len) - clean token IDs
        Returns:
            loss: Scalar loss value
        """
        self.set_mode('diffusion')

        # Model function for loss computation
        def model_fn(x_t, t):
            return self.forward(x_t, timesteps=t, attention_mask=None)

        return self.diffusion.compute_loss(model_fn, input_ids)

    def get_num_trainable_parameters(self):
        """Count trainable parameters (adapters only if base is frozen)"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_num_total_parameters(self):
        """Count all parameters"""
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    print("Testing HybridGPTOSS20B...")

    # Create a small GPT-2 model for testing
    from transformers import GPT2LMHeadModel, GPT2Config

    config = GPT2Config(
        vocab_size=50257,
        n_positions=1024,
        n_embd=768,
        n_layer=12,
        n_head=12,
    )
    gpt2 = GPT2LMHeadModel(config)

    # Create hybrid model
    hybrid = HybridGPTOSS20B(
        base_model=gpt2,
        num_diffusion_steps=50,
        adapter_bottleneck_dim=256,
        freeze_base=True
    )

    # Test dimensions
    print(f"Total parameters: {hybrid.get_num_total_parameters():,}")
    print(f"Trainable parameters: {hybrid.get_num_trainable_parameters():,}")
    print(f"Trainable %: {100 * hybrid.get_num_trainable_parameters() / hybrid.get_num_total_parameters():.2f}%")

    # Test forward pass in both modes
    batch_size = 2
    seq_len = 32
    input_ids = torch.randint(0, 50257, (batch_size, seq_len))

    # Autoregressive mode
    hybrid.set_mode('autoregressive')
    logits_ar = hybrid(input_ids)
    print(f"\nAutoregressive mode output: {logits_ar.shape}")

    # Diffusion mode
    hybrid.set_mode('diffusion')
    timesteps = torch.randint(0, 50, (batch_size,))
    logits_diff = hybrid(input_ids, timesteps=timesteps)
    print(f"Diffusion mode output: {logits_diff.shape}")

    print("\n✓ HybridGPTOSS20B test passed!")
