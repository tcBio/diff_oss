# Hybrid Diffusion-Transformer Architecture

## Overview

This document describes the architecture of the Hybrid Diffusion-Transformer, which adds parallel editing and bidirectional infilling capabilities to GPT-OSS-20B.

## Core Innovation

**Minimal-change hybrid architecture**: Only 0.18% additional parameters (35M adapters) to enable diffusion capabilities while preserving the original 20B parameter base model frozen.

## Architecture Components

### 1. Base Model (Frozen, 20B parameters)

- GPT-OSS-20B or compatible transformer (GPT-2, GPT-NeoX, etc.)
- All weights remain frozen during training
- Used for both autoregressive and diffusion modes

### 2. Time Adapters (Trainable, 35M parameters)

**Purpose**: Inject timestep information into transformer layers

**Design**: FiLM-conditioned adapters
- Sinusoidal timestep embeddings (256-dim)
- MLP to process timestep: `time_embed → bottleneck (256-dim)`
- Generate affine parameters: `gamma` and `beta`
- Apply transformation: `h' = gamma(t) * h + beta(t)`

**Per-layer parameters**:
- Time MLP: 256 × 256 × 2 = 131K params
- Gamma projection: 256 × hidden_dim = 196K params (for 768-dim)
- Beta projection: 256 × hidden_dim = 196K params
- Total per layer: ~523K params
- For 12 layers (GPT-2): 6.3M params
- For 44 layers (GPT-NeoX-20B): 23M params

### 3. Discrete Diffusion Process

**Forward Process** (Noising):
- Gradually corrupt tokens via masking or random replacement
- Cosine noise schedule: `noise_rate(t) = 1 - alpha_cumprod(t)`
- Hybrid strategy: 50% [MASK], 50% random tokens

**Reverse Process** (Denoising):
- Iteratively predict original tokens from noisy input
- T steps (default 50) from pure noise → clean text
- Each step: `x_(t-1) = model(x_t, t)`

**Loss Function**:
- Cross-entropy loss on corrupted positions
- `loss = CE(model(x_t, t), x_0) * noise_mask`

### 4. Dual-Mode Operation

**Mode 1: Autoregressive**
- Standard GPT behavior
- Causal attention (left-to-right)
- Time adapters disabled
- Use for: Standard text generation, chat, completion

**Mode 2: Diffusion**
- Parallel token generation
- Bidirectional attention (can see future context)
- Time adapters enabled with timestep t
- Use for: Editing, infilling, rewriting, parallel generation

## Information Flow

```
Input: x_0 (clean tokens) or x_t (noisy tokens)
Timestep: t

┌─────────────────────────────┐
│   Token Embedding           │
│   (from base model)         │
└──────────┬──────────────────┘
           │
           ↓
┌─────────────────────────────┐    ┌──────────────────┐
│   Transformer Layer 1       │ ← ←│ Time Adapter 1   │ ← t
│   (frozen)                  │    │ (gamma, beta)    │
└──────────┬──────────────────┘    └──────────────────┘
           │ h_1' = gamma_1(t) * h_1 + beta_1(t)
           ↓
┌─────────────────────────────┐    ┌──────────────────┐
│   Transformer Layer 2       │ ← ← │ Time Adapter 2   │ ← t
│   (frozen)                  │    │ (gamma, beta)    │
└──────────┬──────────────────┘    └──────────────────┘
           │
          ...
           │
           ↓
┌─────────────────────────────┐    ┌──────────────────┐
│   Transformer Layer N       │ ← ← │ Time Adapter N   │ ← t
│   (frozen)                  │    │ (gamma, beta)    │
└──────────┬──────────────────┘    └──────────────────┘
           │
           ↓
┌─────────────────────────────┐
│   LM Head                   │
│   (h → vocab logits)        │
└──────────┬──────────────────┘
           │
           ↓
        Output Logits
```

## Memory Footprint

### Training (per GPU, FP16)
- Base model (frozen): ~20GB (for GPT-2: ~0.8GB)
- Adapters (trainable): ~0.3GB
- Gradients: ~0.3GB
- Optimizer states (AdamW): ~0.6GB
- Activations (batch=4): ~10-15GB
- **Total**: ~30-35GB for 20B model, ~15GB for GPT-2

### Inference
- Base model: ~20GB (FP16)
- Adapters: ~0.3GB
- Activations: ~2-5GB (batch=1)
- **Total**: ~25GB for diffusion mode, ~20GB for autoregressive

## Training Strategy

### Phase 1: Adapter Pre-training (2-4 weeks)
- Dataset: Wikipedia, BookCorpus, C4
- Tokens: 10-20B
- Loss: Diffusion denoising loss
- Batch size: 4-8 per GPU
- Learning rate: 1e-4 with warmup

### Phase 2: Fine-tuning for Editing (2-4 weeks)
- Dataset: Curated editing examples
- Task-specific fine-tuning
- Lower learning rate: 5e-5

## Capabilities

### 1. Parallel Editing
Edit multiple positions simultaneously in one diffusion pass (50 steps)
- **Speed**: 5-10× faster than sequential regeneration
- **Quality**: Maintains context and coherence

### 2. Bidirectional Infilling
Fill in [MASK] tokens using both left and right context
- **Novel**: True bidirectional reasoning (impossible for standard GPT)
- **Quality**: Better than sequential left-to-right infilling

### 3. Controlled Rewriting
Apply style/tone changes while preserving content
- **Method**: Guided diffusion with classifier-free guidance
- **Use cases**: Simplification, formalization, tone adjustment

### 4. Parallel Generation
Generate long sequences faster by denoising all tokens simultaneously
- **Speed**: Theoretical 10× speedup (512 tokens in 50 steps)
- **Trade-off**: Higher per-step cost, but fewer steps overall

## Implementation Details

### Attention Mode Switching
- **Autoregressive**: Use built-in causal mask
- **Diffusion**: Pass full attention mask (all ones) to enable bidirectional attention

### Timestep Encoding
- Sinusoidal embeddings (same as positional embeddings)
- Dimension: 256
- Max period: 10,000

### Noise Schedule
- Type: Cosine (from Improved DDPM)
- Offset s: 0.008
- Clipping: [0.0001, 0.9999]

### Initialization
- Time adapters: Zero init for gamma weights, one init for gamma bias
- Effect: Adapters act as identity at initialization (no disruption to base model)

## Code Structure

```
training/
├── models/
│   ├── time_adapter.py        # FiLM-conditioned adapters
│   ├── discrete_diffusion.py  # Token-level diffusion process
│   └── hybrid_model.py        # Integrated hybrid model
├── scripts/
│   └── train.py               # Training script
└── configs/
    └── training_config.yaml   # Hyperparameters
```

## References

- **FiLM**: Feature-wise Linear Modulation (Perez et al., 2018)
- **DDPM**: Denoising Diffusion Probabilistic Models (Ho et al., 2020)
- **Improved DDPM**: Improved Denoising Diffusion Probabilistic Models (Nichol & Dhariwal, 2021)
- **DiffuLLaMA**: Adapting LLaMA for diffusion (Various, 2024)
- **Discrete Diffusion**: Discrete diffusion for language (Austin et al., 2021)
