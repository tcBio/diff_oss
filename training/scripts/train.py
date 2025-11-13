#!/usr/bin/env python3
"""
Training script for hybrid diffusion-transformer adapters

Simple training loop for getting started. Supports single GPU training.
"""

import torch
import torch.nn as nn
import argparse
import os
import sys
from pathlib import Path
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import HybridGPTOSS20B
from transformers import GPT2LMHeadModel, GPT2Tokenizer, AdamW, get_linear_schedule_with_warmup
from torch.utils.data import DataLoader, Dataset


class SimpleTextDataset(Dataset):
    """Simple dataset for quick testing"""
    def __init__(self, tokenizer, num_samples=1000, seq_len=128):
        self.tokenizer = tokenizer
        self.num_samples = num_samples
        self.seq_len = seq_len

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Generate random tokens for testing
        return torch.randint(0, self.tokenizer.vocab_size, (self.seq_len,))


def train(args):
    """Main training function"""

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load base model and tokenizer
    print(f"Loading base model: {args.base_model}")
    tokenizer = GPT2Tokenizer.from_pretrained(args.base_model)
    base_model = GPT2LMHeadModel.from_pretrained(args.base_model)

    # Create hybrid model
    print("Creating hybrid model...")
    model = HybridGPTOSS20B(
        base_model=base_model,
        num_diffusion_steps=args.num_diffusion_steps,
        adapter_bottleneck_dim=args.adapter_dim,
        freeze_base=True
    )
    model.to(device)

    print(f"Total parameters: {model.get_num_total_parameters():,}")
    print(f"Trainable parameters: {model.get_num_trainable_parameters():,}")
    print(f"Trainable %: {100 * model.get_num_trainable_parameters() / model.get_num_total_parameters():.2f}%")

    # Create dataset
    print("Creating dataset...")
    dataset = SimpleTextDataset(tokenizer, num_samples=args.num_samples, seq_len=args.seq_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # Setup optimizer
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )

    # Setup scheduler
    total_steps = len(dataloader) * args.num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    # Training loop
    print(f"\nStarting training for {args.num_epochs} epochs...")
    model.train()

    global_step = 0
    for epoch in range(args.num_epochs):
        epoch_loss = 0.0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.num_epochs}")

        for batch in progress_bar:
            batch = batch.to(device)

            # Compute loss
            loss = model.compute_diffusion_loss(batch)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()

            # Track metrics
            epoch_loss += loss.item()
            global_step += 1

            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'avg_loss': f"{epoch_loss / (progress_bar.n + 1):.4f}"
            })

        # Epoch summary
        avg_epoch_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch + 1} - Average Loss: {avg_epoch_loss:.4f}")

        # Save checkpoint
        if args.output_dir and (epoch + 1) % args.save_every == 0:
            checkpoint_path = Path(args.output_dir) / f"checkpoint_epoch_{epoch + 1}.pt"
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_epoch_loss,
            }, checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}")

    # Save final model
    if args.output_dir:
        final_path = Path(args.output_dir) / "final_model.pt"
        final_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), final_path)
        print(f"\nTraining complete! Final model saved to {final_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train hybrid diffusion-transformer")

    # Model args
    parser.add_argument("--base-model", type=str, default="gpt2", help="Base model name or path")
    parser.add_argument("--adapter-dim", type=int, default=256, help="Adapter bottleneck dimension")
    parser.add_argument("--num-diffusion-steps", type=int, default=50, help="Number of diffusion timesteps")

    # Training args
    parser.add_argument("--num-epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping")

    # Data args
    parser.add_argument("--num-samples", type=int, default=10000, help="Number of training samples")
    parser.add_argument("--seq-len", type=int, default=128, help="Sequence length")

    # Output args
    parser.add_argument("--output-dir", type=str, default="checkpoints", help="Output directory")
    parser.add_argument("--save-every", type=int, default=1, help="Save checkpoint every N epochs")

    args = parser.parse_args()
    train(args)
