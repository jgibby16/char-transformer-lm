"""
train.py
========
Train the character-level Transformer on text8 and report held-out perplexity.

Run:
    python train.py
    python train.py --epochs 20 --d-model 128 --num-layers 4
"""

import argparse
import random

import numpy as np
import torch
import torch.nn as nn
from torch import optim

from data import VOCAB, load_text8, make_chunks, split_text
from evaluate import perplexity
from model import CharTransformerLM


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(model, inputs, targets, epochs, batch_size, lr, device):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fnc = nn.NLLLoss()
    vocab_size = len(VOCAB)

    for epoch in range(epochs):
        model.train()
        loss_this_epoch = 0.0
        num_batches = 0

        for ind in range(0, len(inputs), batch_size):
            batch_inputs = torch.LongTensor(inputs[ind:ind + batch_size]).to(device)
            batch_targets = torch.LongTensor(targets[ind:ind + batch_size]).to(device)

            log_probs = model(batch_inputs)
            loss = loss_fnc(log_probs.view(-1, vocab_size), batch_targets.view(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_this_epoch += loss.item()
            num_batches += 1

        print(
            "Epoch", epoch + 1,
            "Loss:", round(loss_this_epoch / num_batches, 4)
        )
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--train-chars", type=int, default=90_000)
    parser.add_argument("--val-chars", type=int, default=10_000)
    parser.add_argument("--chunk-len", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--d-attn", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", default="checkpoint.pt")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    text = load_text8(args.data_dir)
    train_text, val_text = split_text(text, args.train_chars, args.val_chars)
    inputs, targets = make_chunks(train_text, args.chunk_len)
    print(f"Training on {len(train_text):,} characters ({len(inputs):,} chunks), device {device}")

    config = dict(max_len=args.chunk_len, d_model=args.d_model, d_attn=args.d_attn, num_layers=args.num_layers)
    model = CharTransformerLM(vocab_size=len(VOCAB), **config).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    train(model, inputs, targets, args.epochs, args.batch_size, args.lr, device)

    context = train_text[-(args.chunk_len - 1):]
    ppl = perplexity(model, val_text, context)
    print(f"Held-out perplexity on {len(val_text):,} characters: {ppl:.3f} (uniform baseline: {len(VOCAB)})")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": config,
            "train_chars": args.train_chars,
            "val_chars": args.val_chars,
            "seed": args.seed,
            "perplexity": ppl,
        },
        args.checkpoint,
    )
    print(f"Saved {args.checkpoint}")


if __name__ == "__main__":
    main()
