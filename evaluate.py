"""
evaluate.py
===========
Score held-out text with a trained model and report perplexity.

Every character is predicted from the characters before it. The model sees at
most max_len - 1 characters of context, so each prediction uses a sliding
window that ends just before the character being scored.

Run:
    python evaluate.py --checkpoint checkpoint.pt
"""

import argparse
import math

import torch

from data import CHAR_TO_ID, START_CHAR, VOCAB, encode, load_text8, split_text
from model import CharTransformerLM


@torch.no_grad()
def total_log_prob(model, text, context="", batch_size=512):
    """Sum of log P(text[i] | context + text[:i]) over every character of text."""
    model.eval()
    device = next(model.parameters()).device
    window = model.max_len - 1
    full = context + text
    offset = len(context)

    total = 0.0
    batch_inputs, batch_targets = [], []

    def flush():
        nonlocal total
        if not batch_inputs:
            return
        inputs = torch.tensor(batch_inputs, dtype=torch.long, device=device)
        targets = torch.tensor(batch_targets, dtype=torch.long, device=device)
        log_probs = model(inputs)[:, -1]
        total += log_probs.gather(1, targets.unsqueeze(1)).sum().item()
        batch_inputs.clear()
        batch_targets.clear()

    for i in range(offset, len(full)):
        recent = full[max(0, i - window):i]
        input_ids = encode(START_CHAR + recent)
        # Windows shorter than the rest (only at the very start) go through alone.
        if batch_inputs and len(input_ids) != len(batch_inputs[0]):
            flush()
        batch_inputs.append(input_ids)
        batch_targets.append(CHAR_TO_ID[full[i]])
        if len(batch_inputs) == batch_size:
            flush()
    flush()
    return total


def perplexity(model, text, context=""):
    log_prob = total_log_prob(model, text, context)
    return math.exp(-log_prob / len(text))


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device)
    model = CharTransformerLM(vocab_size=len(VOCAB), **checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device), checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoint.pt")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    model, checkpoint = load_checkpoint(args.checkpoint)
    text = load_text8(args.data_dir)
    train_text, val_text = split_text(text, checkpoint["train_chars"], checkpoint["val_chars"])

    context = train_text[-(model.max_len - 1):]
    ppl = perplexity(model, val_text, context)
    print(f"Held-out characters : {len(val_text):,}")
    print(f"Perplexity          : {ppl:.3f}")
    print(f"Uniform baseline    : {len(VOCAB)}")


if __name__ == "__main__":
    main()
