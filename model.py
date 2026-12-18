"""
model.py
========
A small decoder-only Transformer for character-level language modeling,
written without torch.nn.Transformer or torch.nn.MultiheadAttention.
"""

import torch
import torch.nn as nn


class CausalAttentionBlock(nn.Module):
    """Single-head causal self-attention followed by a feed-forward layer.

    Both sub-layers have a residual connection. Queries and keys are projected
    to d_attn dimensions; values stay at d_model so they can be added back to
    the input.
    """

    def __init__(self, d_model, d_attn):
        super().__init__()

        self.d_attn = d_attn

        self.wq = nn.Linear(d_model, d_attn)
        self.wk = nn.Linear(d_model, d_attn)
        self.wv = nn.Linear(d_model, d_model)

        self.softmax = nn.Softmax(dim=-1)

        self.ff1 = nn.Linear(d_model, d_model)
        self.relu = nn.ReLU()
        self.ff2 = nn.Linear(d_model, d_model)

    def forward(self, input_vecs):
        q = self.wq(input_vecs)
        k = self.wk(input_vecs)
        v = self.wv(input_vecs)

        scores = torch.matmul(q, torch.transpose(k, -2, -1)) / (self.d_attn ** 0.5)

        # Position t may only attend to positions <= t.
        T = input_vecs.shape[-2]
        mask = torch.tril(torch.ones(T, T, device=input_vecs.device))
        scores = scores.masked_fill(mask == 0, float('-inf'))

        a = self.softmax(scores)
        x = torch.matmul(a, v)
        x = input_vecs + x

        ff = self.ff2(self.relu(self.ff1(x)))

        output = x + ff

        return output, a


class CharTransformerLM(nn.Module):
    """Token embedding + learned positions -> N attention blocks -> log-probs."""

    def __init__(self, vocab_size, max_len, d_model, d_attn, num_layers):
        super().__init__()

        self.max_len = max_len

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)

        self.layers = nn.ModuleList(
            [CausalAttentionBlock(d_model, d_attn) for _ in range(num_layers)]
        )
        self.output_layer = nn.Linear(d_model, vocab_size)
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(self, indices, return_attention=False):
        """indices: LongTensor [batch, seq_len]. Returns log-probs [batch, seq_len, vocab]."""
        B, T = indices.shape
        x = self.embedding(indices)

        pos = torch.arange(T, device=indices.device)
        pos = pos.view(1, T)
        pos = pos.expand(B, T)

        x = x + self.pos_emb(pos)

        attention_maps = []
        for layer in self.layers:
            x, attention = layer(x)
            attention_maps.append(attention)

        logits = self.output_layer(x)
        log_probs = self.log_softmax(logits)

        if return_attention:
            return log_probs, attention_maps
        return log_probs
