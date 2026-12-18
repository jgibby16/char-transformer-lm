# char-transformer-lm

A character-level Transformer language model written from scratch in PyTorch. The attention, causal mask, positional embeddings and training loop are implemented directly, without `torch.nn.Transformer` or `torch.nn.MultiheadAttention`.

The model reads text one character at a time and predicts the next character. It is trained on [text8](http://mattmahoney.net/dc/textdata.html), a cleaned Wikipedia sample with a 27-character vocabulary (lowercase letters and space).

## Model

| | |
|---|---|
| Architecture | Decoder-only Transformer, single-head causal self-attention |
| Layers | 2 |
| Embedding size | 64 (queries and keys projected to 32) |
| Positions | Learned, 32-character context |
| Parameters | 38,811 |

Each block applies masked self-attention, adds the result back to its input, then applies a two-layer feed-forward network with a second residual connection. There is no layer normalization or dropout; this is the smallest version that trains.

## Results

Trained on the first 90,000 characters of text8 for 10 epochs (Adam, learning rate 0.001, batch size 8) and evaluated on the next 10,000 characters, which the model never sees during training.

| Seed | Final training loss | Held-out perplexity |
|---|---|---|
| 0 | 1.833 | 8.93 |
| 1 | 1.807 | 8.61 |
| 2 | 1.793 | 9.01 |

A model that guesses uniformly scores 27. Perplexity is `exp` of the average negative log-probability per character, so 8.8 means the model is about as uncertain as a fair choice among nine characters.

The training loss corresponds to a perplexity near 6.1, so the gap to the held-out number is mostly the small training set: 90,000 characters is a few dozen Wikipedia paragraphs. Training on more of text8 (`--train-chars`) should narrow it.

## Run it

```bash
pip install -r requirements.txt
python train.py                 # downloads text8 (31 MB) on first run
python evaluate.py --checkpoint checkpoint.pt
```

Training takes under a minute on a laptop CPU. Useful options:

```bash
python train.py --seed 1
python train.py --train-chars 1000000 --epochs 5
python train.py --d-model 128 --d-attn 64 --num-layers 4
```

## How evaluation works

Each held-out character is predicted from the characters before it. The model has a 32-position context, so every prediction uses a sliding window of the previous 31 characters, with a start character in front. The first held-out characters are given the end of the training text as context.

Two properties are worth checking in any language model, and both hold here:

- **Causality.** Changing a later character does not change the predictions for earlier positions.
- **Normalization.** The predicted probabilities over the 27 characters sum to 1 at every position.

## Files

| File | Purpose |
|---|---|
| `model.py` | Attention block and language model |
| `data.py` | Downloads text8, splits it and encodes characters |
| `train.py` | Training loop, seeding and checkpointing |
| `evaluate.py` | Held-out log-probability and perplexity |

## License

MIT. See [LICENSE](LICENSE). text8 is distributed separately by its author and is not included in this repository.
