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

Each run trains with Adam (learning rate 0.001, batch size 8) and is evaluated on the 10,000 characters that follow the training text, which the model never sees during training. A model that guesses uniformly scores 27.

**One million training characters, 5 epochs** (`python train.py --train-chars 1000000 --epochs 5`):

| Seed | Final training loss | Held-out perplexity |
|---|---|---|
| 0 | 1.754 | 5.23 |
| 1 | 1.740 | 5.08 |
| 2 | 1.736 | 5.12 |

**Default: 90,000 training characters, 10 epochs** (`python train.py`):

| Seed | Final training loss | Held-out perplexity |
|---|---|---|
| 0 | 1.831 | 8.96 |
| 1 | 1.809 | 8.70 |
| 2 | 1.793 | 8.94 |

Perplexity is `exp` of the average negative log-probability per character, so 5.1 means the model is about as uncertain as a fair choice among five characters.

The same 38,811-parameter model goes from about 8.9 to about 5.1 with eleven times more training text. On the small set the training loss corresponds to a perplexity near 6.1 while held-out perplexity is near 8.9, so the model was fitting its few dozen paragraphs more than the language. Numbers can differ in the second decimal place between machines.

## Run it

```bash
pip install -r requirements.txt
python train.py                 # downloads text8 (31 MB) on first run
python evaluate.py --checkpoint checkpoint.pt
```

The default run takes under a minute on a laptop CPU, and the one-million-character run a few minutes. Useful options:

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
