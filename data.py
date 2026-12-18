"""
data.py
=======
Download text8 and turn it into character ids.

text8 is the first 100 MB of a cleaned English Wikipedia dump: lowercase
letters and spaces only, so the vocabulary is 27 characters.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

TEXT8_URL = "http://mattmahoney.net/dc/text8.zip"
VOCAB = " abcdefghijklmnopqrstuvwxyz"
CHAR_TO_ID = {c: i for i, c in enumerate(VOCAB)}
START_CHAR = " "  # fed as the first input so position 0 has something to condition on


def load_text8(data_dir="data"):
    """Return the text8 corpus as one string, downloading it on first use."""
    path = Path(data_dir) / "text8"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {TEXT8_URL} ...")
        with urllib.request.urlopen(TEXT8_URL) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        path.write_bytes(archive.read("text8"))
    return path.read_text()


def split_text(text, train_chars, val_chars):
    """First train_chars characters for training, the next val_chars held out."""
    if train_chars + val_chars > len(text):
        raise ValueError("train_chars + val_chars is longer than the corpus")
    return text[:train_chars], text[train_chars:train_chars + val_chars]


def encode(text):
    return [CHAR_TO_ID[c] for c in text]


def make_chunks(text, chunk_len):
    """Cut text into non-overlapping chunks of chunk_len characters.

    For each chunk the target is the chunk itself and the input is the chunk
    shifted right by one, starting with START_CHAR.
    """
    inputs = []
    targets = []
    for ind in range(0, len(text), chunk_len):
        target_text = text[ind:ind + chunk_len]
        if len(target_text) != chunk_len:
            continue

        input_text = START_CHAR + target_text[:-1]

        inputs.append(encode(input_text))
        targets.append(encode(target_text))
    return inputs, targets
