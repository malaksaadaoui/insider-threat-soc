"""
Vocabulary builder for API-call sequence strings.

Builds a token-to-index mapping from training-split sequences only,
reserving index 0 for '<PAD>' and index 1 for '<UNK>'.
"""

import json
from collections import Counter


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_ID = 0
UNK_ID = 1


def build_vocab(
    sequences: list[str],
    max_vocab_size: int = 10000,
) -> dict[str, int]:
    """
    Build a token-to-index vocabulary from a list of API-call sequence strings.

    - Splits each sequence string on whitespace.
    - Counts token frequencies across all sequences.
    - Keeps the top ``max_vocab_size - 2`` most frequent tokens.
    - Always reserves index 0 for ``'<PAD>'`` and index 1 for ``'<UNK>'``.
    - Should be called on the training split only to prevent test-set leakage.

    Args:
        sequences:      List of raw API-call strings (one string per sample).
        max_vocab_size: Maximum vocabulary size including PAD and UNK tokens.

    Returns:
        A ``{token: index}`` dict.  ``'<PAD>'`` → 0, ``'<UNK>'`` → 1,
        most-frequent tokens start at index 2.
    """
    counts: Counter = Counter()
    for seq in sequences:
        tokens = seq.split()
        counts.update(tokens)

    # Keep at most (max_vocab_size - 2) regular tokens; most frequent first.
    n_regular = max_vocab_size - 2
    most_common = counts.most_common(n_regular)

    vocab: dict[str, int] = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    for idx, (token, _freq) in enumerate(most_common, start=2):
        vocab[token] = idx

    return vocab


def save_vocab(vocab: dict[str, int], path: str) -> None:
    """Save a vocab dict to a JSON file at *path*."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(vocab, fh, indent=2, ensure_ascii=False)


def load_vocab(path: str) -> dict[str, int]:
    """Load a vocab dict from a JSON file previously written by :func:`save_vocab`."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    # JSON keys are always strings; values are ints — no conversion needed.
    return data
