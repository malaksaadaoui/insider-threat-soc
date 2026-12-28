"""
Unit tests for src/data/vocab.py

Covers:
  - build_vocab: special tokens, ordering, size limits, frequency counting
  - save_vocab / load_vocab: round-trip persistence
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data.vocab import PAD_ID, PAD_TOKEN, UNK_ID, UNK_TOKEN, build_vocab, load_vocab, save_vocab


# ---------------------------------------------------------------------------
# build_vocab
# ---------------------------------------------------------------------------


class TestBuildVocab:
    def test_pad_and_unk_always_present(self) -> None:
        vocab = build_vocab(["foo bar baz"])
        assert PAD_TOKEN in vocab
        assert UNK_TOKEN in vocab

    def test_pad_has_index_zero(self) -> None:
        vocab = build_vocab(["foo bar"])
        assert vocab[PAD_TOKEN] == PAD_ID  # 0

    def test_unk_has_index_one(self) -> None:
        vocab = build_vocab(["foo bar"])
        assert vocab[UNK_TOKEN] == UNK_ID  # 1

    def test_regular_tokens_start_at_index_two(self) -> None:
        vocab = build_vocab(["foo bar baz"])
        for token, idx in vocab.items():
            if token not in (PAD_TOKEN, UNK_TOKEN):
                assert idx >= 2

    def test_indices_are_unique(self) -> None:
        vocab = build_vocab(["a b c d e"])
        indices = list(vocab.values())
        assert len(indices) == len(set(indices))

    def test_vocabulary_size_does_not_exceed_max(self) -> None:
        # 10 distinct tokens; cap at 6 (4 regular + PAD + UNK)
        seqs = ["a b c d e f g h i j"]
        vocab = build_vocab(seqs, max_vocab_size=6)
        assert len(vocab) == 6

    def test_most_frequent_tokens_included(self) -> None:
        # "common" appears 5×, "rare" appears 1×; cap at 3 → only "common" fits besides PAD/UNK
        seqs = ["common common common common common rare"]
        vocab = build_vocab(seqs, max_vocab_size=3)
        assert "common" in vocab
        assert "rare" not in vocab

    def test_empty_sequences_produce_only_special_tokens(self) -> None:
        vocab = build_vocab([])
        assert set(vocab.keys()) == {PAD_TOKEN, UNK_TOKEN}

    def test_sequences_with_only_whitespace_produce_only_special_tokens(self) -> None:
        vocab = build_vocab(["   ", "\t", ""])
        assert set(vocab.keys()) == {PAD_TOKEN, UNK_TOKEN}

    def test_single_sequence_all_tokens_included_within_limit(self) -> None:
        vocab = build_vocab(["alpha beta gamma"], max_vocab_size=10000)
        assert "alpha" in vocab
        assert "beta" in vocab
        assert "gamma" in vocab

    def test_frequency_order_respected(self) -> None:
        # "z" appears 3×, "a" appears 1×; with max_vocab_size=3, only "z" fits
        seqs = ["z z z a"]
        vocab = build_vocab(seqs, max_vocab_size=3)
        assert "z" in vocab
        assert "a" not in vocab

    def test_multiple_sequences_frequencies_aggregated(self) -> None:
        # Across two sequences "tok" appears 4× total; "other" appears 1×
        seqs = ["tok tok", "tok tok other"]
        vocab = build_vocab(seqs, max_vocab_size=3)
        assert "tok" in vocab
        assert "other" not in vocab

    def test_max_vocab_size_two_produces_only_special_tokens(self) -> None:
        vocab = build_vocab(["foo bar baz"], max_vocab_size=2)
        assert set(vocab.keys()) == {PAD_TOKEN, UNK_TOKEN}

    def test_returned_type_is_dict_str_int(self) -> None:
        vocab = build_vocab(["foo bar"])
        assert isinstance(vocab, dict)
        for k, v in vocab.items():
            assert isinstance(k, str)
            assert isinstance(v, int)


# ---------------------------------------------------------------------------
# save_vocab / load_vocab
# ---------------------------------------------------------------------------


class TestSaveLoadVocab:
    def test_round_trip_preserves_all_entries(self, tmp_path: Path) -> None:
        vocab = build_vocab(["one two three four five"])
        path = str(tmp_path / "vocab.json")
        save_vocab(vocab, path)
        loaded = load_vocab(path)
        assert loaded == vocab

    def test_saved_file_is_valid_json(self, tmp_path: Path) -> None:
        vocab = build_vocab(["hello world"])
        path = str(tmp_path / "vocab.json")
        save_vocab(vocab, path)
        with open(path, encoding="utf-8") as fh:
            parsed = json.load(fh)
        assert isinstance(parsed, dict)

    def test_load_returns_dict_str_int(self, tmp_path: Path) -> None:
        vocab = build_vocab(["foo bar baz"])
        path = str(tmp_path / "vocab.json")
        save_vocab(vocab, path)
        loaded = load_vocab(path)
        for k, v in loaded.items():
            assert isinstance(k, str)
            assert isinstance(v, int)

    def test_pad_and_unk_survive_round_trip(self, tmp_path: Path) -> None:
        vocab = build_vocab(["some tokens here"])
        path = str(tmp_path / "vocab.json")
        save_vocab(vocab, path)
        loaded = load_vocab(path)
        assert loaded[PAD_TOKEN] == PAD_ID
        assert loaded[UNK_TOKEN] == UNK_ID

    def test_load_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_vocab(str(tmp_path / "nonexistent.json"))
