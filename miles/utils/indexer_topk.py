"""Decode SGLang's indexer top-k payloads for rollout indexer replay.

SGLang returns raw int32 rows by default and, with ``--sglang-indexer-topk-encoding rice``,
an ``indexer-rice-v2`` blob (``sglang.srt.state_capturer.indexer_rice``): each row's ids as
a sorted set, every token coded alone. Rollout keeps a rice payload coded, as
``IndexerRiceRows``, and the trainer decodes it.
"""

import functools
from dataclasses import dataclass

import numpy as np
import pybase64

# The train-data column of a batch whose samples are all rice: one uint8 blob per sample.
RICE_COLUMN = "rollout_indexer_topk_rice"

# base64 of the blob's magic b"IXRC"; a base64 int32 payload starts with token 0's
# first id, which is 0 or -1.
_RICE_B64_PREFIX = "SVhSQw"


def _rice():
    # Only a rice payload needs SGLang's codec, so Miles also runs where SGLang is absent.
    try:
        from sglang.srt.state_capturer import indexer_rice
    except ImportError as exc:
        raise ImportError(
            "a rice indexer_topk payload needs SGLang's codec (sglang.srt.state_capturer.indexer_rice)"
        ) from exc
    return indexer_rice


@dataclass(frozen=True, eq=False)
class IndexerRiceRows:
    """Rice-coded ``[num_tokens, num_layers, topk]`` rows standing in for the int32 array.

    ``len``, ``shape``, token slices and -1 padding work on the blob without decoding it;
    ``decode`` gives the rows with each row's ids sorted, the set replay needs.
    """

    blob: np.ndarray  # uint8

    @functools.cached_property
    def shape(self) -> tuple[int, int, int]:
        info = _rice().parse(self.blob)
        return (info.num_tokens, info.num_layers, info.topk)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, tokens: slice) -> "IndexerRiceRows":
        start, stop, step = tokens.indices(len(self))
        if step != 1:
            raise ValueError(f"indexer rice rows take contiguous token slices, got step {step}")
        return IndexerRiceRows(_rice().slice_tokens(self.blob, start, max(start, stop)))

    def padded(self, num_tokens: int) -> "IndexerRiceRows":
        """These rows, then ``num_tokens`` tokens no forward ran, which decode as -1 rows."""
        return IndexerRiceRows(_rice().append_padding(self.blob, num_tokens))

    def decode(self, *, layers: tuple[int, int] | None = None, tokens: tuple[int, int] | None = None) -> np.ndarray:
        """int32 rows of the ``[start, end)`` ``layers`` and ``tokens`` ranges (default: all)."""
        return _rice().decode(self.blob, layers=layers, tokens=tokens)


IndexerTopkRows = np.ndarray | IndexerRiceRows


def decode_indexer_topk(payload: str, *, num_tokens: int, num_layers: int) -> IndexerTopkRows:
    """Rows of a response's ``meta_info["indexer_topk"]``: int32, or kept coded when rice."""
    if payload.startswith(_RICE_B64_PREFIX):
        rows = IndexerRiceRows(np.frombuffer(pybase64.b64decode(payload, validate=True), dtype=np.uint8))
    else:
        rows = _decode_int32(payload, num_tokens, num_layers)
    if tuple(rows.shape[:2]) != (num_tokens, num_layers):
        raise ValueError(f"indexer_topk rows {rows.shape} do not match ({num_tokens}, {num_layers}, topk)")
    return rows


def pad_indexer_topk(rows: IndexerTopkRows, num_tokens: int) -> IndexerTopkRows:
    """``rows`` followed by ``num_tokens`` -1 rows: tokens no forward ran."""
    if isinstance(rows, IndexerRiceRows):
        return rows.padded(num_tokens)
    return np.concatenate((rows, np.full((num_tokens, *rows.shape[1:]), -1, dtype=rows.dtype)))


def is_rice_column(column: list) -> bool:
    return bool(column) and isinstance(column[0], IndexerRiceRows)


def decode_to_int32(rows: IndexerTopkRows) -> np.ndarray:
    return rows.decode() if isinstance(rows, IndexerRiceRows) else rows


def _decode_int32(payload: str, num_tokens: int, num_layers: int) -> np.ndarray:
    """Raw int32 rows, whose topk is recovered from the payload length."""
    flat = np.frombuffer(pybase64.b64decode(payload, validate=True), dtype=np.int32)
    if num_tokens <= 0:
        return np.empty((0, num_layers, 0), dtype=np.int32)
    return flat.reshape(num_tokens, num_layers, flat.size // (num_tokens * num_layers))
