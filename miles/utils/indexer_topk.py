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

# Train data holds rice samples as uint8 blobs here and int32 samples in INT32_COLUMN. A batch that
# mixes both has both columns, and each sample's entry is empty in the column it does not use.
RICE_COLUMN = "rollout_indexer_topk_rice"
INT32_COLUMN = "rollout_indexer_topk"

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
        """int32 rows of the ``[start, end)`` ``layers`` and ``tokens`` ranges (default: all).

        On one thread: every trainer rank of a node decodes at once, and the codec's parallel
        kernels would each take all of the node's cores.
        """
        return _rice().decode(self.blob, layers=layers, tokens=tokens, parallel=False)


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


def to_train_columns(samples: list[IndexerTopkRows]) -> dict[str, list[np.ndarray]]:
    """The samples' train-data columns: each sample keeps the format its response came in.

    SGLang sends a request as int32 when rice refuses its rows. Decoding the batch's other samples to
    match would cost every sample's raw size, about 10x its blob.
    """
    is_rice = [isinstance(rows, IndexerRiceRows) for rows in samples]
    columns = {}
    if any(is_rice):
        no_blob = np.empty(0, dtype=np.uint8)
        columns[RICE_COLUMN] = [rows.blob if rice else no_blob for rows, rice in zip(samples, is_rice, strict=True)]
    if not all(is_rice):
        columns[INT32_COLUMN] = [
            np.empty((0, *rows.shape[1:]), dtype=np.int32) if rice else rows
            for rows, rice in zip(samples, is_rice, strict=True)
        ]
    return columns


def from_train_columns(*, blobs: list[np.ndarray], int32_rows: list[np.ndarray] | None) -> list[IndexerTopkRows]:
    """The samples ``to_train_columns`` wrote, from its rice column and its int32 column if there is one."""
    if int32_rows is None:
        return [IndexerRiceRows(blob) for blob in blobs]
    return [IndexerRiceRows(blob) if len(blob) else rows for blob, rows in zip(blobs, int32_rows, strict=True)]


def _decode_int32(payload: str, num_tokens: int, num_layers: int) -> np.ndarray:
    """Raw int32 rows, whose topk is recovered from the payload length."""
    flat = np.frombuffer(pybase64.b64decode(payload, validate=True), dtype=np.int32)
    if num_tokens <= 0:
        return np.empty((0, num_layers, 0), dtype=np.int32)
    return flat.reshape(num_tokens, num_layers, flat.size // (num_tokens * num_layers))
