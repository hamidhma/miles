from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["replay"])

from types import SimpleNamespace

import numpy as np
import pybase64
import pytest

from miles.rollout.generate_utils.generate_endpoint_utils import get_indexer_topk_from_response
from miles.rollout.generate_utils.tool_call_utils import append_observation_tokens
from miles.utils.indexer_topk import INT32_COLUMN, RICE_COLUMN, IndexerRiceRows, from_train_columns, to_train_columns
from miles.utils.types import Sample

# DSv4 C4 layout: token p picks among (p + 1) // 4 compressed blocks.
_LAYERS, _TOPK, _RATIO = 2, 8, 4
_TOKENIZER = SimpleNamespace(decode=lambda ids: "".join(f"[{i}]" for i in ids))


def _encode_int32(values: np.ndarray) -> str:
    return pybase64.b64encode(values.astype(np.int32).tobytes()).decode("ascii")


def _count_rule_rows(num_tokens: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows = np.full((num_tokens, _LAYERS, _TOPK), -1, np.int32)
    for p in range(num_tokens):
        num_blocks = (p + 1) // _RATIO
        n = min(_TOPK, num_blocks)
        for layer in range(_LAYERS):
            rows[p, layer, :n] = rng.choice(num_blocks, n, replace=False)
    return rows


def _codec():
    # Local: an SGLang without the rice codec must fail only the rice tests, not this whole file.
    from sglang.srt.state_capturer import indexer_rice

    return indexer_rice


def _rice_payload(rows: np.ndarray) -> str:
    return pybase64.b64encode(_codec().encode(rows, 0, ratio=_RATIO).tobytes()).decode("ascii")


def _rice_rows(rows: np.ndarray) -> IndexerRiceRows:
    return IndexerRiceRows(np.frombuffer(pybase64.b64decode(_rice_payload(rows)), np.uint8))


def _sorted(rows: np.ndarray) -> np.ndarray:
    return _codec().sorted_rows(rows)


def _response_sample(rows, *, response_length: int) -> Sample:
    num_tokens = len(rows) + 1
    return Sample(
        tokens=list(range(num_tokens)),
        response_length=response_length,
        loss_mask=[1] * response_length,
        rollout_log_probs=[0.0] * response_length,
        rollout_indexer_topk=rows,
    )


def test_rice_payload_stays_coded_and_decodes_to_the_sorted_rows():
    rows = _count_rule_rows(41)
    args = SimpleNamespace(rollout_indexer_topk_num_streams=_LAYERS)
    output = {"meta_info": {"indexer_topk": _rice_payload(rows), "indexer_topk_num_layers": _LAYERS}}

    decoded = get_indexer_topk_from_response(args, output, Sample(tokens=list(range(42))))

    assert isinstance(decoded, IndexerRiceRows) and decoded.shape == rows.shape
    np.testing.assert_array_equal(decoded.decode(), _sorted(rows))


def test_rice_rows_of_another_layer_count_are_rejected():
    """The blob's own layer count must match meta_info, or streams would replay on the wrong layers."""
    rows = _count_rule_rows(9)
    args = SimpleNamespace(rollout_indexer_topk_num_streams=None)
    output = {"meta_info": {"indexer_topk": _rice_payload(rows), "indexer_topk_num_layers": _LAYERS + 1}}

    with pytest.raises(ValueError, match="do not match"):
        get_indexer_topk_from_response(args, output, Sample(tokens=list(range(10))))


def test_rice_rows_follow_int32_rows_through_strip_and_observation_padding():
    """Coded slicing and padding must equal the int32 array ops once decoded (ids sorted per row)."""
    rows = _count_rule_rows(57, seed=1)
    raw, rice = (_response_sample(r, response_length=20) for r in (rows, _rice_rows(rows)))

    for sample in (raw, rice):
        sample.strip_last_output_tokens(6, _TOKENIZER)
        append_observation_tokens(sample, [7, 8, 9], tokenizer=_TOKENIZER)
        sample.validate()

    assert isinstance(rice.rollout_indexer_topk, IndexerRiceRows)
    assert (raw.rollout_indexer_topk[-3:] == -1).all()
    np.testing.assert_array_equal(rice.rollout_indexer_topk.decode(), _sorted(raw.rollout_indexer_topk))


def test_a_request_sent_as_int32_leaves_the_batchs_rice_samples_coded():
    """Train data keeps one dtype per column, and every shard of a mixed batch gets its samples back
    in the format their responses came in: decoding the rice ones would cost their raw size."""
    a, b, c = (_count_rule_rows(n, seed=n) for n in (13, 17, 9))
    samples = [_rice_rows(a), b, _rice_rows(c)]

    assert list(to_train_columns([samples[0], samples[2]])) == [RICE_COLUMN]
    assert list(to_train_columns([b])) == [INT32_COLUMN]

    columns = to_train_columns(samples)
    assert {key: {v.dtype for v in column} for key, column in columns.items()} == {
        RICE_COLUMN: {np.dtype(np.uint8)},
        INT32_COLUMN: {np.dtype(np.int32)},
    }
    assert sum(v.nbytes for v in columns[INT32_COLUMN]) == b.nbytes
    for shard in ([0, 1], [2], [1]):
        blobs, int32_rows = ([columns[key][j] for j in shard] for key in (RICE_COLUMN, INT32_COLUMN))
        for j, rows in zip(shard, from_train_columns(blobs=blobs, int32_rows=int32_rows), strict=True):
            if j == 1:
                np.testing.assert_array_equal(rows, b)
            else:
                assert rows.blob.tobytes() == samples[j].blob.tobytes()


def test_get_indexer_topk_from_response_decodes_using_meta_info_num_layers():
    args = SimpleNamespace(rollout_indexer_topk_num_streams=None)
    sample = Sample(tokens=[1, 2, 3])
    values = np.arange(2 * 2 * 3, dtype=np.int32)
    output = {
        "meta_info": {
            "indexer_topk": _encode_int32(values),
            "indexer_topk_num_layers": 2,
        }
    }

    decoded = get_indexer_topk_from_response(args, output, sample)

    np.testing.assert_array_equal(decoded, values.reshape(2, 2, 3))


def test_get_indexer_topk_from_response_returns_none_when_absent():
    args = SimpleNamespace(rollout_indexer_topk_num_streams=None)
    sample = Sample(tokens=[1, 2, 3])
    output = {"meta_info": {}}

    assert get_indexer_topk_from_response(args, output, sample) is None


def test_get_indexer_topk_from_response_rejects_missing_num_layers():
    args = SimpleNamespace(rollout_indexer_topk_num_streams=None)
    sample = Sample(tokens=[1, 2, 3])
    values = np.arange(2 * 2 * 3, dtype=np.int32)
    output = {"meta_info": {"indexer_topk": _encode_int32(values)}}

    with pytest.raises(AssertionError, match="indexer_topk_num_layers"):
        get_indexer_topk_from_response(args, output, sample)
