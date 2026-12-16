from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["replay"])

from types import SimpleNamespace

import numpy as np
import pybase64
import pytest
from sglang.srt.state_capturer import indexer_rice

from miles.ray.rollout.train_data_conversion import _indexer_topk_columns
from miles.rollout.generate_utils.generate_endpoint_utils import get_indexer_topk_from_response
from miles.rollout.generate_utils.tool_call_utils import append_observation_tokens
from miles.utils.indexer_topk import IndexerRiceRows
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


def _rice_payload(rows: np.ndarray) -> str:
    return pybase64.b64encode(indexer_rice.encode(rows, 0, ratio=_RATIO).tobytes()).decode("ascii")


def _rice_rows(rows: np.ndarray) -> IndexerRiceRows:
    return IndexerRiceRows(np.frombuffer(pybase64.b64decode(_rice_payload(rows)), np.uint8))


def _sorted(rows: np.ndarray) -> np.ndarray:
    return indexer_rice.sorted_rows(rows)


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


def test_a_batch_travels_rice_only_when_every_sample_is_rice():
    """Train data keeps one dtype per key: rice blobs as uint8, otherwise every sample as int32 rows."""
    a, b = _count_rule_rows(13, seed=2), _count_rule_rows(17, seed=3)
    all_rice = [_response_sample(_rice_rows(r), response_length=1) for r in (a, b)]
    mixed = [_response_sample(_rice_rows(a), response_length=1), _response_sample(b, response_length=1)]

    columns = _indexer_topk_columns(all_rice)
    assert list(columns) == ["rollout_indexer_topk_rice"]
    assert all(blob.dtype == np.uint8 and blob.ndim == 1 for blob in columns["rollout_indexer_topk_rice"])

    columns = _indexer_topk_columns(mixed)
    assert list(columns) == ["rollout_indexer_topk"]
    np.testing.assert_array_equal(columns["rollout_indexer_topk"][0], _sorted(a))
    np.testing.assert_array_equal(columns["rollout_indexer_topk"][1], b)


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
