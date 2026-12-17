import torch

from miles.utils.replay_base import indexer_replay_manager

try:
    from fast_hadamard_transform import hadamard_transform
except ImportError:
    hadamard_transform = None


def register_indexer_replay(module: torch.nn.Module, *, compress_ratios: list[int], layer_id: int) -> None:
    """Replay C4 layer ``layer_id``'s indexer from its stream: the number of C4 layers below it.

    SGLang captures one indexer top-k slot per C4 layer, in layer order (the C4 layers'
    compress_layer_id), so replay rows hold a column per C4 layer, not per layer. Its picks are
    compressed keys, one per 4 tokens.
    """
    stream_idx = sum(1 for ratio in compress_ratios[:layer_id] if ratio == 4)
    indexer_replay_manager.register_to_module(module, "indexer_replay", stream_idx=stream_idx, tokens_per_index=4)


def rotate_activation(x: torch.Tensor) -> torch.Tensor:
    """Scaled Hadamard transform used to redistribute activation energy before
    QAT. Consumed by both the attention compressor and the DSA indexer.
    """
    assert x.dtype == torch.bfloat16
    assert hadamard_transform is not None, "fast_hadamard_transform is not installed."
    return hadamard_transform(x, scale=x.size(-1) ** -0.5)
