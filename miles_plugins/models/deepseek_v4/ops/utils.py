import torch

try:
    from fast_hadamard_transform import hadamard_transform
except ImportError:
    hadamard_transform = None


def c4_layer_ordinal(compress_ratios: list[int], layer_id: int) -> int:
    """The indexer replay stream of C4 layer ``layer_id``: the C4 layers below it.

    SGLang captures one indexer top-k slot per C4 layer, in layer order (the C4 layers'
    compress_layer_id), so replay rows hold a column per C4 layer, not per layer.
    """
    return sum(1 for ratio in compress_ratios[:layer_id] if ratio == 4)


def rotate_activation(x: torch.Tensor) -> torch.Tensor:
    """Scaled Hadamard transform used to redistribute activation energy before
    QAT. Consumed by both the attention compressor and the DSA indexer.
    """
    assert x.dtype == torch.bfloat16
    assert hadamard_transform is not None, "fast_hadamard_transform is not installed."
    return hadamard_transform(x, scale=x.size(-1) ** -0.5)
