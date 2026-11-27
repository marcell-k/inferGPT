import json
from pathlib import Path

from inference_engine.tensor import Tensor, input_embeddings


def inspect_command(tensors: dict[str, Tensor]) -> None:
    summaries = []
    for name in sorted(tensors):
        tensor = tensors[name]
        summaries.append(
            {
                "name": name,
                "shape": tensor.shape,
                "first": list(tensor.values[:4]),
            }
        )
    print(json.dumps(summaries))


def embed_command(tensors: dict[str, Tensor], tokens: list[int]) -> None:
    """Print the layer-0 hidden state for the given token ids."""
    print(input_embeddings(tensors, tokens))
