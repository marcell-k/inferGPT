import json
from pathlib import Path

from inference_engine.model import attention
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


def attn_command(tensors: dict[str, Tensor], config_path: str, layer: int, input_path: str) -> None:
    """Run one attention layer over the rows in input.json and print the result."""
    config = json.loads(Path(config_path).read_text())
    n_heads = int(config["n_head"])

    rows = json.loads(Path(input_path).read_text())
    x = Tensor.from_rows(rows)

    p = f"h.{layer}.attn."
    out = attention(
        x,
        tensors[p + "c_attn.weight"],
        tensors[p + "c_attn.bias"],
        tensors[p + "c_proj.weight"],
        tensors[p + "c_proj.bias"],
        n_heads=n_heads,
    )

    m, n = out.shape
    print(json.dumps([[out.values[i * n + j] for j in range(n)] for i in range(m)]))


def embed_command(tensors: dict[str, Tensor], tokens: list[int]) -> None:
    """Print the layer-0 hidden state for the given token ids."""
    print(input_embeddings(tensors, tokens))
