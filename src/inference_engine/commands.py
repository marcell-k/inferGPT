import json
import sys
from pathlib import Path

from inference_engine.model import (
    attention,
    block,
    compute_logits,
    empty_cache,
    logits_from_hidden,
    run_blocks,
    sample_token,
)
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
    keys: list[list[float]] = [[] for _ in range(n_heads)]
    values: list[list[float]] = [[] for _ in range(n_heads)]
    out = attention(
        x,
        keys,
        values,
        tensors[p + "c_attn.weight"],
        tensors[p + "c_attn.bias"],
        tensors[p + "c_proj.weight"],
        tensors[p + "c_proj.bias"],
        n_heads=n_heads,
    )

    print_rows(out)


def block_command(
    tensors: dict[str, Tensor], config_path: str, layer: int, input_path: str
) -> None:
    """Run one transformer block over the rows in input.json and print the result."""
    config = json.loads(Path(config_path).read_text())
    n_heads = int(config["n_head"])

    rows = json.loads(Path(input_path).read_text())
    x = Tensor.from_rows(rows)

    p = f"h.{layer}."
    keys: list[list[float]] = [[] for _ in range(n_heads)]
    values: list[list[float]] = [[] for _ in range(n_heads)]
    out = block(
        x,
        keys,
        values,
        tensors[p + "ln_1.weight"],
        tensors[p + "ln_1.bias"],
        tensors[p + "attn.c_attn.weight"],
        tensors[p + "attn.c_attn.bias"],
        tensors[p + "attn.c_proj.weight"],
        tensors[p + "attn.c_proj.bias"],
        tensors[p + "ln_2.weight"],
        tensors[p + "ln_2.bias"],
        tensors[p + "mlp.c_fc.weight"],
        tensors[p + "mlp.c_fc.bias"],
        tensors[p + "mlp.c_proj.weight"],
        tensors[p + "mlp.c_proj.bias"],
        n_heads=n_heads,
    )

    print_rows(out)


def logits_command(tensors: dict[str, Tensor], config_path: str, tokens: list[int]) -> None:
    config = json.loads(Path(config_path).read_text())
    logits = compute_logits(tensors, config, tokens)
    print(json.dumps(logits))


def generate_command(
    tensors: dict[str, Tensor], config_path: str, tokens: list[int], tokens_config_path: str
) -> None:
    config = json.loads(Path(config_path).read_text())
    settings = json.loads(Path(tokens_config_path).read_text())
    count = int(settings["count"])
    temperature = settings.get("temperature")
    top_p = float(settings.get("top_p", 1.0))

    # Only touch stdin when actually sampling: greedy runs must work with no stdin.
    randoms = [float(x) for x in sys.stdin.read().split()] if temperature is not None else []

    # Cache the prompt once, then only feed the newly generated rows back through.
    cache = empty_cache(config)
    rows = run_blocks(input_embeddings(tensors, tokens), tensors, config, cache)

    new_ids: list[int] = []
    for step in range(count):
        scores = logits_from_hidden(rows.row(rows.shape[0] - 1), tensors)
        if temperature is None:
            best = scores.index(max(scores))  # greedy, lower id wins ties
        else:
            best = sample_token(scores, float(temperature), top_p, randoms[step])
        new_ids.append(best)

        if step == count - 1:
            break  # the last new id is never fed back in

        position = len(tokens)
        tokens.append(best)
        rows = run_blocks(input_embeddings(tensors, [best], start=position), tensors, config, cache)

    print(json.dumps(new_ids))


def print_rows(tensor: Tensor) -> None:
    m, n = tensor.shape
    print(json.dumps([[tensor.values[i * n + j] for j in range(n)] for i in range(m)]))


def embed_command(tensors: dict[str, Tensor], tokens: list[int]) -> None:
    """Print the layer-0 hidden state for the given token ids."""
    print(input_embeddings(tensors, tokens))
