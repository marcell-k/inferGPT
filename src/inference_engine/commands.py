import codecs
import json
import random
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from inference_engine.model import (
    LayerCache,
    attention,
    block,
    compute_logits,
    empty_cache,
    logits_from_hidden,
    run_blocks,
    sample_token,
)
from inference_engine.tensor import Tensor, input_embeddings
from inference_engine.tokenizer import EOT, Tokenizer


def inspect_command(tensors: dict[str, Tensor]) -> None:
    summaries = []
    for name in sorted(tensors):
        tensor = tensors[name]
        summaries.append(
            {
                "name": name,
                "shape": tensor.shape,
                "first": tensor.values.ravel()[:4].tolist(),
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
    seq, d = x.shape
    cache = LayerCache.empty(n_heads, d // n_heads, seq)
    out = attention(
        x,
        cache,
        tensors[p + "c_attn.weight"],
        tensors[p + "c_attn.bias"],
        tensors[p + "c_proj.weight"],
        tensors[p + "c_proj.bias"],
        n_heads=n_heads,
    )

    print(json.dumps(out.values.tolist()))


def block_command(
    tensors: dict[str, Tensor], config_path: str, layer: int, input_path: str
) -> None:
    """Run one transformer block over the rows in input.json and print the result."""
    config = json.loads(Path(config_path).read_text())
    n_heads = int(config["n_head"])

    rows = json.loads(Path(input_path).read_text())
    x = Tensor.from_rows(rows)

    p = f"h.{layer}."
    seq, d = x.shape
    cache = LayerCache.empty(n_heads, d // n_heads, seq)
    out = block(
        x,
        cache,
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

    print(json.dumps(out.values.tolist()))


def logits_command(tensors: dict[str, Tensor], config_path: str, tokens: list[int]) -> None:
    config = json.loads(Path(config_path).read_text())
    logits = compute_logits(tensors, config, tokens)
    print(json.dumps(logits.tolist()))


def stream_ids(
    tensors: dict[str, Tensor],
    config: dict[str, str],
    tokens: list[int],
    count: int,
    temperature: float | None,
    top_p: float,
    rand: Callable[[], float],
) -> Iterator[int]:
    """Yield new token ids one at a time. Prompt cached once, then one row per step."""
    tokens = list(tokens)
    cache = empty_cache(config)
    rows = run_blocks(input_embeddings(tensors, tokens), tensors, config, cache)

    repetition_penalty = 1.2
    for step in range(count):
        scores = logits_from_hidden(rows.row(-1), tensors)

        seen = np.unique(tokens[-64:])
        s = scores[seen]
        scores[seen] = np.where(s > 0, s / repetition_penalty, s * repetition_penalty)

        if temperature is None:
            best = int(np.argmax(scores))  # greedy, first max = lower id wins ties
        else:
            best = sample_token(scores, temperature, top_p, rand())
        yield best

        if step == count - 1:
            return  # last new id is never fed back in
        position = len(tokens)
        tokens.append(best)
        rows = run_blocks(input_embeddings(tensors, [best], start=position), tensors, config, cache)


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

    new_ids = list(
        stream_ids(
            tensors,
            config,
            tokens,
            count,
            None if temperature is None else float(temperature),
            top_p,
            iter(randoms).__next__,
        )
    )
    print(json.dumps(new_ids))


def text_command(
    tensors: dict[str, Tensor],
    config_path: str,
    model_dir: Path,
    prompt: str,
    count: int,
    temperature: float | None,
    top_p: float,
    seed: int | None,
) -> None:
    """Prompt text in, generated text streamed out."""
    config = json.loads(Path(config_path).read_text())
    tok = Tokenizer(model_dir / "vocab.json", model_dir / "merges.txt")
    ids = tok.encode(prompt)
    if not ids:
        raise SystemExit("empty prompt")
    count = min(count, int(config["n_positions"]) - len(ids))  # cache holds n_positions rows
    if count <= 0:
        raise SystemExit("prompt fills the whole context window")

    rng = random.Random(seed)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")  # tokens can split a char
    print(prompt, end="", flush=True)
    start = time.perf_counter()
    first = None
    n = 0
    for token_id in stream_ids(tensors, config, ids, count, temperature, top_p, rng.random):
        if first is None:
            first = time.perf_counter()  # first yield = prompt processed (prefill done)

        if token_id == EOT:
            break
        n += 1
        print(decoder.decode(tok.token_bytes(token_id)), end="", flush=True)

    end = time.perf_counter()
    print(decoder.decode(b"", final=True))

    if first is not None and n > 1:
        print(
            "\n",
            f"{(n - 1) / (end - first):.1f} tok/s over {n} tokens",
            file=sys.stderr,
        )


def embed_command(tensors: dict[str, Tensor], tokens: list[int]) -> None:
    """Print the layer-0 hidden state for the given token ids."""
    print(input_embeddings(tensors, tokens))
