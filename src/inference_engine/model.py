import math
from dataclasses import dataclass

import numpy as np

from inference_engine.tensor import Array, Tensor, input_embeddings


@dataclass(slots=True)
class LayerCache:
    """Preallocated per-head keys/values. `length` = filled positions."""

    k: Array  # (n_heads, max_seq, d_head)
    v: Array
    length: int = 0

    @classmethod
    def empty(cls, n_heads: int, d_head: int, max_seq: int) -> LayerCache:
        shape = (n_heads, max_seq, d_head)
        return cls(np.zeros(shape, np.float32), np.zeros(shape, np.float32))


type KVCache = list[LayerCache]


def empty_cache(config: dict[str, str]) -> KVCache:
    n_heads = int(config["n_head"])
    d_head = int(config["n_embd"]) // n_heads
    max_seq = int(config["n_positions"])
    return [LayerCache.empty(n_heads, d_head, max_seq) for _ in range(int(config["n_layer"]))]


def attention(
    x: Tensor,
    cache: LayerCache,
    c_attn_w: Tensor,
    c_attn_b: Tensor,
    c_proj_w: Tensor,
    c_proj_b: Tensor,
    n_heads: int,
) -> Tensor:
    seq, d = x.shape
    if d % n_heads != 0:
        raise ValueError(f"d={d} not divisible by n_heads={n_heads}")
    d_head = d // n_heads
    start, end = cache.length, cache.length + seq

    qkv = (x @ c_attn_w + c_attn_b).values  # (seq, 3d)
    # (seq, d) -> (n_heads, seq, d_head)
    q, k, v = (a.reshape(seq, n_heads, d_head).transpose(1, 0, 2) for a in np.split(qkv, 3, axis=1))
    cache.k[:, start:end] = k
    cache.v[:, start:end] = v
    cache.length = end

    # New rows vs every cached key, including their own. All heads in one matmul.
    scores = q @ cache.k[:, :end].transpose(0, 2, 1) / math.sqrt(d_head)  # (h, seq, end)
    weights = softmax(causal_mask(scores, start))
    out = weights @ cache.v[:, :end]  # (h, seq, d_head)

    merged = out.transpose(1, 0, 2).reshape(seq, d)  # (seq, d)
    return Tensor(merged.shape, merged) @ c_proj_w + c_proj_b


def mlp(
    x: Tensor,
    ln_2_w: Tensor,
    ln_2_b: Tensor,
    fc_w: Tensor,
    fc_b: Tensor,
    mlp_proj_w: Tensor,
    mlp_proj_b: Tensor,
) -> Tensor:
    """One GPT-2 MLP sublayer: layer norm, c_fc + GELU, c_proj, residual add."""
    h = layer_norm_row(x, ln_2_w, ln_2_b)  # (seq, n_embd)
    h = h @ fc_w + fc_b  # (seq, 4 * n_embd)
    h = Tensor(h.shape, gelu(h.values))  # (seq, 4 * n_embd)
    return x + (h @ mlp_proj_w + mlp_proj_b)  # (seq, n_embd)


def block(
    x: Tensor,
    cache: LayerCache,
    ln_1_w: Tensor,
    ln_1_b: Tensor,
    attn_w: Tensor,
    attn_b: Tensor,
    attn_proj_w: Tensor,
    attn_proj_b: Tensor,
    ln_2_w: Tensor,
    ln_2_b: Tensor,
    fc_w: Tensor,
    fc_b: Tensor,
    mlp_proj_w: Tensor,
    mlp_proj_b: Tensor,
    n_heads: int,
) -> Tensor:
    """One GPT-2 block: attention then MLP, each on a normalized copy with a residual add."""
    x = x + attention(
        layer_norm_row(x, ln_1_w, ln_1_b), cache, attn_w, attn_b, attn_proj_w, attn_proj_b, n_heads
    )  # (seq, n_embd)
    return mlp(x, ln_2_w, ln_2_b, fc_w, fc_b, mlp_proj_w, mlp_proj_b)  # (seq, n_embd)


def run_blocks(
    rows: Tensor, tensors: dict[str, Tensor], config: dict[str, str], cache: KVCache
) -> Tensor:
    """Run new rows through every layer, extending each layer's key/value cache."""
    n_layer = int(config["n_layer"])
    n_heads = int(config["n_head"])

    for i in range(n_layer):
        p = f"h.{i}."
        rows = block(
            rows,
            cache[i],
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

    return rows


def softmax(a: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(a - a.max(axis=axis, keepdims=True))  # max-subtract; exp(-inf) = 0
    return e / e.sum(axis=axis, keepdims=True)


def layer_norm_row(tensor: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """Normalize each row to mean 0 and variance 1, then scale and shift it."""
    _, n = tensor.shape
    if weight.shape != (n,) or bias.shape != (n,):
        raise ValueError(f"layer norm weight/bias must have shape ({n},)")
    v = tensor.values
    mean = v.mean(axis=-1, keepdims=True)
    var = v.var(axis=-1, keepdims=True)
    out = (v - mean) / np.sqrt(var + 1e-5) * weight.values + bias.values
    return Tensor(tensor.shape, out)


def sample_token(logits: Array, temperature: float, top_p: float, r: float) -> int:
    p = softmax_logits(logits, temperature)

    # Highest p first; stable sort keeps lower id first on a tie. Drop p == 0.
    order = np.argsort(-p, kind="stable")
    order = order[p[order] > 0]
    cum = np.cumsum(p[order])

    # Nucleus: smallest prefix with cumulative >= top_p.
    n = min(int(np.searchsorted(cum, top_p, side="left")) + 1, len(order))

    # Sample over kept prefix. Scale r, skip renormalizing.
    target = r * cum[n - 1]
    idx = int(np.searchsorted(cum[:n], target, side="right"))  # first cum > target
    return int(order[min(idx, n - 1)])  # clamp for r near 1.0


# --- helpers ---
def gelu(x: Array) -> float:
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def causal_mask(scores: Array, offset: int = 0) -> Array:
    """Mask future keys. `offset` is how many cached rows precede these queries."""
    m, n = scores.shape[-2:]
    future = np.triu(np.ones((m, n), dtype=bool), k=1 + offset)
    return np.where(future, -np.inf, scores)  # broadcasts over heads


def logits_from_hidden(row: Array, tensors: dict[str, Tensor]) -> Array:
    """Apply the final layer norm and project one hidden row onto the vocabulary."""
    last = layer_norm_row(
        Tensor((1, row.shape[0]), row[None, :]), tensors["ln_f.weight"], tensors["ln_f.bias"]
    ).row(0)
    return tensors["wte.weight"].values @ last  # (vocab,) one gemvr t in range(wte.shape[0])]


def compute_logits(tensors: dict[str, Tensor], config: dict[str, str], tokens: list[int]) -> Array:
    cache = empty_cache(config)
    rows = run_blocks(input_embeddings(tensors, tokens), tensors, config, cache)
    return logits_from_hidden(rows.row(rows.shape[0] - 1), tensors)


def softmax_logits(logits: np.ndarray, temperature: float) -> np.ndarray:
    return softmax(logits / temperature)
