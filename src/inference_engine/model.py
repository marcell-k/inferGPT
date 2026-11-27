import math

from inference_engine.tensor import Tensor


def attention(
    x: Tensor,
    c_attn_w: Tensor,
    c_attn_b: Tensor,
    c_proj_w: Tensor,
    c_proj_b: Tensor,
) -> Tensor:
    qkv = (x @ c_attn_w).add_bias(c_attn_b)  # (seq, 3d)
    q, k, v = split_qkv(qkv)  # each (seq, d)
    merged = causal_attention(q, k, v)  # (seq, d)
    return (merged @ c_proj_w).add_bias(c_proj_b)


def causal_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """One head: (seq, d_head) x3 -> (seq, d_head)."""
    d_head = q.shape[1]
    scores = scale(q @ k.T, 1 / math.sqrt(d_head))  # (seq, seq)
    weights = softmax_rows(causal_mask(scores))
    return weights @ v


def split_qkv(qkv: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    _, n = qkv.shape
    if n % 3 != 0:
        raise ValueError(f"QKV columns must be divisible by 3, got {qkv.shape}")
    d = n // 3
    return qkv.slice_cols(0, d), qkv.slice_cols(d, 2 * d), qkv.slice_cols(2 * d, 3 * d)


def scale(t: Tensor, factor: float) -> Tensor:
    return Tensor(t.shape, [x * factor for x in t.values])


def causal_mask(scores: Tensor) -> Tensor:
    m, n = scores.shape
    values = list(scores.values)
    for i in range(m):
        for j in range(i + 1, n):  # future positions
            values[i * n + j] = float("-inf")
    return Tensor(scores.shape, values)


def softmax_rows(t: Tensor) -> Tensor:
    m, n = t.shape
    out: list[float] = []
    for i in range(m):
        row = t.values[i * n : (i + 1) * n]
        peak = max(row)  # subtract max for numerical stability
        exps = [math.exp(x - peak) for x in row]  # exp(-inf - peak) = 0.0
        total = sum(exps)
        out.extend(e / total for e in exps)
    return Tensor(t.shape, out)
