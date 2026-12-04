import math
import torch


def scaled_dot_product_attention(q, k, v, mask=None):
    """Reference implementation of scaled dot-product attention
    (Vaswani et al. 2017, section 3.2.1).

    q: (..., seq_q, d_k), k: (..., seq_k, d_k), v: (..., seq_k, d_v)
    Returns output (..., seq_q, d_v) and weights (..., seq_q, seq_k).
    """
    # 1. scores = q @ k-transpose / sqrt(d_k)
    # 2. if mask is given, apply it to scores before softmax
    # 3. weights = softmax(scores, dim=-1)
    # 4. output = weights @ v
    # return output, weights
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(weights, v)
    return output, weights


if __name__ == "__main__":
    q = torch.randn(2, 4, 8)   # batch 2, 4 queries, d_k 8
    k = torch.randn(2, 5, 8)   # batch 2, 5 keys, d_k 8
    v = torch.randn(2, 5, 8)   # batch 2, 5 values, d_v 8

    out, weights = scaled_dot_product_attention(q, k, v)

    assert out.shape == (2, 4, 8), out.shape
    assert torch.allclose(weights.sum(-1), torch.ones(2, 4))
    print("done-check passed: shapes correct, weights sum to 1 per query")