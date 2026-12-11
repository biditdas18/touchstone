"""Day 2: transformer block. Residual + LayerNorm around attention and MLP.

Run from the repo root:  uv run python -m src.block
"""
import torch
import torch.nn as nn

from .attention import scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    """Multi-head attention (Vaswani et al. 2017, section 3.2.2).

    Projects x into q, k, v, splits them into n_heads heads, runs
    scaled_dot_product_attention per head, concatenates, projects back.
    """

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        batch, seq, _ = x.shape
        q = self.q_proj(x).view(batch, seq, self.n_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.n_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.n_heads, self.d_k).transpose(1, 2)
        out, _ = scaled_dot_product_attention(q, k, v, mask)
        out = out.transpose(1, 2).contiguous().view(batch, seq, self.d_model)
        return self.o_proj(out)


class PositionwiseFeedForward(nn.Module):
    """Two linear layers with a ReLU between (Vaswani et al. 2017, section 3.3)."""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """One transformer encoder block (Vaswani et al. 2017, section 3.1).

    Each sublayer is wrapped in a residual connection followed by LayerNorm:
        x = LayerNorm(x + Sublayer(x))
    """

    def __init__(self, d_model, n_heads=4, d_ff=256, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = self.norm1(x + self.dropout(self.attn(x, mask)))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


if __name__ == "__main__":
    torch.manual_seed(0)
    block = TransformerBlock(64)
    x = torch.randn(2, 5, 64)
    out = block(x)
    assert out.shape == (2, 5, 64), out.shape
    assert torch.isfinite(out).all(), "non-finite values in output"
    print("done-check passed: (2, 5, 64) -> (2, 5, 64), output finite")