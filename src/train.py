"""Training-loop skeleton. One training step on a toy next-token task.

Run from the repo root:  uv run python -m src.train
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .block import TransformerBlock

VOCAB = 64
D_MODEL = 64
SEQ_LEN = 8
BATCH = 2
WARMUP_STEPS = 10

def vaswani_lr(step, d_model=D_MODEL, warmup=WARMUP_STEPS):
    """Vaswani et al. Eq. 3: lr = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)."""
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)

class ToyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, D_MODEL)
        self.block = TransformerBlock(D_MODEL)
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB)

    def forward(self, x):
        h = self.embed(x)
        h = self.block(h)
        h = self.ln_f(h)
        return self.head(h)

def main():
    torch.manual_seed(0)
    model = ToyLM()
    opt = torch.optim.Adam(model.parameters(), lr=vaswani_lr(1))

    x = torch.randint(0, VOCAB, (BATCH, SEQ_LEN))
    y = torch.randint(0, VOCAB, (BATCH, SEQ_LEN))

    logits = model(x)
    loss = F.cross_entropy(logits.view(-1, VOCAB), y.view(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()

    lr = vaswani_lr(1)
    print(f"step 1 | lr {lr:.6f} | loss {loss.item():.4f}")
    assert math.isfinite(loss.item()), "loss is not finite"
    print("done-check passed: finite loss after one step")

if __name__ == "__main__":
    main()