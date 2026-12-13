"""Small decoder: pre-RMSNorm, RoPE, SwiGLU, tied embeddings and causal attention.

An educational PyTorch implementation, inspired by Karpathy's micro/nanoGPT and
CS336's component-based approach; not compatible with pretrained model weights.
"""
from dataclasses import dataclass, field
import math

import torch
from torch import nn
from torch.nn import functional as F

from components import RMSNorm, rotate

# Default loss_power for newly created Configs. train.py --loss-power sets it; the effective
# value is stored in run.json and checkpoints, which pass it explicitly when reloading.
LOSS_POWER = 1.0


@dataclass(frozen=True)
class Config:
    vocab_size: int
    context: int = 128
    layers: int = 4
    heads: int = 4
    width: int = 128
    activation: str = "silu"
    # Power mean exponent for aggregating per-token losses: 1.0 = plain mean (baseline),
    # > 1 weights high-loss tokens more, < 1 weights low-loss tokens more.
    loss_power: float = field(default_factory=lambda: LOSS_POWER)

    def __post_init__(self):
        if min(self.vocab_size, self.context, self.layers, self.heads, self.width) < 1:
            raise ValueError("All model dimensions must be positive")
        if self.width % self.heads or (self.width // self.heads) % 2:
            raise ValueError("width must divide into heads with even head dimensions for RoPE")
        if self.activation not in ("silu", "gelu"):
            raise ValueError("Supported activations: silu, gelu")
        if not self.loss_power > 0:
            raise ValueError("loss_power must be positive")


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
        self.out = nn.Linear(config.width, config.width, bias=False)

    def forward(self, x, cos, sin):
        """TODO 1: causal attention. x is [B, T, C]; return [B, T, C].

        Project Q/K/V, split C into heads, apply rotate to Q and K,
        calculate scaled attention scores, mask future positions, normalize
        with softmax, combine values, merge heads and apply self.out.
        cos/sin contain positions up to the configured maximum context.
        See assignment.md for exact shapes, scaling and mask direction.
        """
        B, T, C = x.shape
        D = C // self.heads
        q, k, v = self.qkv(x).split(C, dim=-1)           # each [B, T, C]
        q = q.view(B, T, self.heads, D).transpose(1, 2)  # [B, H, T, D]
        k = k.view(B, T, self.heads, D).transpose(1, 2)
        v = v.view(B, T, self.heads, D).transpose(1, 2)
        q = rotate(q, cos[:T], sin[:T])                  # positions via rotation
        k = rotate(k, cos[:T], sin[:T])
        scores = q @ k.transpose(-2, -1) / math.sqrt(D)          # [B, H, T, T]
        #mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril() # both on same device
        #scores = scores.masked_fill(~mask, float("-inf"))         # hide future j > i
        weights = scores.float().softmax(dim=-1).to(v.dtype)     # each row sums to 1
        y = weights @ v                                  # [B, H, T, D]
        y = y.transpose(1, 2).reshape(B, T, C)           # [B, T, C], heads side by side
        return self.out(y)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.activation = config.activation
        self.attn_norm, self.ffn_norm = RMSNorm(config.width), RMSNorm(config.width)
        self.attn = Attention(config)
        hidden = 64 * math.ceil((8 * config.width / 3) / 64)
        self.gate = nn.Linear(config.width, hidden, bias=False)
        self.up = nn.Linear(config.width, hidden, bias=False)
        self.down = nn.Linear(hidden, config.width, bias=False)

    def forward(self, x, cos, sin):
        """TODO 2: connect the supplied layers into a transformer block.

        Normalize before each sublayer. Keep both residual connections.
        Use self.activation to select silu (baseline) or gelu (easy variant).
        See assignment.md for the gated feed-forward equation.
        """

        act = {"silu": F.silu, "gelu": F.gelu}[self.activation]
        # 1) attention sublayer: pre-norm + residual
        x = x + self.attn(self.attn_norm(x), cos, sin)
        # 2) gated feed-forward sublayer: pre-norm + residual
        h = self.ffn_norm(x)
        x = x + self.down(act(self.gate(h)) * self.up(h))

        return x

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.width)
        head_dim = config.width // config.heads
        angles = torch.outer(torch.arange(config.context).float(),
                             10000.0 ** (-torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        # Scale residual projections to keep initial residual updates small at depth.
        for block in self.blocks:
            for projection in (block.attn.out, block.down):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2 * config.layers))

    def forward(self, ids, targets=None):
        """TODO 3: token IDs -> logits and optional next-token loss.

        ids: integer [B, T], 1 <= T <= context.
        targets: optional integer [B, T]; -100 means ignore this target.
        Return (logits [B, T, vocab_size], scalar loss or None).
        Use the blocks, final RMSNorm and tied embedding/output weights.
        The caller already shifts the targets; do not shift them again.
        """
        # 1) validate input
        if ids.ndim != 2:
            raise ValueError(f"expected ids with shape [B, T], got {ids.ndim}-D tensor of shape {tuple(ids.shape)}")
        B, T = ids.shape
        if not (1 <= T <= self.config.context):
            raise ValueError(f"sequence length T={T} must be between 1 and context={self.config.context}")

        # 2) embed
        x = self.embedding(ids)                       # [B, T, C]

        # 3) rotation tables for the first T positions
        cos, sin = self.cos[:T], self.sin[:T]

        # 4) blocks
        for block in self.blocks:
            x = block(x, cos, sin)                    # [B, T, C]

        # 5) final norm
        x = self.norm(x)

        # 6) tied output projection
        logits = F.linear(x, self.embedding.weight).float()   # [B, T, V]

        # 7) optional loss
        loss = None
        if targets is not None:
            per_token = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),  # [B*T, V]
                targets.reshape(-1),                  # [B*T]
                ignore_index=-100,
                reduction="none",                     # [B*T], 0 where target is -100
            )
            losses = per_token[targets.reshape(-1) != -100]   # only real targets
            p = self.config.loss_power
            if p == 1.0:
                loss = losses.mean()                  # baseline: plain mean, bit-identical
            else:
                # power mean M_p; clamp keeps the gradient p * L^(p-1) finite as L -> 0
                loss = losses.clamp_min(1e-6).pow(p).mean().pow(1.0 / p)

        return logits, loss

    @torch.no_grad()
    def generate(self, ids, count, temperature=0.8, top_k=40, stop=None):
        if not ids or count < 0 or temperature < 0 or top_k < 0:
            raise ValueError("Need a nonempty prompt and nonnegative sampling arguments")
        self.eval()
        tokens = torch.tensor([ids], device=self.embedding.weight.device)
        for _ in range(count):
            logits = self(tokens[:, -self.config.context:])[0][:, -1].float()
            if temperature == 0:
                next_id = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    cutoff = logits.topk(min(top_k, logits.shape[-1])).values[:, -1:]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                next_id = torch.multinomial(logits.softmax(-1), 1)
            tokens = torch.cat((tokens, next_id), dim=1)
            if next_id.item() == stop:
                break
        return tokens[0].tolist()
