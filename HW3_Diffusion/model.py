"""U-Net noise predictor for DDPM, with:
scale-shift (FiLM) time conditioning, multi-head self-attention, and zero-initialized output convs.

    x_t (B, 3, H, W), t (B,)  ->  eps_theta(x_t, t) (B, 3, H, W)
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def timestep_embedding(t, dim, max_period=10000):
    """Sinusoidal embedding of integer timesteps (B,) -> (B, dim), as in the Transformer."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def group_norm(ch):
    return nn.GroupNorm(math.gcd(32, ch), ch)


def zero_module(m):
    """Zero-init the last layer of each residual branch, so every block starts as the identity."""
    for p in m.parameters():
        nn.init.zeros_(p)
    return m


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, temb_dim, dropout):
        super().__init__()
        self.norm1 = group_norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.temb = nn.Linear(temb_dim, 2 * out_ch)  # per-channel scale and shift from the timestep
        self.norm2 = group_norm(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = zero_module(nn.Conv2d(out_ch, out_ch, 3, padding=1))
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.temb(F.silu(temb))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    """Multi-head self-attention over all H*W positions."""

    def __init__(self, ch, heads):
        super().__init__()
        assert ch % heads == 0, f"{ch} channels can't be split into {heads} heads"
        self.heads = heads
        self.norm = group_norm(ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = zero_module(nn.Conv2d(ch, ch, 1))

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W)
        q, k, v = qkv.transpose(-1, -2).unbind(1)  # each (B, heads, HW, C/heads)
        h = F.scaled_dot_product_attention(q, k, v)
        return x + self.proj(h.transpose(-1, -2).reshape(B, C, H, W))


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class TimestepSequential(nn.Sequential):
    """Sequential that passes the time embedding to the ResBlocks only."""

    def forward(self, x, temb):
        for layer in self:
            x = layer(x, temb) if isinstance(layer, ResBlock) else layer(x)
        return x


class UNet(nn.Module):
    """Default: 64x64 input, levels 64 -> 32 -> 16 -> 8 with 128/256/256/256 channels, attention at 16x16
    and in the 8x8 middle block, 38.3M parameters."""

    def __init__(self, img_size=64, in_ch=3, ch=128, ch_mult=(1, 2, 2, 2), num_res_blocks=2, attn_res=(16,),
                 dropout=0.1, heads=4):
        super().__init__()
        self.img_size, self.in_ch, self.ch = img_size, in_ch, ch
        temb_dim = 4 * ch
        self.temb = nn.Sequential(nn.Linear(ch, temb_dim), nn.SiLU(), nn.Linear(temb_dim, temb_dim))
        self.conv_in = nn.Conv2d(in_ch, ch, 3, padding=1)

        # Encoder: num_res_blocks ResBlocks per level, then a stride-2 conv (except at the last level).
        # Every block's output is saved as a skip connection for the decoder.
        self.down = nn.ModuleList()
        skips, cur, res = [ch], ch, img_size
        for level, mult in enumerate(ch_mult):
            for _ in range(num_res_blocks):
                layers = [ResBlock(cur, ch * mult, temb_dim, dropout)]
                cur = ch * mult
                if res in attn_res:
                    layers.append(AttnBlock(cur, heads))
                self.down.append(TimestepSequential(*layers))
                skips.append(cur)
            if level != len(ch_mult) - 1:
                self.down.append(TimestepSequential(Downsample(cur)))
                skips.append(cur)
                res //= 2

        self.mid = TimestepSequential(ResBlock(cur, cur, temb_dim, dropout), AttnBlock(cur, heads),
                                      ResBlock(cur, cur, temb_dim, dropout))

        # Decoder: num_res_blocks + 1 ResBlocks per level, each taking one skip connection
        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(ch_mult))):
            for i in range(num_res_blocks + 1):
                layers = [ResBlock(cur + skips.pop(), ch * mult, temb_dim, dropout)]
                cur = ch * mult
                if res in attn_res:
                    layers.append(AttnBlock(cur, heads))
                if level != 0 and i == num_res_blocks:
                    layers.append(Upsample(cur))
                    res *= 2
                self.up.append(TimestepSequential(*layers))
        assert not skips

        self.out = nn.Sequential(group_norm(cur), nn.SiLU(), zero_module(nn.Conv2d(cur, in_ch, 3, padding=1)))

    def forward(self, x, t):
        temb = self.temb(timestep_embedding(t, self.ch))
        h = self.conv_in(x)
        hs = [h]
        for block in self.down:
            h = block(h, temb)
            hs.append(h)
        h = self.mid(h, temb)
        for block in self.up:
            h = block(torch.cat([h, hs.pop()], dim=1), temb)
        return self.out(h)


class EMA:
    """Exponential moving average of the weights, which is what we sample from.

    Diffusion samples from the raw weights are noticeably worse: the weights jitter from step to step, and
    the sampler compounds those errors over hundreds of steps. The decay warms up as (1 + n) / (10 + n), so
    early in training the average isn't dominated by the random initialization.
    """

    def __init__(self, model, decay=0.9999):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = decay
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        d = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        ema_params, params = list(self.model.parameters()), list(model.parameters())
        if params[0].is_cuda:  # one fused kernel launch instead of one per tensor
            torch._foreach_lerp_(ema_params, params, 1 - d)
        else:  # foreach ops are missing on MPS
            for e, p in zip(ema_params, params):
                e.lerp_(p, 1 - d)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)

    def state_dict(self):
        return {"model": self.model.state_dict(), "num_updates": self.num_updates}

    def load_state_dict(self, state):
        self.model.load_state_dict(state["model"])
        self.num_updates = state["num_updates"]
