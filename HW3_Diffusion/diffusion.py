"""Gaussian diffusion: the forward (noising) process, the training loss, and two samplers.

Notation:
    beta_t             noise schedule, t = 0..T-1 (linear, 1e-4 .. 0.02, T = 1000)
    alpha_t            1 - beta_t
    abar_t             prod_{s<=t} alpha_s
    q(x_t | x_0)       N(sqrt(abar_t) x_0, (1 - abar_t) I)          -> x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps
    loss               E_{t, x_0, eps} || eps - eps_theta(x_t, t) ||^2  (the "simple" loss)

Samplers:
    ddpm   ancestral sampling, T steps:  x_{t-1} ~ q(x_{t-1} | x_t, x0_hat), posterior variance beta~_t
    ddim   Song et al. (2021), deterministic (eta = 0), so it can skip timesteps (e.g. 100 instead of 1000)
           with the same trained network
"""
import contextlib

import numpy as np
import torch

from model import UNet


class GaussianDiffusion:
    def __init__(self, device="cpu", T=1000):
        self.T, self.device = T, torch.device(device)
        self.amp_dtype = amp_dtype_for(self.device)  # bf16 / fp16 autocast for the network, or None

        betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)  # computed in float64, stored in float32
        alphas = 1 - betas
        abar = torch.cumprod(alphas, 0)
        abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
        post_var = betas * (1 - abar_prev) / (1 - abar)  # variance of q(x_{t-1} | x_t, x_0)

        f32 = lambda a: a.float().to(self.device)
        self.abar = f32(abar)
        self.sqrt_abar = f32(abar.sqrt())
        self.sqrt_1m_abar = f32((1 - abar).sqrt())
        self.sqrt_recip_abar = f32((1 / abar).sqrt())
        self.sqrt_recipm1_abar = f32((1 / abar - 1).sqrt())
        # post_var[0] = 0; log-clip it to post_var[1] as in DDPM (the last step adds no noise anyway)
        self.post_log_var = f32(torch.log(torch.cat([post_var[1:2], post_var[1:]])))
        self.post_coef_x0 = f32(betas * abar_prev.sqrt() / (1 - abar))
        self.post_coef_xt = f32((1 - abar_prev) * alphas.sqrt() / (1 - abar))

    @staticmethod
    def _at(a, t):
        """a[t] reshaped to broadcast against (B, C, H, W)."""
        return a[t].view(-1, 1, 1, 1)

    def autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.amp_dtype)

    # ---------- forward process and training ----------

    def q_sample(self, x0, t, noise):
        return self._at(self.sqrt_abar, t) * x0 + self._at(self.sqrt_1m_abar, t) * noise

    def loss(self, model, x0):
        """Simple loss with t ~ Uniform{0..T-1}. Also returns t and the per-sample losses for logging."""
        t = torch.randint(0, self.T, (x0.size(0),), device=x0.device)
        noise = torch.randn_like(x0)
        with self.autocast():
            out = model(self.q_sample(x0, t, noise), t)
        per_sample = (out.float() - noise).pow(2).mean(dim=(1, 2, 3))
        return per_sample.mean(), t, per_sample

    # ---------- reverse process ----------

    def predict(self, model, xt, t):
        """Network output -> (eps_hat, x0_hat), with x0_hat clipped to [-1, 1] and eps_hat made consistent."""
        with self.autocast():
            eps = model(xt, t).float()
        x0 = (self._at(self.sqrt_recip_abar, t) * xt - self._at(self.sqrt_recipm1_abar, t) * eps).clamp(-1, 1)
        eps = (xt - self._at(self.sqrt_abar, t) * x0) / self._at(self.sqrt_1m_abar, t)
        return eps, x0

    def timesteps(self, sampler, steps):
        """Timesteps visited, from high to low noise."""
        if sampler == "ddpm":
            return list(range(self.T - 1, -1, -1))
        steps = min(steps, self.T)
        return sorted(set(np.linspace(0, self.T - 1, steps).round().astype(int).tolist()), reverse=True)

    @torch.no_grad()
    def sample_progressive(self, model, shape, sampler="ddim", steps=100, generator=None):
        """Yields (t, x_t, x0_hat) after every denoising step."""
        randn = lambda: torch.randn(shape, device=self.device, generator=generator)
        x = randn()
        ts = self.timesteps(sampler, steps)
        for i, t_int in enumerate(ts):
            t = torch.full((shape[0],), t_int, device=self.device, dtype=torch.long)
            eps, x0 = self.predict(model, x, t)
            if sampler == "ddpm":
                mean = self._at(self.post_coef_x0, t) * x0 + self._at(self.post_coef_xt, t) * x
                x = mean + (torch.exp(0.5 * self._at(self.post_log_var, t)) * randn() if t_int > 0 else 0)
            else:
                a_prev = self.abar[ts[i + 1]] if i + 1 < len(ts) else torch.ones((), device=self.device)
                x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
            yield t_int, x, x0

    def sample(self, model, shape, sampler="ddim", steps=100, generator=None):
        """(B, C, H, W) samples in [-1, 1]."""
        x = None
        for _, x, _ in self.sample_progressive(model, shape, sampler, steps, generator):
            pass
        return x.clamp(-1, 1)


def amp_dtype_for(device):
    """bf16 where supported (no loss scaling needed), fp16 on older GPUs, else full precision."""
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def load_trained(path, device):
    """Checkpoint -> (EMA model in eval mode, diffusion, checkpoint dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = UNet(ckpt["img_size"]).to(device)
    model.load_state_dict(ckpt["ema"]["model"])
    model.eval().requires_grad_(False)
    return model, GaussianDiffusion(device), ckpt
