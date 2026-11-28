"""Figures for the report from a trained checkpoint.

    python sample.py --ckpt outputs/run1/best.pt                        # DDIM, 100 steps
    python sample.py --ckpt outputs/run1/best.pt --sampler ddpm         # 1000-step ancestral sampling

Writes, next to the checkpoint:
    samples_<tag>.png         a grid of 64 generated images
    reverse_xt_<tag>.png      reverse process: each row is one sample, columns are x_t from pure noise to the image
    reverse_x0_<tag>.png      the same steps, showing the model's current estimate of the clean image x0_hat
    forward.png               forward process q(x_t | x_0) on real images at increasing t
"""
import argparse
import os

import numpy as np
import torch
from torchvision.utils import save_image

from dataset import HistoDataset, to_unit
from diffusion import load_trained
from model import get_device

N_GRID = 64  # images in the sample grid
ROWS = 6     # samples shown in the reverse/forward process figures
COLS = 10    # timesteps shown in those figures
SEED = 0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="outputs/run1/best.pt")
    p.add_argument("--sampler", choices=["ddim", "ddpm"], default="ddim")
    p.add_argument("--steps", type=int, default=100, help="DDIM steps (ddpm always uses all 1000)")
    return p.parse_args()


def main():
    args = parse_args()
    device = get_device()
    model, diffusion, ckpt = load_trained(args.ckpt, device)
    s = ckpt["img_size"]
    out_dir = os.path.dirname(args.ckpt)
    tag = f"{os.path.splitext(os.path.basename(args.ckpt))[0]}_{args.sampler}" + \
          (str(args.steps) if args.sampler == "ddim" else str(diffusion.T))
    gen = lambda: torch.Generator(device=device).manual_seed(SEED)

    # 1) sample grid
    x = diffusion.sample(model, (N_GRID, 3, s, s), args.sampler, args.steps, generator=gen())
    save_image(to_unit(x), os.path.join(out_dir, f"samples_{tag}.png"), nrow=8)

    # 2) reverse process, recorded at evenly spaced points along the sampler's trajectory
    ts = diffusion.timesteps(args.sampler, args.steps)
    keep = set(np.linspace(0, len(ts) - 1, COLS).round().astype(int).tolist())
    xts, x0s = [], []
    for i, (t, xt, x0) in enumerate(diffusion.sample_progressive(model, (ROWS, 3, s, s), args.sampler, args.steps,
                                                                 generator=gen())):
        if i in keep:
            xts.append(to_unit(xt.clamp(-1, 1)))
            x0s.append(to_unit(x0))
    # (cols, rows, ...) -> row-major grid: one row per sample, time running left to right
    for name, frames in (("reverse_xt", xts), ("reverse_x0", x0s)):
        grid = torch.stack(frames, 1).flatten(0, 1)
        save_image(grid, os.path.join(out_dir, f"{name}_{tag}.png"), nrow=len(frames), padding=1, pad_value=1)
    print(f"reverse-process columns are the states after the steps at t = {[ts[i] for i in sorted(keep)]}")

    # 3) forward process on real images
    real = HistoDataset(ckpt["args"]["data"])
    idx = torch.randperm(len(real), generator=torch.Generator().manual_seed(SEED))[:ROWS]
    x0 = torch.stack([real[i] for i in idx]).to(device)
    t_fwd = np.linspace(0, diffusion.T - 1, COLS).round().astype(int)
    noise = torch.randn(x0.shape, device=device, generator=gen())
    frames = [diffusion.q_sample(x0, torch.full((len(x0),), int(t), device=device), noise) for t in t_fwd]
    grid = torch.stack([to_unit(f) for f in frames], 1).flatten(0, 1)
    save_image(grid, os.path.join(out_dir, "forward.png"), nrow=len(frames), padding=1, pad_value=1)
    print(f"forward-process columns are t = {t_fwd.tolist()}")
    print(f"wrote samples_{tag}.png, reverse_xt_{tag}.png, reverse_x0_{tag}.png and forward.png to {out_dir}")


if __name__ == "__main__":
    main()
