"""Train a DDPM on the histopathology images.

    python train.py --out_dir outputs/run1
    python train.py --out_dir outputs/run1 --resume      # continue from last.pt after a crash (or with a larger --steps)
"""
import argparse
import csv
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")  # no display on the server
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import save_image

from dataset import HistoDataset, infinite_loader, to_unit
from diffusion import GaussianDiffusion
from metrics import fid, generate, inception_outputs, inception_score, load_inception, real_batches
from model import EMA, UNet, get_device

# Fixed settings (edit here if a run shows they need changing). U-Net and diffusion settings live in model.py
# and diffusion.py: 38.3M-parameter U-Net, T = 1000, linear betas, eps-prediction.
LR = 2e-4             # AdamW, no weight decay
WARMUP = 1000         # linear lr warmup steps, then constant
GRAD_CLIP = 1.0
EMA_DECAY = 0.9999
LOG_EVERY = 100       # average the loss over this many steps per log row
SAMPLE_EVERY = 5000   # sample grid, loss plot and last.pt
SAMPLE_STEPS = 100    # DDIM steps for the sample grids
FID_EVERY = 10000     # quick FID of the EMA model, to pick best.pt
FID_N = 2000          # images per side for the quick FID
FID_STEPS = 50        # DDIM steps for the quick FID
CKPT_EVERY = 20000    # keep a copy of the EMA weights
GEN_BATCH = 250       # batch size when sampling
N_BUCKETS = 4         # the loss is also logged separately for each quarter of [0, T)
SEED = 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/histo_64.npy", help="written by prepare_data.py")
    p.add_argument("--out_dir", default="outputs/run1")
    p.add_argument("--steps", type=int, default=80000, help="total optimizer steps (~80 steps per epoch)")
    p.add_argument("--batch_size", type=int, default=64, help="lower it if the GPU runs out of memory")
    p.add_argument("--resume", action="store_true", help="continue from out_dir/last.pt")
    return p.parse_args(argv)


class Tee:
    """Writes to several streams at once, so console output also lands in a log file."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def write_csv(rows, path):
    if rows:
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def smooth(y, k):
    """Moving average over k points (shorter at the start)."""
    y = np.asarray(y, dtype=float)
    c = np.cumsum(np.insert(y, 0, 0.0))
    idx = np.arange(1, len(y) + 1)
    lo = np.maximum(idx - k, 0)
    return (c[idx] - c[lo]) / (idx - lo)


def plot_history(history, fid_history, path, T):
    steps = np.array([h["step"] for h in history])
    k = max(1, len(history) // 50)
    n_panels = 3 if fid_history else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 4))
    y = [h["loss"] for h in history]
    axes[0].plot(steps, y, alpha=0.3, color="C0")
    axes[0].plot(steps, smooth(y, k), color="C0", label="loss (smoothed)")
    axes[0].set_yscale("log")
    axes[0].set_title("Training loss (MSE)")
    q = T // N_BUCKETS
    for b in range(N_BUCKETS):
        y = [h[f"loss_q{b}"] for h in history]
        axes[1].plot(steps, smooth(y, k), label=f"t in [{b * q}, {(b + 1) * q})")
    axes[1].set_yscale("log")
    axes[1].set_title("Loss by timestep range (smoothed)")
    if fid_history:
        axes[2].plot([h["step"] for h in fid_history], [h["fid"] for h in fid_history], marker="o")
        axes[2].set_title("Quick FID of EMA model (lower is better)")
    for ax in axes:
        ax.set_xlabel("step")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    torch.manual_seed(SEED)
    device = get_device()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    os.makedirs(os.path.join(args.out_dir, "samples"), exist_ok=True)
    last_path = os.path.join(args.out_dir, "last.pt")
    if not args.resume:
        constants = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))}
        config = {**vars(args), **constants}
        with open(os.path.join(args.out_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)
    log_file = open(os.path.join(args.out_dir, "train.log"), "a" if args.resume else "w", buffering=1)
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)  # keep tracebacks in the log too

    real_set = HistoDataset(args.data)
    img_size, n_images = real_set.img_size, len(real_set)
    loader = infinite_loader(args.data, args.batch_size)
    iters_per_epoch = n_images // args.batch_size
    model = UNet(img_size).to(device)
    ema = EMA(model, EMA_DECAY)
    diffusion = GaussianDiffusion(device)
    print(f"device: {device} | amp: {diffusion.amp_dtype} | {n_images} images of {img_size}x{img_size} | "
          f"{iters_per_epoch} steps per epoch, {args.steps} steps = {args.steps / iters_per_epoch:.0f} epochs")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP))
    scaler = torch.amp.GradScaler(device.type, enabled=diffusion.amp_dtype == torch.float16)  # only fp16 needs loss scaling
    print(f"U-Net: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")

    history, fid_history = [], []
    step, best_fid = 0, float("inf")
    if args.resume:
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        scaler.load_state_dict(ckpt["scaler"])
        history, fid_history = ckpt["history"], ckpt["fid_history"]
        step, best_fid = ckpt["step"], ckpt["best_fid"]
        torch.set_rng_state(ckpt["rng"].cpu())  # map_location moved it to the device
        if device.type == "cuda" and ckpt.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng"].cpu())
        print(f"resumed from step {step}")

    # Quick FID of the EMA model against a fixed real subset, to choose best.pt
    inception = load_inception(device)
    fid_n = min(FID_N, n_images)
    idx = torch.randperm(n_images, generator=torch.Generator().manual_seed(0))[:fid_n].tolist()
    real_feats = inception_outputs(inception, real_batches(real_set, idx, 250), device)

    # Same noise for every sample grid, so the grids show how the model evolves
    def sample_grid(path):
        gen = torch.Generator(device=device).manual_seed(1234)
        x = diffusion.sample(ema.model, (64, 3, img_size, img_size), "ddim", SAMPLE_STEPS, generator=gen)
        save_image(to_unit(x), path, nrow=8)

    def checkpoint(extra=None):
        return {"ema": ema.state_dict(), "args": vars(args), "img_size": img_size, "step": step, **(extra or {})}

    loss_sum = torch.zeros((), device=device)
    gnorm_sum = torch.zeros((), device=device)
    bucket_sum = torch.zeros(N_BUCKETS, device=device)
    bucket_cnt = torch.zeros(N_BUCKETS, device=device)
    n_acc, t0, paused = 0, time.time(), 0.0  # paused: time spent sampling/evaluating, left out of it/s
    model.train()
    while step < args.steps:
        x0 = next(loader).to(device, non_blocking=True)
        loss, t, per_sample = diffusion.loss(model, x0)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(opt)
        scaler.update()
        sched.step()
        ema.update(model)
        step += 1

        # Accumulate on the device; syncing with .item() every step would stall the GPU
        loss_sum += loss.detach()
        gnorm_sum += gnorm.detach()
        b = (t * N_BUCKETS) // diffusion.T
        bucket_sum.index_add_(0, b, per_sample.detach())
        bucket_cnt.index_add_(0, b, torch.ones_like(per_sample))
        n_acc += 1

        if step % LOG_EVERY == 0:
            row = {"step": step, "epoch": round(step / iters_per_epoch, 2), "loss": loss_sum.item() / n_acc,
                   "grad_norm": gnorm_sum.item() / n_acc, "lr": sched.get_last_lr()[0]}
            for k, v in enumerate((bucket_sum / bucket_cnt.clamp(min=1)).tolist()):
                row[f"loss_q{k}"] = v
            if not np.isfinite(row["loss"]):
                raise RuntimeError(f"non-finite loss at step {step}")
            history.append(row)
            elapsed = time.time() - t0 - paused
            eta_h = (args.steps - step) * elapsed / n_acc / 3600
            print(f"step {step:7d} | epoch {row['epoch']:7.1f} | loss {row['loss']:.4f} | "
                  f"grad {row['grad_norm']:.3f} | lr {row['lr']:.2e} | {n_acc / elapsed:5.1f} it/s | "
                  f"ETA {eta_h:.1f} h", flush=True)
            loss_sum.zero_(); gnorm_sum.zero_(); bucket_sum.zero_(); bucket_cnt.zero_()
            n_acc, t0, paused = 0, time.time(), 0.0

        last = step == args.steps
        t_eval = time.time()
        if step % SAMPLE_EVERY == 0 or last:
            sample_grid(os.path.join(args.out_dir, "samples", f"step{step:07d}.png"))

        if step % FID_EVERY == 0 or last:
            fake_feats = inception_outputs(inception, generate(ema.model, diffusion, fid_n, GEN_BATCH, img_size,
                                                               seed=0, steps=FID_STEPS), device)
            score, is_score = fid(fake_feats, real_feats), inception_score(fake_feats)
            fid_history.append({"step": step, "fid": score, "is": is_score})
            write_csv(fid_history, os.path.join(args.out_dir, "fid_history.csv"))
            msg = f"step {step:7d} | quick FID {score:.4f}, IS {is_score:.3f} (DDIM {FID_STEPS}, n={fid_n})"
            if score < best_fid:
                best_fid = score
                torch.save(checkpoint({"quick_fid": score}), os.path.join(args.out_dir, "best.pt"))
                msg += " (best)"
            print(msg, flush=True)

        if step % LOG_EVERY == 0 or last:
            write_csv(history, os.path.join(args.out_dir, "history.csv"))
        if step % SAMPLE_EVERY == 0 or last:
            plot_history(history, fid_history, os.path.join(args.out_dir, "loss_curve.png"), diffusion.T)
        if step % CKPT_EVERY == 0:
            torch.save(checkpoint(), os.path.join(args.out_dir, f"ema_step{step:07d}.pt"))
        if step % SAMPLE_EVERY == 0 or last:
            # Everything needed to resume
            torch.save(checkpoint({
                "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "scaler": scaler.state_dict(), "history": history, "fid_history": fid_history,
                "best_fid": best_fid, "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
            }), last_path)
        paused += time.time() - t_eval

    print(f"best quick FID {best_fid:.4f} -> {os.path.join(args.out_dir, 'best.pt')}")


if __name__ == "__main__":
    main()
