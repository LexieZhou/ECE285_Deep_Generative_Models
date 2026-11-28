"""FID and Inception Score of a trained diffusion model, with a real-vs-real baseline and a memorization check.

    python fid_is.py --ckpt outputs/run1/best.pt                              # DDIM, 100 steps
    python fid_is.py --ckpt outputs/run1/best.pt --sampler ddpm               # full 1000-step ancestral sampling
    python fid_is.py --ckpt outputs/run1/best.pt --steps 25 50 100 250        # FID vs. number of DDIM steps

With ~5k images, each side has half the dataset (~2,589 images), so that each of 3 seeds can draw two
disjoint real halves: one is the reference for the generated images, the other gives the real-vs-real
baseline (the score a perfect generator would get at this sample size).

Memorization: a diffusion model trained on few images can reproduce them. For every generated image, we find
its nearest neighbour in the reference half (pixel L2, over all 8 rotations/flips, since training used them),
and compare those distances with the same statistic for the other real half. If generated images were copies,
their distances would be far smaller than real-to-real ones. nn_<tag>.png shows samples next to their
nearest training images (over the whole dataset).
"""
import argparse
import json
import os

import torch
from torchvision.utils import save_image

from dataset import HistoDataset
from diffusion import load_trained
from metrics import fid, generate, inception_outputs, inception_score, load_inception, real_batches
from model import get_device

SEEDS = [0, 1, 2]  # scores are reported as mean and std over seeds
GEN_BATCH = 250    # batch size when sampling


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="outputs/run1/best.pt")
    p.add_argument("--sampler", choices=["ddim", "ddpm"], default="ddim", help="ddpm always uses all 1000 steps")
    p.add_argument("--steps", type=int, nargs="+", default=[100], help="DDIM steps; several values = one result each")
    return p.parse_args()


def mean_std(values):
    t = torch.tensor(values, dtype=torch.float64)
    return t.mean().item(), (t.std().item() if len(values) > 1 else 0.0)


def dihedral(x):
    """All 8 rotations/flips of a (B, C, H, W) batch."""
    out = []
    for flipped in (x, x.flip(-1)):
        out += [torch.rot90(flipped, k, dims=(2, 3)) for k in range(4)]
    return out


@torch.no_grad()
def nearest(queries, refs, device, k=1, chunk=1024):
    """For each query (N, C, H, W) in [0, 1]: the k closest refs over all 8 rotations/flips of each ref.
    Returns (distances (N, k) as RMS pixel distance in [0, 1] units, indices (N, k))."""
    q = queries.to(device).flatten(1)
    q_sq = (q ** 2).sum(1, keepdim=True)
    cols = []
    for start in range(0, len(refs), chunk):
        sq = []
        for r in dihedral(refs[start:start + chunk].to(device)):
            r = r.flatten(1)
            sq.append(q_sq - 2 * q @ r.T + (r ** 2).sum(1)[None])
        cols.append(torch.stack(sq).amin(0))  # (N, chunk): best rotation/flip of each ref
    d, i = torch.cat(cols, 1).clamp(min=0).topk(k, dim=1, largest=False)
    return (d / q.shape[1]).sqrt().cpu(), i.cpu()


def main():
    args = parse_args()
    if args.sampler == "ddpm":
        args.steps = [1000]
    device = get_device()
    model, diffusion, ckpt = load_trained(args.ckpt, device)
    real_set = HistoDataset(ckpt["args"]["data"])
    img_size = ckpt["img_size"]
    n = len(real_set) // 2
    inception = load_inception(device)
    print(f"device: {device} | {args.ckpt} (step {ckpt['step']}) | {n} images per side x {len(SEEDS)} seeds")

    all_real = torch.cat(list(real_batches(real_set, list(range(len(real_set))), 500)))  # (N, 3, H, W) in [0, 1]
    out_dir = os.path.dirname(args.ckpt)
    stem = os.path.splitext(os.path.basename(args.ckpt))[0]
    real_cache = {}
    for steps in args.steps:
        tag = f"{stem}_{args.sampler}{steps}"
        per_seed = []
        for seed in SEEDS:
            perm = torch.randperm(len(real_set), generator=torch.Generator().manual_seed(seed))
            ref_idx, other_idx = perm[:n], perm[n:2 * n]
            if seed not in real_cache:  # the real features don't depend on the sampler
                real_cache[seed] = (inception_outputs(inception, [all_real[ref_idx]], device),
                                    inception_outputs(inception, [all_real[other_idx]], device))
            ref_f, other_f = real_cache[seed]
            fake = torch.cat([x.cpu() for x in generate(model, diffusion, n, GEN_BATCH, img_size, seed=seed,
                                                        sampler=args.sampler, steps=steps)])
            fake_f = inception_outputs(inception, [fake], device)
            d_fake = nearest(fake, all_real[ref_idx], device)[0][:, 0]
            d_real = nearest(all_real[other_idx], all_real[ref_idx], device)[0][:, 0]
            scores = {
                "seed": seed,
                "fid": fid(fake_f, ref_f),
                "fid_real_baseline": fid(other_f, ref_f),
                "is": inception_score(fake_f),
                "is_real": inception_score(ref_f),
                "nn_dist_generated": d_fake.median().item(),
                "nn_dist_real": d_real.median().item(),
            }
            per_seed.append(scores)
            print(f"[{tag}] " + ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                                          for k, v in scores.items()), flush=True)
            if seed == SEEDS[0]:
                save_image(fake[:64], os.path.join(out_dir, f"generated_{tag}.png"), nrow=8)
                # 8 samples, each followed by its 3 nearest images in the whole dataset
                _, top = nearest(fake[:8], all_real, device, k=3)
                rows = [img for k in range(8) for img in [fake[k], *all_real[top[k]]]]
                save_image(torch.stack(rows), os.path.join(out_dir, f"nn_{tag}.png"), nrow=4, padding=2, pad_value=1)

        results = {"ckpt": args.ckpt, "step": ckpt["step"], "sampler": args.sampler, "steps": steps,
                   "n_per_side": n, "seeds": SEEDS}
        for k in ("fid", "fid_real_baseline", "is", "is_real", "nn_dist_generated", "nn_dist_real"):
            m, s = mean_std([r[k] for r in per_seed])
            results[k] = {"mean": m, "std": s}
            print(f"{k:<20} {m:8.4f} ± {s:.4f}")
        results["per_seed"] = per_seed
        with open(os.path.join(out_dir, f"fid_is_{tag}.json"), "w") as f:
            json.dump(results, f, indent=2)
        print(f"wrote fid_is_{tag}.json, generated_{tag}.png and nn_{tag}.png to {out_dir}")


if __name__ == "__main__":
    main()
