# Homework 3: Generating Histopathology Images with a Diffusion Model

For this homework I implemented a denoising diffusion probabilistic model (DDPM) in PyTorch, trained it on the histopathology images of a Kaggle scientific-image dataset, generated new 64×64 tissue images from pure noise, and scored them with FID and Inception Score.

## What the homework covers

1. **Model.** A DDPM: a fixed forward process that gradually adds Gaussian noise to an image, and a U-Net trained to undo it one step at a time.
2. **Data.** The Histopathology class of [rushilprajapati/data-final](https://www.kaggle.com/datasets/rushilprajapati/data-final), a "Scientific Image Classification" dataset with six classes (Blot-Gel, FACS, Histopathology, Macroscopy, Microscopy, Non-scientific). Only the 5,179 Histopathology files are used, and the model is unconditional.
3. **Training.** The training loss curve (overall and split by timestep range), sample grids and a periodic quick FID are saved along the way.
4. **Evaluation.** FID and Inception Score are computed with PyTorch-Ignite as in its [GAN evaluation blog post](https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/), plus a nearest-neighbour check for memorized training images.

## Method

**Forward process.** With a linear noise schedule β from 1e-4 to 0.02 over T = 1000 steps and ᾱ_t = ∏ₛ≤ₜ (1 − βₛ), a noisy image at step t can be drawn in one shot:

x_t = √ᾱ_t · x₀ + √(1 − ᾱ_t) · ε,  ε ~ N(0, I)

**Training.** Sample a training image, a step t ~ Uniform{0, …, T−1} and noise ε, form x_t, and train the U-Net to predict the noise with the "simple" loss ‖ε − ε_θ(x_t, t)‖².

**Sampling.** Start from x_T ~ N(0, I) and denoise step by step. At every step the network's noise estimate gives an estimate of the clean image x̂₀, which is clipped to [−1, 1].
- `ddpm`: ancestral sampling over all 1000 steps, x_{t−1} ~ q(x_{t−1} | x_t, x̂₀) with the posterior variance β̃_t.
- `ddim` (the default for evaluation): the deterministic DDIM update, which can skip steps, for example 100 instead of 1000, with the same trained network and no retraining.

**EMA.** Samples always come from an exponential moving average of the weights (decay 0.9999, warmed up as (1 + n)/(10 + n)). The raw weights jitter from step to step, and the sampler compounds those errors over many steps.

## Model

| | U-Net |
| --- | --- |
| Input → output | noisy image x_t (3×64×64) and timestep t → predicted noise (3×64×64) |
| Resolution levels | 64 → 32 → 16 → 8, channels 128 / 256 / 256 / 256 |
| Blocks | 2 residual blocks per level in the encoder, 3 in the decoder, with skip connections between them |
| Residual block | GroupNorm → SiLU → 3×3 conv, then timestep scale-and-shift, GroupNorm → SiLU → dropout(0.1) → 3×3 conv |
| Attention | 4-head self-attention at 16×16 and in the 8×8 middle block |
| Timestep input | sinusoidal embedding → MLP (512-d), injected into every residual block |
| Parameters | 38.3M |

The last conv of every residual branch, and the output conv, start at zero, so each block starts as the identity.

## Data preparation

[prepare_data.py](prepare_data.py) keeps only the images under a folder whose name contains `histopath` (case-insensitive), so it works whatever the exact folder layout is, including train/test splits. It center-crops each image to a square and resizes it to 64×64 with Lanczos filtering. Everything goes into one uint8 array, `data/histo_64.npy` (about 60 MB). Exact duplicates (identical after resizing, for example the same image in two splits) are kept once, and unreadable files are skipped. Both are listed in `data/histo_64_meta.json`, along with the original image sizes.

**Augmentation.** During training, each image gets a random 90° rotation and a random horizontal flip (8 variants). A tissue section has no "up" and no handedness, so every variant is an equally valid histology image. With only about 5k images, this is the main defence against memorization.

## Setup (on the server)

```bash
cd HW3_Diffusion
pip install -r requirements.txt
```

The download needs a [Kaggle API token](https://www.kaggle.com/docs/api) in `~/.kaggle/kaggle.json`. The archive is about 2.5 GB, and `prepare_data.py` reads straight from the zip, so there's no need to unzip it.

```bash
kaggle datasets download -d rushilprajapati/data-final -p data     # writes data/data-final.zip
python prepare_data.py --src data/data-final.zip                   # writes data/histo_64.npy, _meta.json, _preview.png
```

The script first prints every folder in the zip with its image count, and marks the ones it keeps with `*`. Check that only the Histopathology folders are marked and that about 5,179 images match. If not, change `INCLUDE` at the top of the script. Then look at `data/histo_64_preview.png` before training. `data/` is git-ignored.

## Usage

Run every command from this folder (`HW3_Diffusion/`). On a remote server, run long jobs inside `tmux` (or with `nohup ... &`) so they survive a dropped SSH connection.

| Command | What it does |
| --- | --- |
| `python run_all.py --out_dir outputs/run1` | Trains, then runs `fid_is.py` and `sample.py` on `best.pt`. It takes the same arguments as `train.py`. |
| `python train.py --out_dir outputs/run1` | Trains only. Writes `config.json` (every setting, for the report), `train.log`, `history.csv`, `fid_history.csv`, `loss_curve.png`, a sample grid every 5k steps in `samples/`, `best.pt` (EMA weights with the lowest quick FID), `ema_stepNNNNNNN.pt` every 20k steps and `last.pt`. |
| `python train.py --out_dir outputs/run1 --resume` | Continues from `last.pt` (saved every 5k steps) after the job was killed. Pass the same arguments again. A larger `--steps` trains longer. |
| `python fid_is.py --ckpt outputs/run1/best.pt` | FID and IS over 3 seeds with a real-vs-real baseline, plus the memorization check. Writes `fid_is_<tag>.json`, `generated_<tag>.png` and `nn_<tag>.png`. |
| `python fid_is.py --ckpt outputs/run1/best.pt --steps 10 25 50 100 250` | The same, for several numbers of DDIM steps (one json per value): quality vs. sampling cost. |
| `python fid_is.py --ckpt outputs/run1/best.pt --sampler ddpm` | The same with full 1000-step DDPM sampling (about 10× slower than DDIM-100). |
| `python sample.py --ckpt outputs/run1/best.pt` | Report figures: `samples_<tag>.png`, the reverse process `reverse_xt_<tag>.png` (x_t) and `reverse_x0_<tag>.png` (x̂₀), and the forward process `forward.png`. |

`<tag>` is the checkpoint name plus the sampler, for example `best_ddim100`.

`train.py` has only five arguments: `--data`, `--out_dir`, `--steps`, `--batch_size` and `--resume`. Every other setting is a constant at the top of [train.py](train.py) (learning rate, EMA, logging and evaluation intervals), [model.py](model.py) (U-Net) or [diffusion.py](diffusion.py) (noise schedule), and can be changed there if a run shows it needs to be.

**Time.** The log prints it/s and an ETA every 100 steps, so after a minute you know how long 80k steps will take on your GPU. If it's too long, lower `--steps`. Mixed precision is on automatically on CUDA (bf16, or fp16 on GPUs without bf16). On an out-of-memory error, lower `--batch_size`.

## Hyperparameters

| Setting | Value |
| --- | --- |
| Image size | 64 × 64 RGB, center-cropped, random 90° rotations and horizontal flips |
| Diffusion | T = 1000, linear β 1e-4 → 0.02, ε-prediction, simple MSE loss |
| U-Net | 38.3M parameters, base 128 channels, multipliers (1, 2, 2, 2), attention at 16×16, dropout 0.1 |
| Optimizer | AdamW, lr 2e-4 with 1000 warmup steps then constant, no weight decay, gradient clipping at 1.0 |
| Batch size / steps | 64 / 80,000 (about 80 steps per epoch, so about 1,000 epochs) |
| EMA decay | 0.9999 |
| Sampling | DDIM, 100 steps (DDPM with 1000 steps optional) |

## Evaluation

FID and IS follow the ignite blog, as in HW2. Images are mapped from [−1, 1] to [0, 1], resized to 299×299 with PIL bilinear, and fed to ignite's default extractor, Inception-v3's **1000-way softmax**. FID on softmax probabilities is on a much smaller scale than the usual FID on 2048-d pool features, typically below 1. It can't be compared with numbers from papers, only with other runs here and with the real-vs-real baseline.

The dataset has only about 5k images, so each side of the comparison uses half of it (about 2,589 images). For each of 3 seeds, the real images are split into two disjoint halves. Generated images are scored against one half, and the other half against the same half gives the **real-vs-real baseline**: the FID a perfect generator would get at this sample size. Expect a low Inception Score even for real images: Inception's ImageNet classes don't describe tissue, so it can't spread these images over many confident classes. IS is reported because the homework asks for it, always next to the IS of real images for reference.

During training, a quick FID (2,000 vs. 2,000 images, DDIM with 50 steps, one fixed seed) is computed every 10k steps on the EMA weights, and the best checkpoint is kept as `best.pt`. The diffusion loss keeps falling slowly long after sample quality has stopped improving, so it can't be used to pick the checkpoint.

**Memorization check.** With only about 5k images, a large diffusion model can learn to reproduce its training set. For each generated image, `fid_is.py` finds the nearest real image in the reference half (RMS pixel distance, over all 8 rotations/flips) and reports the median distance. It reports the same statistic for the other real half against the reference half. If the generated median is far below the real-to-real one, the model is copying. `nn_<tag>.png` shows 8 samples (first column), each next to its 3 nearest images in the whole dataset.

## Results

*To be filled in after training on the server.*

## Files

```
HW3_Diffusion/
├── prepare_data.py  keep the Histopathology images, resize once into data/histo_64.npy
├── dataset.py       .npy dataset, rotation/flip augmentation, [-1, 1] scaling, infinite loader
├── model.py         U-Net noise predictor, EMA of the weights
├── diffusion.py     noise schedule, forward process, training loss, DDPM and DDIM samplers
├── metrics.py       ignite FID / IS helpers shared by train.py and fid_is.py
├── train.py         training loop, loss curves, sample grids, quick FID, checkpoints, resume
├── fid_is.py        final FID / IS with a real-vs-real baseline, memorization check
├── sample.py        sample grid, reverse- and forward-process figures for the report
└── run_all.py       train.py, then fid_is.py and sample.py on best.pt
```

Checkpoints (`*.pt`) and the dataset are git-ignored.
