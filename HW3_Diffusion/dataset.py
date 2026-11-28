import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class HistoDataset(Dataset):
    """Images from the .npy written by prepare_data.py, as (3, H, W) float tensors in [-1, 1].

    With augment, each image gets a random 90-degree rotation and a random horizontal flip (8 variants).
    A tissue slide has no "up" and no handedness, so every variant is an equally valid histology image.
    With only ~5k images this is the main defence against the model memorizing the training set.
    """

    def __init__(self, npy_path, augment=False):
        # mmap: the array stays on disk and pages are read on demand, so DataLoader workers share it
        self.images = np.load(npy_path, mmap_mode="r")  # (N, H, W, 3) uint8
        self.augment = augment

    def __len__(self):
        return len(self.images)

    @property
    def img_size(self):
        return self.images.shape[1]

    def __getitem__(self, i):
        x = torch.from_numpy(np.array(self.images[i])).permute(2, 0, 1).float() / 127.5 - 1.0
        if self.augment:
            if torch.rand(()) < 0.5:
                x = x.flip(-1)
            x = torch.rot90(x, int(torch.randint(4, ())), dims=(1, 2))
        return x


def infinite_loader(npy_path, batch_size):
    """Augmented training batches, forever (diffusion training is counted in steps, not epochs)."""
    loader = DataLoader(
        HistoDataset(npy_path, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        persistent_workers=True,
    )
    while True:
        yield from loader


def to_unit(x):
    """[-1, 1] (model range) -> [0, 1] (what save_image and the FID/IS code expect)."""
    return ((x + 1) / 2).clamp(0, 1)
