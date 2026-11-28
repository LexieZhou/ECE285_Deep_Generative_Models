"""Collect the Histopathology images, resize each once to 64x64, and store them in one uint8 .npy file.

    python prepare_data.py --src data/data-final.zip      # the Kaggle zip (no need to unzip), or the unzipped folder

The Kaggle dataset (rushilprajapati/data-final) has six classes: Blot-Gel, FACS, Histopathology, Macroscopy,
Microscopy and Non-scientific. Only images under a folder whose name contains "histopath" are kept; the
matched folders are printed first, so check that they are the right ones (about 5,179 images in total).

Each image is center-cropped to a square (the shorter side is kept whole) and resized with Lanczos filtering.
Histology has no global composition, so a crop loses nothing structural, whereas squashing would distort the
cells. Exact duplicates (identical after resizing) are kept once, and unreadable files are skipped.
Writes data/histo_64.npy, data/histo_64_meta.json and a preview grid data/histo_64_preview.png.
"""
import argparse
import hashlib
import io
import json
import os
import zipfile
from collections import Counter
from multiprocessing import Pool

import numpy as np
from PIL import Image
from tqdm import tqdm

SIZE = 64
INCLUDE = "histopath"  # case-insensitive substring of a folder name
OUT = f"data/histo_{SIZE}.npy"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
Image.MAX_IMAGE_PIXELS = None  # large scans are fine; we only shrink them


def is_image(name):
    base = os.path.basename(name)
    return os.path.splitext(base)[1].lower() in EXTS and not base.startswith("._") and "__MACOSX" not in name


def all_images(src):
    """Sorted paths of every image under src (a folder, or the members of a zip)."""
    if src.endswith(".zip"):
        with zipfile.ZipFile(src) as zf:
            names = [n for n in zf.namelist() if is_image(n)]
    else:
        names = [os.path.join(d, f) for d, _, files in os.walk(src) for f in files if is_image(f)]
    return sorted(names)


def matches(path):
    return any(INCLUDE in folder.lower() for folder in os.path.dirname(path).replace("\\", "/").split("/"))


_zip = None  # each worker opens the zip once (a ZipFile can't be shared across processes)


def init_worker(src):
    global _zip
    if src.endswith(".zip"):
        _zip = zipfile.ZipFile(src)


def load_square(path):
    """Returns ((SIZE, SIZE, 3) uint8 array, (orig_w, orig_h)), or (None, error message)."""
    try:
        with Image.open(io.BytesIO(_zip.read(path)) if _zip else path) as img:
            w, h = img.size
            img.draft("RGB", (SIZE, SIZE))  # JPEG: decode at a reduced scale straight away (never below SIZE)
            img = img.convert("RGB")  # also handles grayscale, palette and RGBA PNGs
            dw, dh = img.size
            s = min(dw, dh)
            left, top = (dw - s) // 2, (dh - s) // 2
            img = img.crop((left, top, left + s, top + s)).resize((SIZE, SIZE), Image.LANCZOS)
            return np.asarray(img, dtype=np.uint8), (w, h)
    except Exception as e:  # truncated or corrupt files
        return None, str(e)


def save_preview(arr, path, n=64, cols=8):
    idx = np.random.default_rng(0).permutation(len(arr))[:n]
    rows = (len(idx) + cols - 1) // cols
    s = arr.shape[1]
    grid = np.full((rows * (s + 2) + 2, cols * (s + 2) + 2, 3), 255, dtype=np.uint8)
    for k, i in enumerate(idx):
        r, c = divmod(k, cols)
        grid[2 + r * (s + 2):2 + r * (s + 2) + s, 2 + c * (s + 2):2 + c * (s + 2) + s] = arr[i]
    Image.fromarray(grid).save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default="data/data-final.zip", help="the Kaggle zip, or the folder it was unzipped to")
    src = p.parse_args().src

    names = all_images(src)
    assert names, f"no images found under {src}"
    folders = Counter(os.path.dirname(n) for n in names)
    items = [n for n in names if matches(n)]
    for folder, c in sorted(folders.items()):
        print(f"{'*' if matches(folder + '/x') else ' '} {c:6d}  {folder}")
    print(f"{len(items)} of {len(names)} images are in folders marked * (name contains '{INCLUDE}')")
    assert items, f"no folder matches '{INCLUDE}'; change INCLUDE at the top of this file"

    workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    arr = np.empty((len(items), SIZE, SIZE, 3), dtype=np.uint8)
    seen, kept, orig_sizes, skipped, duplicates = {}, [], [], {}, {}
    with Pool(max(1, min(16, workers or 1)), initializer=init_worker, initargs=(src,)) as pool:
        for path, (img, info) in zip(items, tqdm(pool.imap(load_square, items, chunksize=32), total=len(items))):
            if img is None:
                skipped[path] = info
                continue
            digest = hashlib.md5(img.tobytes()).hexdigest()
            if digest in seen:
                duplicates[path] = seen[digest]
                continue
            seen[digest] = path
            arr[len(kept)] = img
            kept.append(path)
            orig_sizes.append(info)

    arr = arr[:len(kept)]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.save(OUT, arr)
    stem = os.path.splitext(OUT)[0]
    save_preview(arr, stem + "_preview.png")
    short = np.array(orig_sizes).min(axis=1)
    meta = {
        "src": src, "size": SIZE, "n_images": len(kept), "n_matched": len(items),
        "n_skipped": len(skipped), "n_duplicates": len(duplicates),
        "orig_short_side": {"min": int(short.min()), "median": float(np.median(short)), "max": int(short.max())},
        "n_upsampled": int((short < SIZE).sum()),
        "folders": dict(Counter(os.path.dirname(p) for p in kept)),
        "skipped": skipped, "duplicates": duplicates,
    }
    with open(stem + "_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"saved {len(kept)} images to {OUT} | skipped {len(skipped)} unreadable, {len(duplicates)} duplicates | "
          f"original shorter side: min {short.min()}, median {np.median(short):.0f}, max {short.max()}")
    print(f"check {stem}_preview.png before training")


if __name__ == "__main__":
    main()
