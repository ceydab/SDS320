
from dotenv import load_dotenv
load_dotenv()

import io

import random
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from PIL import Image
from torch.utils.data import Dataset, DataLoader


HF_ROOT = "hf://datasets/CSCRS/kate-cd/"
SPLIT_FILES = {
    "train": "data/train-00000-of-00001.parquet",
    "val":   "data/validation-00000-of-00001.parquet",
    "test":  "data/test-00000-of-00001.parquet",
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)   # ImageNet statistics
STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def load_splits(verbose=True):
    """Return {"train": df, "val": df, "test": df} from the KATE-CD parquet files."""
    dfs = {name: pd.read_parquet(HF_ROOT + path)
           for name, path in SPLIT_FILES.items()}
    if verbose:
        print({k: len(v) for k, v in dfs.items()})
    return dfs


def to_pil(v):
    """Decode one image cell ({'bytes': ..., 'path': ...}) into a PIL image."""
    return Image.open(io.BytesIO(v["bytes"]))


def to_tensor(img):
    """PIL image -> float tensor (3, H, W) in [0, 1]."""
    return torch.from_numpy(np.asarray(img.convert("RGB"))).permute(2, 0, 1).float() / 255.0


def jitter(x, mode="strong"):
    """Photometric jitter, applied to each image independently.
    basic:  brightness, contrast U(0.8, 1.2), clamp.
    strong: brightness, contrast U(0.7, 1.3), per-channel gain U(0.85, 1.15), gamma U(0.7, 1.4).
    """
    if mode == "basic":
        b, c = random.uniform(0.8, 1.2), random.uniform(0.8, 1.2)
        mu = x.mean()
        return ((x - mu) * c + mu * b).clamp(0, 1)
    if mode == "strong":
        b, c = random.uniform(0.7, 1.3), random.uniform(0.7, 1.3)
        mu = x.mean()
        x = (x - mu) * c + mu * b
        x = x * torch.empty(3, 1, 1).uniform_(0.85, 1.15)
        return x.clamp(0, 1) ** random.uniform(0.7, 1.4)



def augment(pre, post, y, jitter_mode="strong"):
    """Flips and 90-degree rotations (same for pre, post and mask), then jitter on each image."""
    if random.random() < 0.5:
        pre, post, y = pre.flip(-1), post.flip(-1), y.flip(-1)
    if random.random() < 0.5:
        pre, post, y = pre.flip(-2), post.flip(-2), y.flip(-2)
    k = random.randint(0, 3)
    if k:
        pre, post, y = (t.rot90(k, (1, 2)) for t in (pre, post, y))
    return jitter(pre, jitter_mode), jitter(post, jitter_mode), y


class KateCD(Dataset):
    def __init__(self, df, train=False, jitter_mode="strong"):
        self.df = df.reset_index(drop=True)
        self.train = train
        self.jitter_mode = jitter_mode

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, i):
        r = self.df.iloc[i]
        pre, post = to_tensor(to_pil(r["pre_image"])), to_tensor(to_pil(r["post_image"]))
        y = torch.from_numpy((np.asarray(to_pil(r["label"]).convert("L")) > 0).astype(np.float32))[None]
        if self.train:
            pre, post, y = augment(pre, post, y, self.jitter_mode)
        return (pre - MEAN) / STD, (post - MEAN) / STD, y


def make_loaders(dfs, bs=8, num_workers=2, seed=0, jitter_mode="strong"):
    g = torch.Generator().manual_seed(seed)
    kw = dict(batch_size=bs, num_workers=num_workers, pin_memory=True)
    return (
        DataLoader(KateCD(dfs["train"], train=True, jitter_mode=jitter_mode),
                   shuffle=True, drop_last=True, generator=g, **kw),
        DataLoader(KateCD(dfs["val"]), **kw),     
        DataLoader(KateCD(dfs["test"]), **kw),
    )


@torch.no_grad()
def tta_predict(predict_fn, pre, post):
    """Average predict_fn over 8 views: 4 rotations x (normal, horizontally flipped).
    predict_fn(pre, post) -> (B, 1, H, W) probabilities.
    The output is mapped back to the original orientation before averaging.
    """
    acc = 0
    for k in range(4):                                    # rotate 0, 90, 180, 270 degrees
        for flip in (False, True):
            a, b = torch.rot90(pre, k, (2, 3)), torch.rot90(post, k, (2, 3))
            if flip:
                a, b = a.flip(3), b.flip(3)
            p = predict_fn(a, b).float()
            if flip:
                p = p.flip(3)                             # undo the flip first 
            acc += torch.rot90(p, -k, (2, 3))        # then undo the rotation
    return acc / 8


def with_tta(predict_fn):
    """Wrap predict_fn so it can be passed to collect_probs in metrics.py."""
    return lambda pre, post: tta_predict(predict_fn, pre, post)