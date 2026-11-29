'''
PYTHONPATH=src python -m foundation.zero_shot --limit 3 --models s1_s1c1_vitb   # quick check
PYTHONPATH=src python -m foundation.zero_shot --test
'''
import enum
if not hasattr(enum, "StrEnum"):          # Python < 3.11
    class StrEnum(str, enum.Enum):
        def __str__(self):
            return str(self.value)
    enum.StrEnum = StrEnum
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm
from geoai.change_detection import ChangeStarDetection

from common.metrics import compute_metrics
from common.utils import PROJECT_ROOT, get_logger, load_config, output_dir

SPLIT_DIRS = {"val": "val", "test": "test", "train": "train"}


def list_items(folder, split):
    """Item numbers found as <split>_<i>_pre.tif, sorted. Checks that post and label exist too."""
    folder = Path(folder)
    idx = sorted(int(re.fullmatch(rf"{split}_(\d+)_pre\.tif", p.name).group(1))
                 for p in folder.glob(f"{split}_*_pre.tif"))
    for i in idx:
        for suffix in ("post.tif", "label.png"):
            assert (folder / f"{split}_{i}_{suffix}").exists(), f"missing {split}_{i}_{suffix}"
    return idx


def predict_probs(detector, folder, split, limit=None):
    """Run the detector on each saved GeoTIFF pair. Returns probabilities and labels, (N, H, W)."""
    folder = Path(folder)
    items = list_items(folder, split)
    items = items if limit is None else items[:limit]
    P, Y = [], []
    for i in tqdm(items, desc=f"{split}", leave=False):
        prob = detector.predict(str(folder / f"{split}_{i}_pre.tif"),
                                str(folder / f"{split}_{i}_post.tif"))["change_prob"]   # (H, W) float32
        gt = np.asarray(Image.open(folder / f"{split}_{i}_label.png").convert("L")) > 0
        assert prob.shape == gt.shape, (i, prob.shape, gt.shape)
        P.append(torch.from_numpy(prob))
        Y.append(torch.from_numpy(gt))
    return torch.stack(P), torch.stack(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="changestar_ablation")
    ap.add_argument("--tif-root", default=str(PROJECT_ROOT / "data" / "tifs"))
    ap.add_argument("--models", nargs="+", help="override the model names in the config")
    ap.add_argument("--thresholds", type=float, nargs="+", help="override the thresholds in the config")
    ap.add_argument("--test", action="store_true", help="also score the test set")
    ap.add_argument("--limit", type=int, help="only the first N patches per split (quick check)")
    a = ap.parse_args()

    zs = load_config(a.config)["experiments"]["zero_shot"]
    models = a.models or zs["models"]
    thresholds = a.thresholds or zs["thresholds"]

    log = get_logger("foundation.zero_shot", output_dir("foundation", "logs") / "zero_shot.log")
    splits = ["val"] + (["test"] if a.test else [])

    rows = []
    for name in models:
        detector = ChangeStarDetection(model_name=name)
        for split in splits:
            P, Y = predict_probs(detector, Path(a.tif_root) / SPLIT_DIRS[split], split, a.limit)
            for thr in thresholds:                       # thresholds applied afterwards, no extra passes
                m = compute_metrics(P, Y, thr)
                rows.append(dict(model=name, split=split, thr=thr, n_patches=len(P), **m))
                log.info(f"{name} {split} thr={thr} IoU={m['iou_damaged']:.4f} F1={m['f1']:.4f} "
                         f"P={m['precision']:.4f} R={m['recall']:.4f}")
        del detector
        torch.cuda.empty_cache()

    out = output_dir("foundation", "results") / "zero_shot.csv"
    df = pd.DataFrame(rows).round(4)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    log.info(f"saved {out}")


if __name__ == "__main__":
    main()