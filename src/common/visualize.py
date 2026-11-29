import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from common.data_load import MEAN, STD


def denorm(x):
    """Normalized (3, H, W) tensor -> (H, W, 3) array in [0, 1] for display."""
    return (x.cpu() * STD + MEAN).clamp(0, 1).permute(1, 2, 0).numpy()


def error_map(pred, gt):
    """RGB map: white = true positive, red = false positive, blue = false negative, black = true negative."""
    pred, gt = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    err = np.zeros((*gt.shape, 3))
    err[pred & gt] = [1, 1, 1]
    err[pred & ~gt] = [1, 0, 0]
    err[~pred & gt] = [0, 0, 1]
    return err


def _finish(fig, save_path):
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    return fig


def show_predictions(pre, post, gt, prob, thr=0.5, idxs=(0, 1, 2, 3), model_name="model", save_path=None):
    """Rows of: pre | post | ground truth | probability | errors.

    pre, post: (N, 3, H, W) normalized tensors (as returned by KateCD)
    gt:        (N, 1, H, W) 0/1 masks
    prob:      (N, 1, H, W) probabilities from the model
    """
    fig, axes = plt.subplots(len(idxs), 5, figsize=(15, 3 * len(idxs)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(idxs):
        g = gt[i, 0].cpu().numpy() > 0.5
        p = prob[i, 0].cpu().numpy()
        panels = [
            (denorm(pre[i]), "pre", None),
            (denorm(post[i]), "post", None),
            (g.astype(float), "ground truth", "gray"),
            (p, f"{model_name} prob", "gray"),
            (error_map(p > thr, g), f"errors (thr={thr:.2f})", None),
        ]
        for c, (im, title, cmap) in enumerate(panels):
            axes[r, c].imshow(im, cmap=cmap, vmin=0, vmax=1)
            axes[r, c].set_title(title)
            axes[r, c].axis("off")

    fig.legend(handles=[Patch(color="red", label="false positive"),
                        Patch(color="blue", label="false negative"),
                        Patch(color="white", ec="gray", label="true positive")],
               loc="lower center", ncol=3, frameon=False)
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    return _finish(fig, save_path)


def plot_training_curves(history, save_path=None):
    """history: dict of lists, with keys 'train_loss' and 'val_iou' (one value per epoch)."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(epochs, history["train_loss"]); ax[0].set_title("train loss")
    ax[1].plot(epochs, history["val_iou"]);    ax[1].set_title("val IoU (damaged class, thr=0.5)")
    for a in ax:
        a.set_xlabel("epoch")
    plt.tight_layout()
    return _finish(fig, save_path)


def plot_threshold_sweep(sweep, chosen=None, save_path=None):
    """sweep: {threshold: metrics dict} from metrics.sweep_thresholds. chosen: threshold to mark."""
    ts = sorted(sweep)
    fig, ax = plt.subplots(figsize=(6, 4))
    for key in ("precision", "recall", "f2", "iou_damaged"):
        ax.plot(ts, [sweep[t][key] for t in ts], marker="o", label=key)
    if chosen is not None:
        ax.axvline(chosen, color="gray", linestyle="--", label=f"chosen = {chosen}")
    ax.set_xlabel("threshold"); ax.set_ylabel("score"); ax.legend()
    plt.tight_layout()
    return _finish(fig, save_path)