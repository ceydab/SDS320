'''
PYTHONPATH=src python -m baselines.train --model siamese_diff_post --epochs 1 --seed 0 --tag test                  # final: siamese_diff_post, seeds 0-2
PYTHONPATH=src python -m baselines.train --model early_fusion --jitter basic --tag arch    # ablation runs
'''

import argparse
import time

import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from baselines.model import build_model
from common.data_load import load_splits, make_loaders
from common.metrics import collect_probs, compute_metrics
from common.utils import (seed_everything, get_device, load_config, ckpt_path,
                          output_dir, get_logger)


def make_loss(pos_weight, device):
    pw = None if pos_weight is None else torch.tensor([float(pos_weight)], device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    dice = smp.losses.DiceLoss(mode="binary")
    return lambda logits, y: bce(logits, y) + dice(logits, y)


def train_one(cfg, dfs, model_name, seed, jitter, tag, pos_weight, log):
    device = get_device()
    tc, dc, mc = cfg["train"], cfg["data"], cfg["model"]
    seed_everything(seed)

    train_dl, val_dl, _ = make_loaders(dfs, bs=dc["batch_size"], num_workers=dc["num_workers"],
                                       seed=seed, jitter_mode=jitter)
    model = build_model(model_name, mc["encoder"], mc["weights"]).to(device)
    loss_fn = make_loss(pos_weight, device)

    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])
    use_amp = device == "cuda" and tc.get("mixed_precision") == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt = ckpt_path("baselines", model_name, tag, seed)
    predict = lambda pre, post: torch.sigmoid(model(pre, post).float())
    best, hist = -1.0, []

    for ep in range(1, tc["epochs"] + 1):
        model.train()
        run, t0 = 0.0, time.time()
        for pre, post, y in tqdm(train_dl, desc=f"{model_name} s{seed} ep{ep}", leave=False):
            pre, post, y = pre.to(device), post.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(pre, post)
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run += loss.item()
        sched.step()

        model.eval()
        Pv, Yv = collect_probs(predict, val_dl, device)
        m = compute_metrics(Pv, Yv, 0.5)
        hist.append(dict(epoch=ep, train_loss=run / len(train_dl),
                         val_iou=m["iou_damaged"], val_f1=m["f1"],
                         val_precision=m["precision"], val_recall=m["recall"]))
        log.info(f"{model_name} s{seed} ep{ep:02d} loss={hist[-1]['train_loss']:.4f} "
                 f"val IoU={m['iou_damaged']:.4f} F1={m['f1']:.4f} ({time.time() - t0:.0f}s)")
        if m["iou_damaged"] > best:
            best = m["iou_damaged"]
            torch.save(model.state_dict(), ckpt)

    hist_path = output_dir("baselines", "history") / f"{model_name}_{tag}_s{seed}.csv"
    pd.DataFrame(hist).to_csv(hist_path, index=False)
    log.info(f"best val IoU {best:.4f} -> {ckpt}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="unet_final")
    ap.add_argument("--model", help="override model name")
    ap.add_argument("--epochs", type=int, help="override the number of epochs")
    ap.add_argument("--seed", type=int, help="run one seed (default: all seeds in the config)")
    ap.add_argument("--jitter", help="override: basic | strong")
    ap.add_argument("--tag", help="override the checkpoint tag")
    ap.add_argument("--pos-weight", type=float, help="override BCE pos_weight")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    model_name = a.model or cfg["model"]["name"]
    jitter = a.jitter or cfg["data"].get("jitter", "strong")
    tag = a.tag or cfg["model"]["tag"]
    pos_weight = a.pos_weight if a.pos_weight is not None else cfg["train"]["loss"].get("pos_weight")
    seeds = [a.seed] if a.seed is not None else cfg["seeds"]

    log = get_logger("baselines.train", output_dir("baselines", "logs") / f"train_{model_name}_{tag}.log")
    dfs = load_splits()
    for seed in seeds:
        train_one(cfg, dfs, model_name, seed, jitter, tag, pos_weight, log)


if __name__ == "__main__":
    main()