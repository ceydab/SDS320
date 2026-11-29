'''
# quick check (on the Colab GPU): one epoch, to confirm memory and speed
PYTHONPATH=src python -m foundation.train --epochs 1

# final run (s1, seed 0, 20 epochs from the config)
PYTHONPATH=src python -m foundation.train

# the s9 ablation run, with its own checkpoint tag so nothing is overwritten
PYTHONPATH=src python -m foundation.train --model s9_s9c1_vitb --tag ft_s9
'''
import enum
if not hasattr(enum, "StrEnum"):          # Python < 3.11
    class StrEnum(str, enum.Enum):
        def __str__(self):
            return str(self.value)
    enum.StrEnum = StrEnum
import argparse
import time

import pandas as pd
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from common.data_load import load_splits, make_loaders
from common.metrics import collect_probs, compute_metrics
from common.utils import (seed_everything, get_device, load_config, ckpt_path,
                          output_dir, get_logger)
from foundation.model import load_changestar, change_output, make_predict_fn, param_groups


def dice_loss(logits, y, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    den = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (den + eps)).mean()


def train(cfg, dfs, model_name, seed, tag, epochs, log):
    device = get_device()
    tc, dc = cfg["train"], cfg["data"]
    seed_everything(seed)

    train_dl, val_dl, _ = make_loaders(dfs, bs=dc["batch_size"], num_workers=dc["num_workers"],
                                       seed=seed, jitter_mode=dc.get("jitter", "strong"))
    model = load_changestar(model_name, device)                 # pretrained weights, fresh for every run

    opt = torch.optim.AdamW(param_groups(model, tc["lr_encoder"], tc["lr_head"]),
                            weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_amp = device == "cuda" and tc.get("mixed_precision") == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    bce = nn.BCEWithLogitsLoss()
    w_bce, w_dice, eps = tc["loss"]["bce"], tc["loss"]["dice"], tc["loss"]["dice_eps"]
    clip = tc.get("grad_clip")

    ckpt = ckpt_path("foundation", model_name, tag, seed)
    predict = make_predict_fn(model, mixed_precision=use_amp)
    best, hist = -1.0, []

    for ep in range(1, epochs + 1):
        model.train()
        run, t0 = 0.0, time.time()
        for pre, post, y in tqdm(train_dl, desc=f"epoch {ep}", leave=False):
            pre, post, y = pre.to(device), post.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = change_output(model, pre, post)        # logits in train mode
            logits = logits.float()
            loss = w_bce * bce(logits, y) + w_dice * dice_loss(logits, y, eps)
            scaler.scale(loss).backward()
            if clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            run += loss.item()
        sched.step()

        model.eval()                                            # probabilities in eval mode
        Pv, Yv = collect_probs(predict, val_dl, device)
        m = compute_metrics(Pv, Yv, 0.5)
        hist.append(dict(epoch=ep, train_loss=run / len(train_dl), val_iou=m["iou_damaged"],
                         val_f1=m["f1"], val_precision=m["precision"], val_recall=m["recall"]))
        log.info(f"ep{ep:02d} loss={hist[-1]['train_loss']:.4f} val IoU={m['iou_damaged']:.4f} "
                 f"F1={m['f1']:.4f} ({time.time() - t0:.0f}s)")
        if m["iou_damaged"] > best:
            best = m["iou_damaged"]
            torch.save(model.state_dict(), ckpt)

    hist_path = output_dir("foundation", "history") / f"{model_name}_{tag}_s{seed}.csv"
    pd.DataFrame(hist).to_csv(hist_path, index=False)
    log.info(f"best val IoU {best:.4f} -> {ckpt}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="changestar_final")
    ap.add_argument("--model", help="override model name, e.g. s9_s9c1_vitb")
    ap.add_argument("--tag", help="override the checkpoint tag, e.g. ft_s9")
    ap.add_argument("--seed", type=int, help="override the seed")
    ap.add_argument("--epochs", type=int, help="override the number of epochs (use 1 for a quick check)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    model_name = a.model or cfg["model"]["name"]
    tag = a.tag or cfg["model"]["tag"]
    seed = a.seed if a.seed is not None else cfg["seed"]
    epochs = a.epochs or cfg["train"]["epochs"]

    log = get_logger("foundation.train", output_dir("foundation", "logs") / f"train_{model_name}_{tag}_s{seed}.log")
    log.info(f"model={model_name} tag={tag} seed={seed} epochs={epochs}")
    train(cfg, load_splits(), model_name, seed, tag, epochs, log)


if __name__ == "__main__":
    main()