'''
# validation only (the default, for choosing settings)
PYTHONPATH=src python -m baselines.evaluate

# final result, once: TTA from the config, test set included, with figures
PYTHONPATH=src python -m baselines.evaluate --test --figures


python -m baselines.evaluate --model siamese_diff_post --tag test --seeds 0 --no-tta --figures
python -m baselines.evaluate --tag smoke --seeds 0 --tta        # run once: this tests the TTA code


# ablation-style evaluation: no TTA, fixed and tuned thresholds
PYTHONPATH=src python -m baselines.evaluate --model early_fusion --tag arch --no-tta --thresholds 0.5 tuned --test

python -m baselines.train --model early_fusion --jitter basic --tag arch
python -m baselines.train --model siamese_diff --jitter basic --tag arch
python -m baselines.train --model siamese_diff_post --jitter basic --tag arch
python -m baselines.train                                  # final: strong jitter, tag aug

python -m baselines.evaluate --model siamese_diff_post --tag arch --no-tta --thresholds 0.5
python -m baselines.evaluate --model siamese_diff_post --tag arch --tta
python -m baselines.evaluate --test                         # final, once

'''

import argparse

import numpy as np
import pandas as pd
import torch

from baselines.model import build_model
from common.data_load import KateCD, load_splits, make_loaders
from common.metrics import best_threshold, collect_probs, compute_metrics, sweep_thresholds
from common.tta import with_tta
from common.utils import ckpt_path, get_device, get_logger, load_config, output_dir
from common.visualize import plot_threshold_sweep, show_predictions

TUNE_GRID = [round(float(t), 2) for t in np.arange(0.10, 0.91, 0.05)]   # same grid as the original notebook


def load_model(name, mc, path, device):
    model = build_model(name, mc["encoder"], mc["weights"]).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.eval()


def resolve_thresholds(spec, Pv, Yv):
    """spec: list of numbers and/or 'tuned'. 'tuned' = best damaged-class IoU on VALIDATION."""
    out = []
    for s in spec:
        if s == "tuned":
            out.append(("tuned", best_threshold(Pv, Yv, TUNE_GRID, key="iou_damaged")))
        elif s == "tuned_f2":
            out.append(("tuned_f2", best_threshold(Pv, Yv, TUNE_GRID, key="f2")))
        else:
            out.append((str(s), float(s)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="unet_final")
    ap.add_argument("--model", help="override model name")
    ap.add_argument("--tag", help="override checkpoint tag")
    ap.add_argument("--seed", type=int, nargs="+", help="override seeds")
    ap.add_argument("--tta", action=argparse.BooleanOptionalAction, default=None, help="override eval.tta")
    ap.add_argument("--thresholds", nargs="+", help="e.g. 0.5 tuned (overrides eval.report_thresholds)")
    ap.add_argument("--test", action="store_true",
                    help="also score the test set. Do this ONCE, after every choice is fixed on validation")
    ap.add_argument("--figures", action="store_true", help="save error-map and threshold-sweep figures")
    a = ap.parse_args()

    cfg = load_config(a.config)
    model_name = a.model or cfg["model"]["name"]
    tag = a.tag or cfg["model"]["tag"]
    seeds = [a.seed if a.seed is not None else cfg["seed"]]
    use_tta = cfg["eval"]["tta"] if a.tta is None else a.tta
    spec = a.thresholds or cfg["eval"]["report_thresholds"]

    device = get_device()
    log = get_logger("baselines.evaluate", output_dir("baselines", "logs") / f"eval_{model_name}_{tag}.log")
    dfs = load_splits()
    _, val_dl, test_dl = make_loaders(dfs, bs=cfg["data"]["batch_size"], num_workers=cfg["data"]["num_workers"])

    rows, first = [], None
    for seed in seeds:
        model = load_model(model_name, cfg["model"], ckpt_path("baselines", model_name, tag, seed), device)
        predict = lambda pre, post, m=model: torch.sigmoid(m(pre, post).float())
        predict = with_tta(predict) if use_tta else predict

        Pv, Yv = collect_probs(predict, val_dl, device)
        thrs = resolve_thresholds(spec, Pv, Yv)            # thresholds are chosen on validation only
        splits = [("val", Pv, Yv)]
        if a.test:
            Pt, Yt = collect_probs(predict, test_dl, device)
            splits.append(("test", Pt, Yt))

        for split, P, Y in splits:
            for label, thr in thrs:
                m = compute_metrics(P, Y, thr)
                rows.append(dict(model=model_name, tag=tag, seed=seed, tta=use_tta, split=split,
                                 threshold=label, thr=thr, **m))
                log.info(f"s{seed} {split} thr={label}({thr:.2f}) IoU={m['iou_damaged']:.4f} "
                         f"F1={m['f1']:.4f} P={m['precision']:.4f} R={m['recall']:.4f}")
        if first is None:
            first = dict(model=model, Pv=Pv, Yv=Yv, Pt=Pt if a.test else None, thr=thrs[0][1], seed=seed)

    # ---- results: per-seed rows and a mean/std summary
    res_dir = output_dir("baselines", "results")
    stem = f"{model_name}_{tag}_{'tta' if use_tta else 'plain'}"
    df = pd.DataFrame(rows)
    df.to_csv(res_dir / f"{stem}.csv", index=False)
    print(df.round(4).to_string(index=False))

    # ---- figures (first seed only)
    if a.figures:
        fig_dir = output_dir("baselines", "figures")
        plot_threshold_sweep(sweep_thresholds(first["Pv"], first["Yv"], TUNE_GRID), chosen=first["thr"],
                             save_path=str(fig_dir / f"{stem}_threshold_sweep_val.png"))
        split, P, dl_df = ("test", first["Pt"], dfs["test"]) if a.test else ("val", first["Pv"], dfs["val"])
        ds = KateCD(dl_df)
        items = [ds[i] for i in range(4)]
        pre, post, gt = (torch.stack([it[j] for it in items]) for j in range(3))
        show_predictions(pre, post, gt, P, thr=first["thr"], idxs=range(4), model_name=model_name,
            save_path=str(fig_dir / f"{stem}_errors_{split}_s{first['seed']}.png"))


if __name__ == "__main__":
    main()