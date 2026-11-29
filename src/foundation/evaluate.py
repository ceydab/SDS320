'''
# validation only (default): sweep plus the reported thresholds, nothing touches test
PYTHONPATH=src python -m foundation.evaluate

# final result, once: adds the test set and the figures
PYTHONPATH=src python -m foundation.evaluate --test --figures
python -m foundation.evaluate --no-tta --figures
# the s9 ablation checkpoint
PYTHONPATH=src python -m foundation.evaluate --model s9_s9c1_vitb --tag ft_s9
'''
import enum
if not hasattr(enum, "StrEnum"):          # Python < 3.11
    class StrEnum(str, enum.Enum):
        def __str__(self):
            return str(self.value)
    enum.StrEnum = StrEnum

import argparse

import pandas as pd
import torch

from common.data_load import KateCD, load_splits, make_loaders
from common.metrics import best_threshold, collect_probs, compute_metrics, sweep_thresholds
from common.tta import with_tta
from common.utils import ckpt_path, get_device, get_logger, load_config, output_dir, save_json
from common.visualize import plot_threshold_sweep, show_predictions
from foundation.model import load_changestar, make_predict_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="changestar_final")
    ap.add_argument("--model", help="override model name")
    ap.add_argument("--tag", help="override checkpoint tag")
    ap.add_argument("--seed", type=int, help="override seed")
    ap.add_argument("--tta", action=argparse.BooleanOptionalAction, default=None, help="override eval.tta")
    ap.add_argument("--thresholds", type=float, nargs="+", help="override eval.report_thresholds")
    ap.add_argument("--test", action="store_true",
                    help="also score the test set. Do this ONCE, after every choice is fixed on validation")
    ap.add_argument("--figures", action="store_true", help="save the threshold sweep and error-map figures")
    a = ap.parse_args()

    cfg = load_config(a.config)
    ec = cfg["eval"]
    model_name = a.model or cfg["model"]["name"]
    tag = a.tag or cfg["model"]["tag"]
    seed = a.seed if a.seed is not None else cfg["seed"]
    use_tta = ec["tta"] if a.tta is None else a.tta
    report = a.thresholds or ec["report_thresholds"]

    device = get_device()
    log = get_logger("foundation.evaluate", output_dir("foundation", "logs") / f"eval_{model_name}_{tag}_s{seed}.log")
    dfs = load_splits()
    _, val_dl, test_dl = make_loaders(dfs, bs=cfg["data"]["batch_size"], num_workers=cfg["data"]["num_workers"])

    model = load_changestar(model_name, device, checkpoint=ckpt_path("foundation", model_name, tag, seed)).eval()
    predict = make_predict_fn(model, mixed_precision=device == "cuda")
    predict = with_tta(predict) if use_tta else predict

    # ---- validation: sweep the thresholds, this is where the threshold is chosen
    Pv, Yv = collect_probs(predict, val_dl, device)
    sweep = sweep_thresholds(Pv, Yv, ec["threshold_grid"])
    key = ec["threshold_select_by"]
    argmax_thr = best_threshold(Pv, Yv, ec["threshold_grid"], key=key)
    log.info(f"validation: best {key} at thr={argmax_thr}; configured threshold={ec['threshold']}")
    if argmax_thr != ec["threshold"]:
        log.info("note: the configured threshold differs from the argmax. It was a manual choice "
                 f"on the {key} plateau, and the configured value is the one used for reporting.")

    # ---- results at the reported thresholds
    splits = [("val", Pv, Yv)]
    if a.test:
        Pt, Yt = collect_probs(predict, test_dl, device)
        splits.append(("test", Pt, Yt))

    rows = []
    for split, P, Y in splits:
        for thr in report:
            m = compute_metrics(P, Y, thr)
            rows.append(dict(model=model_name, tag=tag, seed=seed, tta=use_tta, split=split, thr=thr, **m))
            log.info(f"{split} thr={thr} IoU={m['iou_damaged']:.4f} F1={m['f1']:.4f} F2={m['f2']:.4f} "
                     f"P={m['precision']:.4f} R={m['recall']:.4f}")

    res_dir = output_dir("foundation", "results")
    stem = f"{model_name}_{tag}_s{seed}_{'tta' if use_tta else 'plain'}"
    df = pd.DataFrame(rows).round(4)
    df.to_csv(res_dir / f"{stem}.csv", index=False)
    pd.DataFrame([{"thr": t, **m} for t, m in sweep.items()]).round(4).to_csv(res_dir / f"{stem}_val_sweep.csv", index=False)
    save_json(dict(configured_threshold=ec["threshold"], argmax_threshold=argmax_thr, select_by=key,
                   test_evaluated=a.test), res_dir / f"{stem}_threshold.json")
    print(df.to_string(index=False))

    # ---- figures
    if a.figures:
        fig_dir = output_dir("foundation", "figures")
        plot_threshold_sweep(sweep, chosen=ec["threshold"], save_path=str(fig_dir / f"{stem}_threshold_sweep_val.png"))
        split, P, split_df = ("test", Pt, dfs["test"]) if a.test else ("val", Pv, dfs["val"])
        ds = KateCD(split_df)
        items = [ds[i] for i in range(4)]
        pre, post, gt = (torch.stack([it[j] for it in items]) for j in range(3))
        show_predictions(pre, post, gt, P, thr=ec["threshold"], idxs=range(4), model_name=f"changestar_{tag}",
                         save_path=str(fig_dir / f"{stem}_errors_{split}.png"))


if __name__ == "__main__":
    main()