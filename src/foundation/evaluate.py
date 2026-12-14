import enum
if not hasattr(enum, "StrEnum"):          # Python < 3.11
    class StrEnum(str, enum.Enum):
        def __str__(self):
            return str(self.value)
    enum.StrEnum = StrEnum

import argparse

import pandas as pd
import torch

from common.data_load import KateCD, load_splits, make_loaders, with_tta
from common.metrics import best_threshold, compute_metrics
from common.utils import ckpt_path, get_device, get_logger, load_config, output_dir, save_json, collect_probs
from common.visualize import show_predictions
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
    seed = cfg["seed"]
    use_tta = ec["tta"] if a.tta is None else a.tta
    report = a.thresholds or ec["report_thresholds"]
    configured_thr = ec["threshold"]

    device = get_device()
    log = get_logger("foundation.evaluate", output_dir("foundation", "logs") / f"eval_{model_name}_{tag}.log")
    dfs = load_splits()
    _, val_dl, test_dl = make_loaders(dfs, bs=cfg["data"]["batch_size"], num_workers=cfg["data"]["num_workers"])

    model = load_changestar(model_name, device, checkpoint=ckpt_path("foundation", model_name, tag)).eval()
    predict = make_predict_fn(model, mixed_precision=device == "cuda")
    predict = with_tta(predict) if use_tta else predict

    # ---- validation: threshold choice
    Pv, Yv = collect_probs(predict, val_dl, device)
    key = ec["threshold_select_by"]
    argmax_thr = best_threshold(Pv, Yv, ec["threshold_grid"], key=key)
    log.info(f"validation: best {key} at thr={argmax_thr}; configured threshold={ec['threshold']}")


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
    stem = f"{model_name}_{tag}_{'tta' if use_tta else 'plain'}"
    df = pd.DataFrame(rows).round(4)
    df.to_csv(res_dir / f"{stem}.csv", index=False)
    save_json(dict(configured_threshold=ec["threshold"], argmax_threshold=argmax_thr, select_by=key,
                   test_evaluated=a.test), res_dir / f"{stem}_threshold.json")
    print(df.to_string(index=False))

    # ---- figures
    if a.figures:
        fig_dir = output_dir("foundation", "figures")
        split, P, split_df = ("test", Pt, dfs["test"]) if a.test else ("val", Pv, dfs["val"])
        ds = KateCD(split_df)
        items = [ds[i] for i in range(4)]
        pre, post, gt = (torch.stack([it[j] for it in items]) for j in range(3))
        show_predictions(pre, post, gt, P, thr=ec["threshold"], idxs=range(4), model_name=f"changestar_{tag}",
                         save_path=str(fig_dir / f"{stem}_errors_{split}.png"))


if __name__ == "__main__":
    main()