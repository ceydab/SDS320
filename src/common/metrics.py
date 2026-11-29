import torch


def confusion_counts(P, Y, thr=0.5):
    """Pixel counts over all patches. P: probabilities, Y: bool labels, same shape."""
    pred = P > thr
    Y = Y.bool()
    return dict(
        tp=(pred & Y).sum().item(),
        fp=(pred & ~Y).sum().item(),
        fn=(~pred & Y).sum().item(),
        tn=(~pred & ~Y).sum().item(),
    )


def scores_from_counts(c, eps=1e-9):
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    iou_damaged = tp / (tp + fp + fn + eps)
    iou_background = tn / (tn + fp + fn + eps)
    return dict(
        precision=precision,
        recall=recall,
        f1=2 * tp / (2 * tp + fp + fn + eps),
        f2=5 * precision * recall / (4 * precision + recall + eps),   # recall counts twice as much
        iou_damaged=iou_damaged,
        iou_background=iou_background,
        miou=(iou_damaged + iou_background) / 2,
        accuracy=(tp + tn) / (tp + tn + fp + fn + eps),
    )


def compute_metrics(P, Y, thr=0.5):
    """All metrics for one threshold."""
    return scores_from_counts(confusion_counts(P, Y, thr))


def sweep_thresholds(P, Y, thresholds):
    """{threshold: metrics} for each threshold, to choose one on validation."""
    return {t: compute_metrics(P, Y, t) for t in thresholds}


def best_threshold(P, Y, thresholds, key="iou_damaged"):
    """Threshold that maximizes `key` (for example 'iou_damaged' or 'f2'). Use validation data only."""
    sweep = sweep_thresholds(P, Y, thresholds)
    return max(sweep, key=lambda t: sweep[t][key])


@torch.no_grad()
def collect_probs(predict_fn, loader, device):
    """Run predict_fn(pre, post) -> (B, 1, H, W) probabilities over a loader.
    Returns (P, Y) as CPU tensors. Plain, no TTA; for TTA pass a predict_fn that averages views."""
    P, Y = [], []
    for pre, post, y in loader:
        P.append(predict_fn(pre.to(device), post.to(device)).float().cpu())
        Y.append(y.bool())
    return torch.cat(P), torch.cat(Y)