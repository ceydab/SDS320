def compute_metrics(P, Y, thr=0.5, eps=1e-9):
    """compute all metrics"""
    pred = P > thr
    Y = Y.bool()

    tp=(pred & Y).sum().item()
    fp=(pred & ~Y).sum().item()
    fn=(~pred & Y).sum().item()
    tn=(~pred & ~Y).sum().item()

    tp, fp, fn, tn = ["tp"], ["fp"], ["fn"], ["tn"]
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

def best_threshold(P, Y, thresholds, key="iou_damaged"):
    """Threshold checks for validation-to decide what threshold to use."""
    sweep = {t: compute_metrics(P, Y, t) for t in thresholds}
    return max(sweep, key=lambda t: sweep[t][key])

