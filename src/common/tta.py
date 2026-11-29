import torch


@torch.no_grad()
def tta_predict(predict_fn, pre, post):
    """Average predict_fn over 8 views: 4 rotations x (normal, horizontally flipped).

    predict_fn(pre, post) -> (B, 1, H, W) probabilities.
    Each view's output is mapped back to the original orientation before averaging.
    """
    acc = 0
    for k in range(4):                                    # rotate 0, 90, 180, 270 degrees
        for flip in (False, True):
            a, b = torch.rot90(pre, k, (2, 3)), torch.rot90(post, k, (2, 3))
            if flip:
                a, b = a.flip(3), b.flip(3)
            p = predict_fn(a, b).float()
            if flip:
                p = p.flip(3)                             # undo the flip first ...
            acc = acc + torch.rot90(p, -k, (2, 3))        # ... then undo the rotation
    return acc / 8


def with_tta(predict_fn):
    """Wrap predict_fn so it can be passed to collect_probs in metrics.py."""
    return lambda pre, post: tta_predict(predict_fn, pre, post)