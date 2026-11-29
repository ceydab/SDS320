import torch
from geoai.change_detection import ChangeStarDetection
from torchange.models import changestar_1xd


def load_changestar(model_name, device, checkpoint=None):
    """Load the pretrained ChangeStar weights (downloaded on first use) and optionally a fine-tuned checkpoint.
    GeoAI's detector is only used to build and download the model, we train and run the bare network."""
    detector = ChangeStarDetection(model_name=model_name)
    model = detector.model.to(device)
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location=device))
    return model


def change_output(model, pre, post):
    """Change map for a pre/post pair, shape (B, 1, H, W).
    Train mode: logits (use with BCE-with-logits). Eval mode: probabilities.
    We call encoder + head directly because the model's own forward() computes its loss in train mode
    and the pretrained config has no 'change' loss term."""
    x = torch.cat([pre, post], dim=1)                                   # (B, 6, H, W): pre channels, then post
    if model.cfg.encoder.bitemporal_forward:
        feats = changestar_1xd.bitemporal_forward(model.encoder, x)
    else:
        feats = model.encoder(x)
    return model.head(*feats).change_prediction


def make_predict_fn(model, mixed_precision=True):
    """predict_fn(pre, post) -> (B, 1, H, W) probabilities, for collect_probs and with_tta.
    The caller must put the model in eval() mode first."""
    use_amp = mixed_precision and next(model.parameters()).is_cuda

    def predict(pre, post):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            return change_output(model, pre, post).float()
    return predict


def param_groups(model, lr_encoder, lr_head):
    """Two learning rates: pretrained encoder (small) and everything else (larger)."""
    enc_ids = {id(p) for p in model.encoder.parameters()}
    groups = [
        {"params": list(model.encoder.parameters()), "lr": lr_encoder},
        {"params": [p for p in model.parameters() if id(p) not in enc_ids], "lr": lr_head},
    ]
    assert sum(p.numel() for g in groups for p in g["params"]) == sum(p.numel() for p in model.parameters()), \
        "some parameters are not in any group"
    return groups