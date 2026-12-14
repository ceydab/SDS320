import torch
from geoai.change_detection import ChangeStarDetection
from torchange.models import changestar_1xd

def load_changestar(model_name, device, checkpoint=None):
    detector = ChangeStarDetection(model_name=model_name).model.to(device)
    if checkpoint is not None:
        detector.load_state_dict(torch.load(checkpoint, map_location=device))
    return detector

def change_output(model, pre, post):
    x = torch.cat([pre, post], dim=1)                                   
    if model.cfg.encoder.bitemporal_forward:
        feats = changestar_1xd.bitemporal_forward(model.encoder, x)
    else:
        feats = model.encoder(x)
    return model.head(*feats).change_prediction


def make_predict_fn(model, mixed_precision=True):
    use_amp = mixed_precision and next(model.parameters()).is_cuda
    def predict(pre, post):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            return change_output(model, pre, post).float()
    return predict


def param_groups(model, lr_encoder, lr_head):
    enc_ids = {id(p) for p in model.encoder.parameters()}
    groups = [
        {"params": list(model.encoder.parameters()), "lr": lr_encoder},
        {"params": [p for p in model.parameters() if id(p) not in enc_ids], "lr": lr_head},
    ]
    return groups