import inspect

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

MODEL_NAMES = ("early_fusion", "siamese_diff", "siamese_diff_post")
_SIAMESE_FUSIONS = {
    "siamese_diff": "diff",
    "siamese_diff_post": "diff_post",
}


class EarlyFusion(nn.Module):
    def __init__(self, encoder, weights):
        super().__init__()
        self.net = smp.Unet(encoder, encoder_weights=weights, in_channels=6, classes=1)

    def forward(self, pre, post):
        return self.net(torch.cat([pre, post], dim=1))


class SiameseDiff(nn.Module):

    def __init__(self, encoder, weights, fusion="diff"):
        super().__init__()
        base = smp.Unet(encoder, encoder_weights=weights, in_channels=3, classes=1)
        self.encoder, self.decoder, self.head = base.encoder, base.decoder, base.segmentation_head
        self.fusion = fusion
        # smp >= 0.5 takes a list of features; older versions take *features
        self._star = any(p.kind == p.VAR_POSITIONAL
                         for p in inspect.signature(self.decoder.forward).parameters.values())
        if fusion == "diff_post":
            self.mix = nn.ModuleList([nn.Conv2d(2 * c, c, 1) for c in self.encoder.out_channels])

    def forward(self, pre, post):
        fa, fb = self.encoder(pre), self.encoder(post)
        diffs = [torch.abs(a - b) for a, b in zip(fa, fb)]
        if self.fusion == "diff":
            feats = diffs
        else:
            feats = [m(torch.cat([b, d], dim=1)) for m, b, d in zip(self.mix, fb, diffs)]
        d = self.decoder(*feats) if self._star else self.decoder(feats)
        return self.head(d)


def build_model(name, encoder="resnet34", weights="imagenet"):
    if name == "early_fusion":
        return EarlyFusion(encoder, weights)
    if name in _SIAMESE_FUSIONS:
        return SiameseDiff(encoder, weights, _SIAMESE_FUSIONS[name])
    raise ValueError(f"unknown model {name!r}, expected one of {MODEL_NAMES}")