import inspect

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

MODEL_NAMES = ("early_fusion", "siamese_diff", "siamese_diff_post")


class EarlyFusion(nn.Module):
    """One U-Net on concat(pre, post) -> 6 channels (smp adapts the pretrained first conv)."""

    def __init__(self, encoder, weights):
        super().__init__()
        self.net = smp.Unet(encoder, encoder_weights=weights, in_channels=6, classes=1)

    def forward(self, pre, post):
        return self.net(torch.cat([pre, post], dim=1))


class SiameseDiff(nn.Module):
    """Shared encoder on pre and post, fuse features per scale, reuse the smp U-Net decoder.
    fusion="diff":      |f_pre - f_post|
    fusion="diff_post": 1x1 conv over concat(f_post, |f_pre - f_post|)
    """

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
        if self.fusion == "diff":
            feats = [torch.abs(a - b) for a, b in zip(fa, fb)]
        else:
            feats = [m(torch.cat([b, torch.abs(a - b)], 1)) for m, a, b in zip(self.mix, fa, fb)]
        d = self.decoder(*feats) if self._star else self.decoder(feats)
        return self.head(d)


def build_model(name, encoder="resnet34", weights="imagenet"):
    if name == "early_fusion":
        return EarlyFusion(encoder, weights)
    if name == "siamese_diff":
        return SiameseDiff(encoder, weights, "diff")
    if name == "siamese_diff_post":
        return SiameseDiff(encoder, weights, "diff_post")
    raise ValueError(f"unknown model {name!r}, expected one of {MODEL_NAMES}")