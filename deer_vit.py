"""Self-contained predictor for the deployment `vit_base_dinov3` checkpoint.

Depends only on torch, timm (>= 1.0.20, for DINOv3), numpy and opencv, so it
can be copied into the website as is. It mirrors the training harness exactly:

  - model:  timm `vit_base_patch16_dinov3` (pooled, num_classes=0)
            -> LayerNorm(768) -> the harness `_head` (768-512-256-5)
            (src/buck/benchmark/architectures.py: TimmClassifier, _head)
  - input:  BGR file -> RGB -> cv2.resize to 256x256 with INTER_AREA
            -> /255 -> ImageNet mean/std (src/buck/benchmark/data.py:
            decode_images, _to_tensor)

Note the website's current code resizes with cv2's default INTER_LINEAR; use
`preprocess` here instead so inputs match training.
"""
import cv2
import numpy as np
import timm
import torch
import torch.nn as nn

TIMM_NAME = "vit_base_patch16_dinov3"
SIZE = 256
CLASS_AGES = (1.5, 2.5, 3.5, 4.5, 5.5)
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)


class DeerViT(nn.Module):
    """Same module tree as the harness's TimmClassifier, so state dicts load strictly."""

    def __init__(self, num_classes=5, dropout=0.3, width=768):
        super().__init__()
        self.backbone = timm.create_model(TIMM_NAME, pretrained=False, num_classes=0)
        self.classifier = nn.Sequential(
            nn.LayerNorm(width),
            nn.Sequential(
                nn.Dropout(dropout), nn.Linear(width, 512), nn.ReLU(inplace=True),
                nn.Dropout(dropout * 0.5), nn.Linear(512, 256), nn.ReLU(inplace=True),
                nn.Dropout(dropout * 0.25), nn.Linear(256, num_classes),
            ),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


def load(path, device="cpu"):
    ck = torch.load(path, map_location="cpu")
    model = DeerViT(num_classes=len(ck.get("class_ages", CLASS_AGES)))
    state = {k: v.float() if v.is_floating_point() else v for k, v in ck["model_state_dict"].items()}
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def preprocess(image_bgr):
    """uint8 BGR (as from cv2.imread / cv2.imdecode) -> (1,3,256,256) float tensor, and the
    256x256 RGB image used for display."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    x = (rgb.astype(np.float32).transpose(2, 0, 1) / 255.0 - MEAN) / STD
    return torch.from_numpy(x).unsqueeze(0), rgb


@torch.no_grad()
def predict(model, image_bgr):
    x, _ = preprocess(image_bgr)
    p = torch.softmax(model(x.to(next(model.parameters()).device)).float(), 1)[0].cpu().numpy()
    k = int(p.argmax())
    return {"age": CLASS_AGES[k], "confidence": float(p[k]), "all_probabilities": p.tolist()}


def heatmap(model, image_bgr, class_idx=None):
    """Token Grad-CAM on the last transformer block. Returns (cam 256x256 in [0,1], rgb).

    The website's GradCAM hooks the last nn.Conv2d, which in a ViT is the patch
    embedding (before any reasoning happens), so it cannot be reused here.
    """
    x, rgb = preprocess(image_bgr)
    x = x.to(next(model.parameters()).device)
    store = {}
    block = model.backbone.blocks[-1]
    h1 = block.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    h2 = block.register_full_backward_hook(lambda m, gi, go: store.__setitem__("g", go[0]))
    try:
        model.zero_grad()
        x.requires_grad_(True)  # full backward hooks need a grad-requiring input
        logits = model(x)
        k = int(logits.argmax(1)) if class_idx is None else class_idx
        logits[0, k].backward()
    finally:
        h1.remove(); h2.remove()
    n = model.backbone.num_prefix_tokens
    a, g = store["a"][0, n:].detach(), store["g"][0, n:].detach()  # (tokens, C)
    cam = torch.relu((a * g.mean(0, keepdim=True)).sum(1))
    side = int(round(cam.numel() ** 0.5))
    cam = cam.reshape(side, side).cpu().numpy()
    cam = cam / cam.max() if cam.max() > 0 else cam
    return cv2.resize(cam, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC).clip(0, 1), rgb
