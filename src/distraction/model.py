"""Shared MobileNetV3 preprocessing, labels and single-frame predictions."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from .deployment import CODES, LABELS, MEAN, PROFILES, SIZE, STD
from .onnx_runtime import load_session, run_logits
from .trt_runtime import TensorRTClassifier

# Preserve both sides of the frame. Flipping would swap left/right action classes.
PREPROCESS = transforms.Compose([
    transforms.Resize(SIZE, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def build_model(pretrained=False):
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CODES))
    return model


def load_model(path: Path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return model_from_checkpoint(checkpoint, device)


def model_from_checkpoint(checkpoint, device="cpu"):
    profile = checkpoint.get("profile", "state_farm")
    codes, labels = PROFILES[profile]
    if checkpoint["codes"] != codes or checkpoint["labels"] != labels:
        raise ValueError("模型類別順序或定義不符，請使用本專案的權重。")
    model = build_model()
    model.profile, model.codes, model.labels = profile, codes, labels
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


class OnnxClassifier:
    """One verified CPU session per recording or trial."""

    def __init__(self, path):
        self.session, self.spec = load_session(path)
        self.profile = self.spec["profile"]
        self.codes, self.labels = PROFILES[self.profile]

    def __call__(self, batch):
        return torch.from_numpy(run_logits(self.session, self.spec, batch.numpy()))


def load_inference_model(path: Path):
    """Keep inference-only formats out of the training checkpoint loader."""
    if path.suffix.lower() == ".onnx":
        return OnnxClassifier(path)
    if path.suffix.lower() == ".engine":
        return TensorRTClassifier(path)
    return load_model(path)


@torch.inference_mode()
def predict_frame(model, frame_bgr: np.ndarray | None, timestamp_ms: int):
    """Take an OpenCV uint8 BGR frame. Missing frames do not count as safe driving."""
    result = dict(timestamp_ms=timestamp_ms, valid=False, class_id=None,
                  label=None, confidence=None, probabilities=None)
    if frame_bgr is None or frame_bgr.size == 0:
        return result
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
        raise ValueError("輸入須為 H × W × 3 的 uint8 BGR 畫面。")
    image = Image.fromarray(frame_bgr[:, :, ::-1].copy())
    batch = PREPROCESS(image).unsqueeze(0)
    if not isinstance(model, (OnnxClassifier, TensorRTClassifier)):
        batch = batch.to(next(model.parameters()).device)
    probs = model(batch).softmax(dim=1)[0].tolist()
    index = int(np.argmax(probs))
    codes = getattr(model, "codes", CODES)
    labels = getattr(model, "labels", LABELS)
    result.update(valid=True, class_id=codes[index], label=labels[index],
                  confidence=probs[index], probabilities=dict(zip(codes, probs)))
    return result
