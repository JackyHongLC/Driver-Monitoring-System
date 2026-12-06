"""Shared MobileNetV3 preprocessing, labels and single-frame predictions."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

LABELS = (
    "正常駕駛", "右手傳訊息", "右手講電話", "左手傳訊息", "左手講電話",
    "操作音響", "喝飲料", "伸手到後座", "整理頭髮或化妝", "與乘客交談",
)
CODES = tuple(f"c{i}" for i in range(len(LABELS)))
PROFILES = {
    "state_farm": (CODES, LABELS),
    "sam_dd": (
        tuple(f"sam{i}" for i in range(10)),
        ("正常駕駛", "喝水", "左手講電話", "右手講電話", "左手傳訊息",
         "右手傳訊息", "整理頭髮", "調整眼鏡", "伸手到後座", "低頭"),
    ),
}
# Preserve both sides of the frame. Flipping would swap left/right action classes.
PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224), antialias=True),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_model(pretrained=False):
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CODES))
    return model


def load_model(path: Path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    codes, labels = PROFILES[checkpoint.get("profile", "state_farm")]
    if checkpoint["codes"] != codes or checkpoint["labels"] != labels:
        raise ValueError("模型類別順序或定義不符，請使用本專案的權重。")
    model = build_model()
    model.codes, model.labels = codes, labels
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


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
    batch = PREPROCESS(image).unsqueeze(0).to(next(model.parameters()).device)
    probs = model(batch).softmax(dim=1)[0].tolist()
    index = int(np.argmax(probs))
    codes = getattr(model, "codes", CODES)
    labels = getattr(model, "labels", LABELS)
    result.update(valid=True, class_id=codes[index], label=labels[index],
                  confidence=probs[index], probabilities=dict(zip(codes, probs)))
    return result
