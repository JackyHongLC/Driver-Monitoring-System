"""Batch-one TensorRT runner for the three dynamic, raw-output drive_trt engines."""
import json
from types import SimpleNamespace

import cv2
import numpy as np


class Boxes(SimpleNamespace):
    def __len__(self):
        return len(self.cls)


def letterbox(frame, size):
    """Match the single-image, stride-32 rectangular Ultralytics input."""
    h, w = frame.shape[:2]
    ratio = size / max(h, w)
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    if (nw, nh) != (w, h):
        frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dx, dy = (-nw) % 32, (-nh) % 32
    if dx or dy:
        frame = cv2.copyMakeBorder(frame, dy//2, dy-dy//2, dx//2, dx-dx//2,
                                   cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return frame


def postprocess(raw, shape, original, names, pose, conf, classes):
    """Decode [4 + class scores + optional keypoints, candidates] on CPU."""
    count = len(names)
    scores = raw[4:4+count]
    # Pick the winning class before applying the allowlist, including phone rechecks.
    idx = np.flatnonzero(scores.max(axis=0) > conf)
    labels = scores[:, idx].argmax(axis=0)
    if classes is not None:
        allowed = np.isin(labels, classes)
        idx, labels = idx[allowed], labels[allowed]
    probs = scores[labels, idx]
    boxes = raw[:4, idx].T.copy()
    if len(idx):
        boxes[:, :2] -= boxes[:, 2:] * .5
        shifted = boxes.copy()
        shifted[:, :2] += (labels * 7680)[:, None]
        keep = np.asarray(cv2.dnn.NMSBoxes(shifted.tolist(), probs.tolist(), conf, .7),
                          dtype=np.intp).reshape(-1)[:300]
        idx, labels, probs, boxes = idx[keep], labels[keep], probs[keep], boxes[keep]
        boxes[:, 2:] += boxes[:, :2]
    h, w = original
    gain = min(shape[0]/h, shape[1]/w)
    px, py = (shape[1]-w*gain)/2, (shape[0]-h*gain)/2
    boxes -= [round(px-.1), round(py-.1)] * 2
    boxes /= gain
    np.clip(boxes, 0, [w, h, w, h], out=boxes)
    keypoints = None
    if pose:
        points = raw[4+count:, idx].T.reshape(-1, 17, 3).copy()
        xy = points[..., :2]
        xy -= [px, py]
        xy /= gain
        np.clip(xy, 0, [w, h], out=xy)
        xy[points[..., 2] < .5] = 0
        keypoints = SimpleNamespace(data=points)
    return SimpleNamespace(boxes=Boxes(cls=labels, conf=probs, xyxy=boxes),
                           orig_shape=original, names=names, keypoints=keypoints)


class FastYOLO:
    """Each engine runs one request at a time on a dedicated cuda:0 stream."""

    def __init__(self, path, *, task):
        import tensorrt as trt
        import torch

        with open(path, 'rb') as file:
            length = int.from_bytes(file.read(4), 'little')
            if not 0 < length < 65536:
                raise ValueError('Expected a drive_trt engine with JSON metadata')
            meta = json.loads(file.read(length))
            self.names = {int(i): name for i, name in meta['names'].items()}
            self.pose = task == 'pose'
            self.size = meta['imgsz'][0]
            if (meta['task'] != task or meta['stride'] != 32 or meta['batch'] != 1
                    or meta['args']['nms'] or not meta['args']['dynamic']
                    or (self.pose and meta.get('kpt_shape') != [17, 3])):
                raise ValueError('Unsupported TensorRT model metadata')
            self.stream = torch.cuda.Stream(device='cuda:0')
            self.logger = trt.Logger(trt.Logger.ERROR)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(file.read())
        engine = self.engine
        if (engine is None or engine.num_io_tensors != 2
                or {engine.get_tensor_name(i) for i in range(2)} != {'images', 'output0'}
                or any(engine.get_tensor_dtype(n) != trt.float32 for n in ('images', 'output0'))
                or tuple(engine.get_tensor_profile_shape('images', 0)[2]) != (1, 3, self.size, self.size)):
            raise ValueError('Incompatible TensorRT bindings')
        self.ctx = engine.create_execution_context()
        self.channels = 4 + len(self.names) + (51 if self.pose else 0)
        self.shape = None
        self._set_size(self.size, self.size)
        pixels = self.size * self.size * 3
        with torch.cuda.stream(self.stream):
            self.host_rgb = torch.empty(pixels, dtype=torch.uint8, pin_memory=True)
            self.rgb = torch.empty(pixels, dtype=torch.uint8, device='cuda:0')
            self.input = torch.empty(pixels, dtype=torch.float32, device='cuda:0')
            self.output = torch.empty(self.elements, dtype=torch.float32, device='cuda:0')
            self.host_out = torch.empty(self.elements, dtype=torch.float32, pin_memory=True)
        for name, tensor in [('images', self.input), ('output0', self.output)]:
            if not self.ctx.set_tensor_address(name, tensor.data_ptr()):
                raise RuntimeError('Failed binding ' + name)

    def _set_size(self, h, w):
        if self.shape == (h, w):
            return
        if not self.ctx.set_input_shape('images', (1, 3, h, w)):
            raise ValueError('Unsupported input shape')
        shape = tuple(self.ctx.get_tensor_shape('output0'))
        if shape != (1, self.channels, 21 * (h//32) * (w//32)):
            raise ValueError(f'Unexpected YOLO output {shape}')
        self.elements = self.channels * shape[2]
        self.shape = (h, w)

    def predict(self, frame, *, conf, imgsz=None, classes=None, **options):
        import torch
        size = self.size if imgsz is None else imgsz
        if not 32 <= size <= self.size or size % 32:
            raise ValueError('Input size outside TensorRT profile')
        image = letterbox(frame, size)
        h, w = image.shape[:2]
        self._set_size(h, w)
        n = image.size
        host = self.host_rgb[:n]
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB, dst=host.numpy().reshape(image.shape))
        with torch.cuda.stream(self.stream):
            rgb = self.rgb[:n]
            rgb.copy_(host, non_blocking=True)
            tensor = self.input[:n].view(3, h, w)
            tensor.copy_(rgb.view(h, w, 3).permute(2, 0, 1))
            tensor.div_(255.)
            if not self.ctx.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError('TensorRT execution failed')
            output = self.host_out[:self.elements]
            output.copy_(self.output[:self.elements], non_blocking=True)
        self.stream.synchronize()
        raw = output.numpy().reshape(self.channels, -1)
        return [postprocess(raw, (h, w), frame.shape[:2], self.names, self.pose, conf, classes)]
