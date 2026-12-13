"""
YOLO detection networks in plain torch: a port of ultralytics' modules (AGPL-3.0), same module names, so ultralytics'
checkpoints load as-is (load_ultralytics_checkpoint). Inference only: no training, no fusing, no export.
An architecture is ultralytics' model yaml (e.g. YOLO11): a new one is a new config (+ its modules if new).
"""
import math
from pathlib import Path
import torch as tr
from torch import nn
from torch.nn import functional as F
from torchvision.ops import batched_nms

# ultralytics/cfg/models/11/yolo11.yaml: scales (depth, width, max_channels), layers (from, repeats, module, args)
YOLO11 = {
    "scales": {"n": (0.50, 0.25, 1024), "s": (0.50, 0.50, 1024), "m": (0.50, 1.00, 512), "l": (1.00, 1.00, 512),
               "x": (1.00, 1.50, 512)},
    "layers": [
        (-1, 1, "Conv", [64, 3, 2]), # 0-P1/2
        (-1, 1, "Conv", [128, 3, 2]), # 1-P2/4
        (-1, 2, "C3k2", [256, False, 0.25]),
        (-1, 1, "Conv", [256, 3, 2]), # 3-P3/8
        (-1, 2, "C3k2", [512, False, 0.25]),
        (-1, 1, "Conv", [512, 3, 2]), # 5-P4/16
        (-1, 2, "C3k2", [512, True]),
        (-1, 1, "Conv", [1024, 3, 2]), # 7-P5/32
        (-1, 2, "C3k2", [1024, True]),
        (-1, 1, "SPPF", [1024, 5]), # 9
        (-1, 2, "C2PSA", [1024]), # 10
        (-1, 1, "nn.Upsample", [None, 2, "nearest"]),
        ([-1, 6], 1, "Concat", [1]), # cat backbone P4
        (-1, 2, "C3k2", [512, False]), # 13
        (-1, 1, "nn.Upsample", [None, 2, "nearest"]),
        ([-1, 4], 1, "Concat", [1]), # cat backbone P3
        (-1, 2, "C3k2", [256, False]), # 16 (P3/8-small)
        (-1, 1, "Conv", [256, 3, 2]),
        ([-1, 13], 1, "Concat", [1]), # cat head P4
        (-1, 2, "C3k2", [512, False]), # 19 (P4/16-medium)
        (-1, 1, "Conv", [512, 3, 2]),
        ([-1, 10], 1, "Concat", [1]), # cat head P5
        (-1, 2, "C3k2", [1024, True]), # 22 (P5/32-large)
        ([16, 19, 22], 1, "Detect", ["nc"]), # Detect(P3, P4, P5)
    ],
}

COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
    "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)

PAD_VALUE = 114 # letterbox padding, in [0, 255], as ultralytics trains and predicts

class Conv(nn.Module):
    """conv (no bias, 'same' padding) -> batch norm -> SiLU (act=False: no activation)"""
    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, g: int = 1, act: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=1e-3, momentum=0.03) # ultralytics' BN settings, stored in its checkpoints
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x: tr.Tensor) -> tr.Tensor:
        """(B, c1, H, W) -> (B, c2, H / s, W / s)"""
        return self.act(self.bn(self.conv(x)))

class Bottleneck(nn.Module):
    """residual: x + 3x3 conv (c -> c * e) -> 3x3 conv (-> c)"""
    def __init__(self, c: int, e: float = 0.5):
        super().__init__()
        self.cv1 = Conv(c, int(c * e), 3)
        self.cv2 = Conv(int(c * e), c, 3)

    def forward(self, x: tr.Tensor) -> tr.Tensor:
        """same shape"""
        return x + self.cv2(self.cv1(x))

class C3k(nn.Module):
    """CSP: two 1x1 branches (half the channels), n bottlenecks on the 1st, concatenated -> 1x1 conv"""
    def __init__(self, c1: int, c2: int, n: int = 2, e: float = 0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1)
        self.cv2 = Conv(c1, c_, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*(Bottleneck(c_, e=1.0) for _ in range(n)))

    def forward(self, x: tr.Tensor) -> tr.Tensor:
        """(B, c1, H, W) -> (B, c2, H, W)"""
        return self.cv3(tr.cat((self.m(self.cv1(x)), self.cv2(x)), 1))

class C3k2(nn.Module):
    """CSP with 2 convs: 1x1 conv, split in 2, n blocks (C3k if c3k else Bottleneck) chained on the 2nd half, all
    intermediate outputs concatenated -> 1x1 conv"""
    def __init__(self, c1: int, c2: int, n: int = 1, c3k: bool = False, e: float = 0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(C3k(self.c, self.c) if c3k else Bottleneck(self.c) for _ in range(n))

    def forward(self, x: tr.Tensor) -> tr.Tensor:
        """(B, c1, H, W) -> (B, c2, H, W)"""
        y = list(self.cv1(x).chunk(2, 1))
        for m in self.m:
            y.append(m(y[-1]))
        return self.cv2(tr.cat(y, 1))

class SPPF(nn.Module):
    """spatial pyramid pooling (fast): 1x1 conv, 3 chained kxk max pools, all 4 concatenated -> 1x1 conv"""
    def __init__(self, c1: int, c2: int, k: int = 5):
        super().__init__()
        self.cv1 = Conv(c1, c1 // 2, 1)
        self.cv2 = Conv(c1 // 2 * 4, c2, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x: tr.Tensor) -> tr.Tensor:
        """(B, c1, H, W) -> (B, c2, H, W)"""
        y = [self.cv1(x)]
        for _ in range(3):
            y.append(self.m(y[-1]))
        return self.cv2(tr.cat(y, 1))

class Attention(nn.Module):
    """multi-head self-attention over all pixels (1x1 convs for qkv and out) + a 3x3 depthwise positional term on v"""
    def __init__(self, dim: int, num_heads: int, attn_ratio: float = 0.5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.qkv = Conv(dim, dim + 2 * self.key_dim * num_heads, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, g=dim, act=False)

    def forward(self, x: tr.Tensor) -> tr.Tensor:
        """same shape"""
        b, c, h, w = x.shape
        qkv = self.qkv(x).view(b, self.num_heads, 2 * self.key_dim + self.head_dim, h * w)
        q, k, v = qkv.split([self.key_dim, self.key_dim, self.head_dim], dim=2) # (B, heads, dim, pixels) each
        # SDPA's default scale 1 / sqrt(q's dim) is ultralytics' 1 / sqrt(key_dim)
        y = F.scaled_dot_product_attention(q.transpose(-2, -1), k.transpose(-2, -1), v.transpose(-2, -1))
        y = y.transpose(-2, -1).reshape(b, c, h, w) + self.pe(v.reshape(b, c, h, w))
        return self.proj(y)

class PSABlock(nn.Module):
    """residual attention, then residual feed-forward (1x1 convs)"""
    def __init__(self, c: int, num_heads: int):
        super().__init__()
        self.attn = Attention(c, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))

    def forward(self, x: tr.Tensor) -> tr.Tensor:
        """same shape"""
        x = x + self.attn(x)
        return x + self.ffn(x)

class C2PSA(nn.Module):
    """CSP with attention: 1x1 conv, split in 2, n PSABlocks on the 2nd half, concatenated -> 1x1 conv"""
    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        super().__init__()
        assert c1 == c2, (c1, c2)
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.m = nn.Sequential(*(PSABlock(self.c, num_heads=self.c // 64) for _ in range(n)))

    def forward(self, x: tr.Tensor) -> tr.Tensor:
        """same shape"""
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        return self.cv2(tr.cat((a, self.m(b)), 1))

class Concat(nn.Module):
    """concatenates a list of tensors along a dimension"""
    def __init__(self, dimension: int = 1):
        super().__init__()
        self.d = dimension

    def forward(self, x: list[tr.Tensor]) -> tr.Tensor:
        """the tensors, concatenated"""
        return tr.cat(x, self.d)

class DFL(nn.Module):
    """Distribution Focal Loss decoding: each box side is the expected value of a softmax over c1 bins (0..c1-1)"""
    def __init__(self, c1: int = 16):
        super().__init__()
        self.c1 = c1
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        self.conv.weight.data[:] = tr.arange(c1, dtype=tr.float).view(1, c1, 1, 1)

    def forward(self, x: tr.Tensor) -> tr.Tensor:
        """(B, 4 * c1, A) bin logits -> (B, 4, A) distances, in bins"""
        b, _, a = x.shape
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)

class Detect(nn.Module):
    """
    Anchor-free detection head, one cell = one anchor per input feature map: a box branch (4 sides x reg_max bins,
    decoded by DFL) and a class branch (depthwise convs) per level.
    """
    def __init__(self, nc: int, ch: list[int]):
        super().__init__()
        self.nc = nc
        self.reg_max = 16
        c2, c3 = max(16, ch[0] // 4, self.reg_max * 4), max(ch[0], min(nc, 100))
        self.cv2 = nn.ModuleList(nn.Sequential(Conv(c, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 4 * self.reg_max, 1))
                                 for c in ch)
        self.cv3 = nn.ModuleList(nn.Sequential(nn.Sequential(Conv(c, c, 3, g=c), Conv(c, c3, 1)),
                                               nn.Sequential(Conv(c3, c3, 3, g=c3), Conv(c3, c3, 1)),
                                               nn.Conv2d(c3, nc, 1)) for c in ch)
        self.dfl = DFL(self.reg_max)

    def forward(self, feats: list[tr.Tensor], strides: list[int]) -> tuple[tr.Tensor, tr.Tensor]:
        """feature maps + their strides -> xyxy boxes (B, A, 4) in input pixels, class scores (B, A, nc) in [0, 1]"""
        box = tr.cat([cv2(f).flatten(2) for cv2, f in zip(self.cv2, feats)], dim=2) # (B, 4 * reg_max, A)
        cls = tr.cat([cv3(f).flatten(2) for cv3, f in zip(self.cv3, feats)], dim=2) # (B, nc, A)
        anchors, anchor_strides = make_anchors(feats, strides)
        ltrb = self.dfl(box) # (B, 4, A) distances to the anchor, in cells
        xyxy = tr.cat((anchors - ltrb[:, 0:2], anchors + ltrb[:, 2:4]), dim=1) * anchor_strides
        return xyxy.transpose(1, 2), cls.sigmoid().transpose(1, 2)

class YOLODetector(nn.Module):
    """
    A YOLO detection network built from an architecture config (e.g. YOLO11) at a scale ('n', 's', ...) for nc classes.
    Same layers and parameter names as ultralytics' DetectionModel: its state_dict loads strictly.
    forward(x): (B, 3, H, W) RGB in [0, 1], H and W multiples of max(strides) -> (boxes, scores), see Detect.
    """
    def __init__(self, arch: dict, scale: str, nc: int):
        super().__init__()
        assert scale in arch["scales"], (scale, list(arch["scales"]))
        assert nc >= 1, nc
        layers, self.froms = _build_layers(arch, scale, nc)
        self.model = nn.ModuleList(layers)
        self.save = {j for f in self.froms for j in ([f] if isinstance(f, int) else f) if j != -1}
        with tr.no_grad(): # the strides of the head's inputs: a dummy pass, as ultralytics does at build time
            was_training = self.training
            self.train(False)
            self.strides = [256 // f.shape[2] for f in self.features(tr.zeros(1, 3, 256, 256))]
            self.train(was_training)

    def features(self, x: tr.Tensor) -> list[tr.Tensor]:
        """the backbone + neck: (B, 3, H, W) -> the head's input feature maps"""
        outputs: list[tr.Tensor | None] = []
        for i, (layer, f) in enumerate(zip(self.model[0:-1], self.froms[0:-1])):
            if f != -1:
                x = outputs[f] if isinstance(f, int) else [x if j == -1 else outputs[j] for j in f]
            x = layer(x)
            outputs.append(x if i in self.save else None)
        return [outputs[j] for j in self.froms[-1]]

    def forward(self, x: tr.Tensor) -> tuple[tr.Tensor, tr.Tensor]:
        """(B, 3, H, W) -> (boxes, scores), see Detect.forward"""
        return self.model[-1](self.features(x), self.strides)

def _build_layers(arch: dict, scale: str, nc: int) -> tuple[list[nn.Module], list[int | list[int]]]:
    """ultralytics' parse_model, for the modules above: scales the channels and repeats, returns (layers, froms)"""
    depth, width, max_channels = arch["scales"][scale]
    def _width(c: int) -> int:
        return math.ceil(min(c, max_channels) * width / 8) * 8
    layers, froms, channels = [], [], [] # channels[i]: layer i's output channels
    for i, (f, n, module, args) in enumerate(arch["layers"]):
        n = max(round(n * depth), 1) if n > 1 else n
        assert n == 1 or module in ("C3k2", "C2PSA"), f"layer {i}: only C3k2 and C2PSA repeat, got {module} x {n}"
        c1 = (channels[f] if i > 0 else 3) if isinstance(f, int) else None
        match module:
            case "Conv":
                c2, layer = _width(args[0]), Conv(c1, _width(args[0]), *args[1:])
            case "C3k2": # m/l/x use C3k blocks everywhere
                c2, layer = _width(args[0]), C3k2(c1, _width(args[0]), n, args[1] or scale in "mlx", *args[2:])
            case "SPPF":
                c2, layer = _width(args[0]), SPPF(c1, _width(args[0]), *args[1:])
            case "C2PSA":
                c2, layer = _width(args[0]), C2PSA(c1, _width(args[0]), n, *args[1:])
            case "nn.Upsample":
                c2, layer = c1, nn.Upsample(*args)
            case "Concat":
                c2, layer = sum(channels[j] for j in f), Concat(*args)
            case "Detect":
                assert args == ["nc"] and i == len(arch["layers"]) - 1, f"layer {i}: Detect([nc]) is the last layer"
                c2, layer = None, Detect(nc, [channels[j] for j in f])
            case _:
                raise NotImplementedError(f"layer {i}: module '{module}' is not ported")
        layers.append(layer)
        froms.append(f)
        channels.append(c2)
    return layers, froms

def make_anchors(feats: list[tr.Tensor], strides: list[int]) -> tuple[tr.Tensor, tr.Tensor]:
    """the cell centers of every feature map, row-major, level after level: (2, A) xy in cells, (1, A) their strides"""
    points, point_strides = [], []
    for f, stride in zip(feats, strides):
        h, w = f.shape[2:4]
        y, x = tr.meshgrid(tr.arange(h, device=f.device, dtype=f.dtype) + 0.5,
                           tr.arange(w, device=f.device, dtype=f.dtype) + 0.5, indexing="ij")
        points.append(tr.stack((x.flatten(), y.flatten())))
        point_strides.append(tr.full((1, h * w), stride, device=f.device, dtype=f.dtype))
    return tr.cat(points, dim=1), tr.cat(point_strides, dim=1)

def letterbox(x: tr.Tensor, imgsz: int, stride: int) -> tuple[tr.Tensor, float, tuple[int, int]]:
    """
    (B, 3, H, W) float in [0, 255] -> (the network's input, ratio, (top, left)), as ultralytics predicts: resized
    (bilinear) so the longest side is imgsz, aspect ratio kept, then padded with PAD_VALUE (centered) so both sides are
    multiples of stride. A point p of the frame is (p * ratio + (left, top)) in the input.
    """
    h, w = x.shape[2:4]
    ratio = imgsz / max(h, w)
    new_h, new_w = round(h * ratio), round(w * ratio)
    if (new_h, new_w) != (h, w): # rounded half up, as cv2 resizes uint8 images: the same input as ultralytics'
        x = (F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False) + 0.5).floor()
    pad_h, pad_w = -new_h % stride, -new_w % stride
    top, left = pad_h // 2, pad_w // 2
    return F.pad(x, (left, pad_w - left, top, pad_h - top), value=PAD_VALUE), ratio, (top, left)

def non_max_suppression(boxes: tr.Tensor, scores: tr.Tensor, conf: float, iou: float, max_det: int) -> tr.Tensor:
    """
    One frame's (A, 4) xyxy boxes and (A, nc) class scores -> (K, 6) detections (x1, y1, x2, y2, score, class id),
    best first: each box keeps its best class, if it scores above conf. NMS (IoU > iou) per class. At most max_det.
    """
    score, class_id = scores.max(dim=1)
    keep = score > conf
    boxes, score, class_id = boxes[keep], score[keep], class_id[keep]
    keep = batched_nms(boxes, score, class_id, iou)[0:max_det] # sorted by score
    return tr.cat((boxes[keep], score[keep, None], class_id[keep, None].to(boxes.dtype)), dim=1)

class _UltralyticsStub(nn.Module):
    """stands in for every ultralytics class in a checkpoint: an empty nn.Module that only keeps the unpickled state"""

def load_ultralytics_checkpoint(path: Path) -> tuple[dict[str, tr.Tensor], list[str]]:
    """
    An ultralytics detection checkpoint (.pt, as released) -> (state_dict, class names), without ultralytics and
    without running pickled code: torch's weights_only loader, with ultralytics' classes stubbed (_UltralyticsStub) and
    torch.nn's modules allowed. Anything else in the pickle is refused.
    """
    allowed = []
    for name in tr.serialization.get_unsafe_globals_in_checkpoint(path):
        module_name, _, class_name = name.rpartition(".")
        if module_name.startswith("ultralytics."):
            allowed.append((_UltralyticsStub, name))
        elif module_name.startswith("torch.nn.modules.") and isinstance(getattr(nn, class_name, None), type) \
                and issubclass(getattr(nn, class_name), nn.Module):
            allowed.append((getattr(nn, class_name), name))
        else:
            raise ValueError(f"'{path}': unexpected '{name}' in the checkpoint. Not an ultralytics checkpoint?")
    with tr.serialization.safe_globals(allowed):
        ckpt = tr.load(path, map_location="cpu", weights_only=True)
    model = ckpt["model"]
    return model.state_dict(), [model.names[i] for i in range(len(model.names))]
