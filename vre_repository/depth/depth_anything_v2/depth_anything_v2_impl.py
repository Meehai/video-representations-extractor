"""
Depth Anything V2 in plain torch, inference only. A port of the authors' code
(github.com/DepthAnything/Depth-Anything-V2, `depth_anything_v2/` and `metric_depth/depth_anything_v2/`): module names
match it, so the released checkpoints load as-is with strict=True. A DINOv2 ViT (4 of its layers' tokens) -> DPT head
-> one channel at the input's resolution.
"""
import math
import torch as tr
from torch import nn
from torch.nn import functional as F

PATCH_SIZE = 14
ENCODERS = { # encoder: (embed_dim, depth, num_heads, layers fed to the head, head features, head out_channels)
    "vits": (384, 12, 6, (2, 5, 8, 11), 64, (48, 96, 192, 384)),
    "vitb": (768, 12, 12, (2, 5, 8, 11), 128, (96, 192, 384, 768)),
    "vitl": (1024, 24, 16, (4, 11, 17, 23), 256, (256, 512, 1024, 1024)),
}

class PatchEmbed(nn.Module):
    """(B, 3, H, W) -> (B, H/14 * W/14, D)"""
    def __init__(self, embed_dim: int):
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=PATCH_SIZE, stride=PATCH_SIZE)

    def forward(self, x: tr.Tensor) -> tr.Tensor:
        """forward"""
        return self.proj(x).flatten(2).transpose(1, 2)

class Attention(nn.Module):
    """multi-head self attention (SDPA; upstream's eager attention differs by float noise)"""
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0, (dim, num_heads)
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: tr.Tensor) -> tr.Tensor:
        """(B, N, D) -> (B, N, D)"""
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, d // self.num_heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v) # pylint: disable=not-callable
        return self.proj(y.transpose(1, 2).reshape(b, n, d))

class LayerScale(nn.Module):
    """per-channel learned scale"""
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(tr.ones(dim))

    def forward(self, x: tr.Tensor) -> tr.Tensor:
        """forward"""
        return x * self.gamma

class Mlp(nn.Module):
    """fc -> gelu (erf) -> fc"""
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: tr.Tensor) -> tr.Tensor:
        """forward"""
        return self.fc2(F.gelu(self.fc1(x))) # pylint: disable=not-callable

class Block(nn.Module):
    """pre-norm transformer block with layer scale"""
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, dim * 4)
        self.ls2 = LayerScale(dim)

    def forward(self, x: tr.Tensor) -> tr.Tensor:
        """forward"""
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))

class DinoVisionTransformer(nn.Module):
    """DINOv2 ViT (patch 14, trained at 518x518). Only what Depth Anything V2 uses: get_intermediate_layers"""
    def __init__(self, embed_dim: int, depth: int, num_heads: int, image_size: int = 518):
        super().__init__()
        self.patch_embed = PatchEmbed(embed_dim)
        self.cls_token = nn.Parameter(tr.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(tr.zeros(1, (image_size // PATCH_SIZE) ** 2 + 1, embed_dim))
        self.mask_token = nn.Parameter(tr.zeros(1, embed_dim)) # training only (masked patches), kept for strict load
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def interpolate_pos_encoding(self, grid_h: int, grid_w: int) -> tr.Tensor:
        """
        The (1, 1 + grid_h * grid_w, D) position embeddings for a (grid_h, grid_w) patch grid. As upstream: bicubic
        by scale_factor with a +0.1 offset (not by size=, like transformers >= 4.45, which gives other values).
        """
        n_positions = self.pos_embed.shape[1] - 1
        if grid_h * grid_w == n_positions and grid_h == grid_w:
            return self.pos_embed
        side = math.sqrt(n_positions)
        pos_embed = self.pos_embed.float()
        patch_pos = pos_embed[:, 1:].reshape(1, int(side), int(side), -1).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, scale_factor=((grid_h + 0.1) / side, (grid_w + 0.1) / side),
                                  mode="bicubic", antialias=False)
        assert patch_pos.shape[2:] == (grid_h, grid_w), (patch_pos.shape, grid_h, grid_w)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, grid_h * grid_w, -1)
        return tr.cat([pos_embed[:, :1], patch_pos], dim=1).to(self.pos_embed.dtype)

    def get_intermediate_layers(self, x: tr.Tensor, layers: tuple[int, ...]) -> list[tr.Tensor]:
        """(B, 3, H, W) -> the patch tokens (B, H/14 * W/14, D) after each of `layers`, final norm applied, no CLS"""
        grid_h, grid_w = x.shape[2] // PATCH_SIZE, x.shape[3] // PATCH_SIZE
        x = tr.cat([self.cls_token.expand(len(x), -1, -1), self.patch_embed(x)], dim=1)
        x = x + self.interpolate_pos_encoding(grid_h, grid_w)
        res = []
        for i, block in enumerate(self.blocks[0:max(layers) + 1]):
            x = block(x)
            if i in layers:
                res.append(self.norm(x)[:, 1:])
        assert len(res) == len(layers), (len(res), layers)
        return res

class ResidualConvUnit(nn.Module):
    """x + conv(relu(conv(relu(x))))"""
    def __init__(self, features: int):
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, padding=1)

    def forward(self, x: tr.Tensor) -> tr.Tensor:
        """forward"""
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))

class FeatureFusionBlock(nn.Module):
    """(the coarser path [+ this scale's features]) -> upsampled to `size` (2x if None) -> 1x1 conv"""
    def __init__(self, features: int):
        super().__init__()
        self.out_conv = nn.Conv2d(features, features, kernel_size=1)
        self.resConfUnit1 = ResidualConvUnit(features) # pylint: disable=invalid-name
        self.resConfUnit2 = ResidualConvUnit(features) # pylint: disable=invalid-name

    def forward(self, x: tr.Tensor, skip: tr.Tensor | None = None, size: tuple[int, int] | None = None) -> tr.Tensor:
        """forward"""
        if skip is not None:
            x = x + self.resConfUnit1(skip)
        x = self.resConfUnit2(x)
        scale = {"scale_factor": 2} if size is None else {"size": size}
        return self.out_conv(F.interpolate(x, **scale, mode="bilinear", align_corners=True))

class DPTScratch(nn.Module):
    """container of the head's fusion layers (upstream's `scratch`: names kept for the checkpoint's keys)"""
    def __init__(self, in_channels: tuple[int, ...], features: int, metric: bool):
        super().__init__()
        self.layer1_rn = nn.Conv2d(in_channels[0], features, kernel_size=3, padding=1, bias=False)
        self.layer2_rn = nn.Conv2d(in_channels[1], features, kernel_size=3, padding=1, bias=False)
        self.layer3_rn = nn.Conv2d(in_channels[2], features, kernel_size=3, padding=1, bias=False)
        self.layer4_rn = nn.Conv2d(in_channels[3], features, kernel_size=3, padding=1, bias=False)
        self.refinenet1 = FeatureFusionBlock(features)
        self.refinenet2 = FeatureFusionBlock(features)
        self.refinenet3 = FeatureFusionBlock(features)
        self.refinenet4 = FeatureFusionBlock(features)
        self.output_conv1 = nn.Conv2d(features, features // 2, kernel_size=3, padding=1)
        self.output_conv2 = nn.Sequential(nn.Conv2d(features // 2, 32, kernel_size=3, padding=1), nn.ReLU(),
                                          nn.Conv2d(32, 1, kernel_size=1), nn.Sigmoid() if metric else nn.ReLU())

class DPTHead(nn.Module):
    """4 token maps -> reassembled at 1/4, 1/8, 1/16, 1/32 of the input -> fused coarse to fine -> (B, 1, H, W)"""
    def __init__(self, in_channels: int, features: int, out_channels: tuple[int, ...], metric: bool):
        super().__init__()
        self.projects = nn.ModuleList([nn.Conv2d(in_channels, c, kernel_size=1) for c in out_channels])
        self.resize_layers = nn.ModuleList([ # the 1/14 token grid -> 4x, 2x, 1x, 0.5x
            nn.ConvTranspose2d(out_channels[0], out_channels[0], kernel_size=4, stride=4),
            nn.ConvTranspose2d(out_channels[1], out_channels[1], kernel_size=2, stride=2),
            nn.Identity(),
            nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1),
        ])
        self.scratch = DPTScratch(out_channels, features, metric)

    def forward(self, tokens: list[tr.Tensor], grid_h: int, grid_w: int) -> tr.Tensor:
        """forward"""
        layers = []
        for x, project, resize in zip(tokens, self.projects, self.resize_layers, strict=True):
            layers.append(resize(project(x.transpose(1, 2).reshape(len(x), -1, grid_h, grid_w))))
        s = self.scratch
        l1, l2, l3, l4 = s.layer1_rn(layers[0]), s.layer2_rn(layers[1]), s.layer3_rn(layers[2]), s.layer4_rn(layers[3])
        path = s.refinenet4(l4, size=l3.shape[2:])
        path = s.refinenet3(path, l3, size=l2.shape[2:])
        path = s.refinenet2(path, l2, size=l1.shape[2:])
        path = s.refinenet1(path, l1)
        y = F.interpolate(s.output_conv1(path), size=(grid_h * PATCH_SIZE, grid_w * PATCH_SIZE), mode="bilinear",
                          align_corners=True)
        return s.output_conv2(y)

class DepthAnythingV2Model(nn.Module):
    """
    Depth Anything V2. forward: ImageNet-normalized (B, 3, H, W), H and W multiples of 14 -> (B, H, W).
    - max_depth=None: relative depth (depth_anything_v2_vit{s,b,l}.pth): affine-invariant disparity, >= 0, bigger is
      closer, 0 at the sky.
    - max_depth: metric depth (depth_anything_v2_metric_{hypersim,vkitti}_vit*.pth): meters, in [0, max_depth].
    """
    def __init__(self, encoder: str, max_depth: float | None = None):
        super().__init__()
        assert encoder in ENCODERS, (encoder, list(ENCODERS))
        assert max_depth is None or max_depth > 0, max_depth
        embed_dim, depth, num_heads, self.layers, features, out_channels = ENCODERS[encoder]
        self.max_depth = max_depth
        self.pretrained = DinoVisionTransformer(embed_dim, depth, num_heads)
        self.depth_head = DPTHead(embed_dim, features, out_channels, metric=max_depth is not None)

    def forward(self, x: tr.Tensor) -> tr.Tensor:
        """forward"""
        assert x.ndim == 4 and x.shape[1] == 3, x.shape
        assert x.shape[2] % PATCH_SIZE == 0 and x.shape[3] % PATCH_SIZE == 0, (x.shape, PATCH_SIZE)
        grid_h, grid_w = x.shape[2] // PATCH_SIZE, x.shape[3] // PATCH_SIZE
        y = self.depth_head(self.pretrained.get_intermediate_layers(x, self.layers), grid_h, grid_w)[:, 0]
        return y if self.max_depth is None else y * self.max_depth
