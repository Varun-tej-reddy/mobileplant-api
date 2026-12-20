"""MobilePlantViT from the four CCMT training notebooks.
Attribute names correspond to checkpoint keys. The network expects 224×224 RGB.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

IMAGE_SIZE = 224
EMBED_DIM = 256


class DepthConvBlock(nn.Module):
    def __init__(
        self, inputs: int, outputs: int, kernel: int = 3, stride: int = 1, padding: int = 1
    ):
        super().__init__()
        self.depthwise = nn.Conv2d(
            inputs, inputs, kernel, stride, padding, groups=inputs, bias=False
        )
        self.pointwise = nn.Conv2d(inputs, outputs, 1, bias=False)
        self.bn = nn.BatchNorm2d(outputs)

    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(self.bn(self.pointwise(self.depthwise(x))))


class GroupConvBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.group_conv = nn.Conv2d(
            channels, channels, 3, padding=1, groups=channels // 2, bias=False
        )
        self.pointwise = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(self.bn(self.pointwise(self.group_conv(x)))) + x


class ChannelAttention(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        hidden = max(1, channels // 16)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        peak = self.mlp(F.adaptive_max_pool2d(x, 1))
        return x * (avg + peak).sigmoid()


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        pooled = torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True).values], dim=1)
        return x * self.conv(pooled).sigmoid()


class CBAM(nn.Module):
    """Apply channel attention followed by spatial attention."""

    def __init__(self, channels: int):
        super().__init__()
        self.channel_attention = ChannelAttention(channels)
        self.spatial_attention = SpatialAttention()

    def forward(self, x: Tensor) -> Tensor:
        return self.spatial_attention(self.channel_attention(x))


class ConvStage(nn.Module):
    def __init__(self, inputs: int, outputs: int, blocks: int):
        super().__init__()
        self.group_blocks = nn.Sequential(*(GroupConvBlock(inputs) for _ in range(blocks)))
        self.cbam = CBAM(inputs)
        self.downsample = DepthConvBlock(inputs, outputs, stride=2)

    def forward(self, x: Tensor) -> Tensor:
        return self.downsample(self.cbam(self.group_blocks(x)))


class PatchEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        # A 28×28 feature map produces 49 non-overlapping 4×4 patches.
        self.projection = DepthConvBlock(256, EMBED_DIM, kernel=4, stride=4, padding=0)
        self.cbam = CBAM(EMBED_DIM)
        self.pos_embedding = nn.Parameter(torch.zeros(1, 49, EMBED_DIM))

    def forward(self, x: Tensor) -> Tensor:
        patches = self.cbam(self.projection(x))
        return patches.flatten(2).transpose(1, 2) + self.pos_embedding


class LinearSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(EMBED_DIM, 1 + 2 * EMBED_DIM)
        self.attn_dropout = nn.Dropout(0.3)
        self.out_proj = nn.Linear(EMBED_DIM, EMBED_DIM)

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = self.qkv(x).split([1, EMBED_DIM, EMBED_DIM], dim=-1)
        weights = self.attn_dropout(q.softmax(dim=1))
        context = (weights * k).sum(dim=1, keepdim=True)
        return self.out_proj(F.gelu(v) * context)


class EncoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = LinearSelfAttention()
        self.norm1 = nn.LayerNorm(EMBED_DIM)
        self.ffn = nn.Sequential(
            nn.Linear(EMBED_DIM, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, EMBED_DIM)
        )
        self.norm2 = nn.LayerNorm(EMBED_DIM)

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm1(x + self.attention(x))
        return self.norm2(x + self.ffn(x))


class MobilePlantViT(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.stem = DepthConvBlock(3, 32)
        self.stage1 = ConvStage(32, 64, blocks=1)
        self.stage2 = ConvStage(64, 128, blocks=2)
        self.stage3 = ConvStage(128, 256, blocks=4)
        self.patch_embedding = PatchEmbedding()
        self.encoder = EncoderBlock()
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(EMBED_DIM, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        tokens = self.encoder(self.patch_embedding(x))
        return self.classifier(self.dropout(tokens.mean(dim=1)))
