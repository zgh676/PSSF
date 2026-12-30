import torch
from torch import nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        # 输入通道：2→3（新增方差特征抑制噪声）
        self.sa = nn.Conv2d(3, 1, 7, padding=3, padding_mode='reflect', bias=True)

    def forward(self, x):
        x_avg = torch.mean(x, dim=1, keepdim=True)  # [B,1,H,W]
        x_max, _ = torch.max(x, dim=1, keepdim=True)  # [B,1,H,W]
        x_var = torch.var(x, dim=1, keepdim=True)  # 新增方差特征，抑制噪声区域
        x2 = torch.cat([x_avg, x_max, x_var], dim=1)  # [B,3,H,W]
        sattn = self.sa(x2)  # [B,1,H,W]
        return sattn


class ChannelAttention(nn.Module):
    def __init__(self, dim, reduction=8):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)  # [B,C,1,1]
        self.ca = nn.Sequential(
            nn.Conv2d(dim, dim // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1, padding=0, bias=True),
        )
        # 修复：使用2D BatchNorm适配通道注意力形状
        self.norm = nn.BatchNorm2d(dim)  # 替代1D，避免维度错误

    def forward(self, x):
        x_gap = self.gap(x)  # [B,C,1,1]
        cattn = self.ca(x_gap)  # [B,C,1,1]
        cattn = self.norm(cattn)  # 修复维度匹配问题
        return cattn


class PixelAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.pa2 = nn.Conv2d(2 * dim, dim, 7, padding=3, padding_mode='reflect', groups=dim, bias=True)
        self.sigmoid = nn.Sigmoid()
        # 修复：细结构增强核使用3x3分组卷积，确保维度兼容
        self.detail_conv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=True)

    def forward(self, x, pattn1):
        B, C, H, W = x.shape
        x = x.unsqueeze(dim=2)  # [B,C,1,H,W]
        pattn1 = pattn1.unsqueeze(dim=2)  # [B,C,1,H,W]
        x2 = torch.cat([x, pattn1], dim=2)  # [B,C,2,H,W]
        x2 = Rearrange('b c t h w -> b (c t) h w')(x2)  # [B,2C,H,W]
        pattn2 = self.pa2(x2)  # [B,C,H,W]
        # 增强细结构连续性，修复潜在的维度错误
        pattn2 = pattn2 + self.detail_conv(pattn2)  # [B,C,H,W]
        return self.sigmoid(pattn2)


class VSTA(nn.Module):
    def __init__(self, dim, reduction=8):
        super().__init__()
        self.sa = SpatialAttention()
        self.ca = ChannelAttention(dim, reduction)
        self.pa = PixelAttention(dim)
        self.conv = nn.Conv2d(dim, dim, 1, bias=True)  # 保留1x1卷积，确保轻量
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, y):
        # 输入特征形状：[B,C,H,W]，确保x和y形状完全一致
        assert x.shape == y.shape, "输入特征x和y形状必须一致"

        initial = x + y  # [B,C,H,W]
        cattn = self.ca(initial)  # [B,C,1,1] → 广播为[B,C,H,W]
        sattn = self.sa(initial)  # [B,1,H,W] → 广播为[B,C,H,W]
        pattn1 = sattn + cattn  # [B,C,H,W]（自动广播）

        # 像素注意力计算
        pattn2 = self.sigmoid(self.pa(initial, pattn1))  # [B,C,H,W]

        # 融合计算，确保所有张量形状匹配
        result = initial + pattn2 * x + (1 - pattn2) * y  # [B,C,H,W]
        result = self.conv(result)  # [B,C,H,W]
        return result


# 测试代码（确保无报错）
if __name__ == '__main__':
    # 医学图像常见特征尺寸：[B=2, C=64, H=128, W=128]
    x = torch.randn(2, 64, 128, 128)
    y = torch.randn(2, 64, 128, 128)

    fusion = VSTA(dim=64)
    output = fusion(x, y)

    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")  # 应与输入形状一致
    print(f"可训练参数: {sum(p.numel() for p in fusion.parameters() if p.requires_grad) / 1e6:.4f} M")