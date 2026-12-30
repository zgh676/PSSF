import torch
import torch.nn as nn
import torch.nn.functional as F


class HalfResolutionUpsampler(nn.Module):
    """
    专为上采样至原图1/2分辨率设计的模块
    确保输出尺寸严格匹配对应子图标签（原图的1/2大小）
    """

    def __init__(self, in_channels, num_classes):
        super().__init__()
        # 特征调整：3×3卷积增强细节，1×1卷积输出类别通道
        self.feature_adjust = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),  # 增强特征表达
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, kernel_size=1)  # 映射到类别数
        )

    def forward(self, fused_feat, original_size):
        """
        将融合特征上采样至原图1/2分辨率

        参数:
            fused_feat: 融合后的特征图 (B, C, H, W)
                        例如：编码器第1层输出，可能为原图的1/4或1/8分辨率
            original_size: 原图尺寸 (H_original, W_original)
                           用于计算目标尺寸（1/2分辨率）

        返回:
            pred: 上采样后的预测图，尺寸为 (B, num_classes, H_original//2, W_original//2)
                  与对应子图标签尺寸完全匹配
        """
        # 1. 特征调整（通道映射至类别数）
        class_feat = self.feature_adjust(fused_feat)  # (B, num_classes, H, W)

        # 2. 计算目标尺寸（原图的1/2分辨率）
        target_size = (original_size[0] // 2, original_size[1] // 2)

        # 3. 双线性插值上采样至目标尺寸（医学图像优先保证平滑性）
        pred = F.interpolate(
            class_feat,
            size=target_size,
            mode='bilinear',
            align_corners=True  # 确保边界像素对齐，提升医学图像边缘精度
        )

        return pred


# 使用示例
if __name__ == "__main__":
    # 配置参数
    batch_size = 2
    in_channels = 64  # 假设融合特征为64通道（如编码器第1层）
    num_classes = 1  # 二分类任务（如病灶/背景）
    original_size = (224, 224)  # 原图尺寸：H=224, W=224
    target_size = (original_size[0] // 2, original_size[1] // 2)  # 目标1/2分辨率：(112, 112)

    # 初始化上采样器
    upsampler = HalfResolutionUpsampler(in_channels=64, num_classes=1)

    # 模拟融合特征（假设为原图1/4分辨率：56×56）
    fused_feat = torch.randn(batch_size, in_channels, 56, 56)
    print(f"融合特征尺寸: {fused_feat.shape}")

    # 上采样至原图1/2分辨率
    pred = upsampler(fused_feat, original_size=original_size)
    print(f"上采样后尺寸: {pred.shape}")
    print(f"是否匹配目标尺寸: {pred.shape[2:] == target_size}")  # 应输出True