import torch
import cv2
import matplotlib.pyplot as plt
import numpy as np


def split_13hw_image(images):
    """
    修复后的分割函数，正确按行列奇偶位置分割PyTorch张量

    参数:
        images: 输入批量图像，torch.Tensor，形状为(B, 3, H, W)

    返回:
        4个低分辨率图像张量，形状均为(B, 3, H//2, W//2)
    """
    # 验证输入格式和形状
    assert isinstance(images, torch.Tensor), "输入必须是PyTorch张量"
    assert images.ndim == 4, f"输入必须是4维张量，实际为{images.ndim}维"
    #assert images.shape[1] == 3, f"必须是3通道图像，实际为{images.shape[1]}通道"

    B, C, H, W = images.shape

    # 确保高度和宽度为偶数
    if H % 2 != 0:
        images = images[:, :, :-1, :]  # 移除最后一行
        H -= 1
    if W % 2 != 0:
        images = images[:, :, :, :-1]  # 移除最后一列
        W -= 1

    # 核心修复：正确的切片逻辑（区分行列奇偶）
    # 偶数行索引: 0,2,4...；奇数行索引: 1,3,5...
    # 偶数列索引: 0,2,4...；奇数列索引: 1,3,5...
    lr0 = images[:, :, ::2, ::2]  # 偶数行，偶数列（步长为2，从0开始）
    lr1 = images[:, :, ::2, 1::2]  # 偶数行，奇数列（步长为2，从1开始）
    lr2 = images[:, :, 1::2, ::2]  # 奇数行，偶数列（步长为2，从1开始）
    lr3 = images[:, :, 1::2, 1::2]  # 奇数行，奇数列（步长为2，从1开始）

    ''''# 打印调试信息（验证像素值差异）
    print(f"批量大小: {B}")
    print(f"原图形状: {images.shape}")
    print(f"分割后形状: {lr0.shape}")
    print(f"原图(0,0,0,0)像素: {images[0, 0,6, 6].item()}")  # (样本0, 通道0, 行0, 列0)
    print(f"原图(0,0,0,1)像素: {images[0, 0, 6, 7].item()}")  # (样本0, 通道0, 行0, 列1)
    print(f"原图(0,0,1,0)像素: {images[0, 0, 7, 6].item()}")  # (样本0, 通道0, 行1, 列0)
    print(f"lr0(0,0,0,0)像素: {lr0[0, 0, 3, 3].item()}")  # 应等于原图(0,0,0,0)
    print(f"lr1(0,0,0,0)像素: {lr1[0, 0, 3, 3].item()}")  # 应等于原图(0,0,0,1)
    print(f"lr2(0,0,0,0)像素: {lr2[0, 0,3, 3].item()}")  # 应等于原图(0,0,1,0)'''

    return lr0, lr1, lr2, lr3


# 测试代码（验证分割效果）
if __name__ == "__main__":
    # 创建测试张量（模拟预处理后的图像数据）
    # 形状: (6, 3, 192, 192)，值随机生成以确保差异
    test_tensor = torch.randn(6, 3, 192, 192)

    # 执行分割
    lr0, lr1, lr2, lr3 = split_13hw_image(test_tensor)

    # 验证像素值是否不同
    print("\n验证分割结果差异:")
    print(f"lr0与lr1像素是否不同: {not torch.allclose(lr0, lr1)}")
    print(f"lr0与lr2像素是否不同: {not torch.allclose(lr0, lr2)}")
    print(f"lr0与lr3像素是否不同: {not torch.allclose(lr0, lr3)}")