import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积模块：Depthwise + Pointwise"""
    def __init__(self, in_channels, out_channels, stride=1):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=3, stride=stride,
            padding=1, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, stride=1,
            padding=0, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.relu(x)


class ResidualBlock(nn.Module):
    """残差块，内部用深度可分离卷积"""
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = DepthwiseSeparableConv(in_channels, out_channels, stride)
        self.conv2 = DepthwiseSeparableConv(out_channels, out_channels, 1)

        # shortcut 分支，保证维度一致
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + self.shortcut(x)
        return F.relu(out)


class ECABlock(nn.Module):
    """高效通道注意力 (Efficient Channel Attention)"""
    def __init__(self, channels, gamma=2, b=1):
        super(ECABlock, self).__init__()
        t = int(abs((torch.log2(torch.tensor(channels, dtype=torch.float32)) + b) / gamma))
        k = t if t % 2 else t + 1  # 保证卷积核大小为奇数
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)  # (B, C, 1, 1)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))  # (B, 1, C)
        y = self.sigmoid(y).transpose(-1, -2).unsqueeze(-1)  # (B, C, 1, 1)
        return x * y.expand_as(x)



class ImprovedSubgraphBranch(nn.Module):
    """
    改进版子图分支：
    - 使用残差块 + 深度可分离卷积
    - 最后加入 ECA 注意力
    """
    def __init__(self, in_channels, branch_id):
        super(ImprovedSubgraphBranch, self).__init__()
        self.branch_id = branch_id
        self.out_channels = 64 * (2 ** (branch_id - 1))

        layers = []

        # 基础残差块
        layers.append(ResidualBlock(in_channels, 64, stride=1))

        # 根据分支ID，决定下采样次数
        if branch_id == 1:
            layers.append(ResidualBlock(64, self.out_channels, stride=1))

        elif branch_id == 2:
            layers.append(ResidualBlock(64, self.out_channels, stride=2))

        elif branch_id == 3:
            layers.append(ResidualBlock(64, 128, stride=2))
            layers.append(ResidualBlock(128, self.out_channels, stride=2))

        elif branch_id == 4:
            layers.append(ResidualBlock(64, 128, stride=2))
            layers.append(ResidualBlock(128, 256, stride=2))
            layers.append(ResidualBlock(256, self.out_channels, stride=2))

        self.features = nn.Sequential(*layers)
        self.eca = ECABlock(self.out_channels)

    def forward(self, x):
        x = self.features(x)
        x = self.eca(x)
        return x

class MSPFE(torch.nn.Module):
    """整合4个改进版子图分支"""
    def __init__(self, in_channels=1):
        super(MSPFE, self).__init__()
        self.branch1 = ImprovedSubgraphBranch(in_channels, branch_id=1)
        self.branch2 = ImprovedSubgraphBranch(in_channels, branch_id=2)
        self.branch3 = ImprovedSubgraphBranch(in_channels, branch_id=3)
        self.branch4 = ImprovedSubgraphBranch(in_channels, branch_id=4)

    def forward(self, subgraphs):
        lr1, lr2, lr3, lr4 = subgraphs
        feat1 = self.branch1(lr1)  # (B, 64, H/2, W/2)
        feat2 = self.branch2(lr2)  # (B, 128, H/4, W/4)
        feat3 = self.branch3(lr3)  # (B, 256, H/8, W/8)
        feat4 = self.branch4(lr4)  # (B, 512, H/16, W/16)
        return [feat1, feat2, feat3, feat4]


if __name__ == "__main__":
    # 假设原始图像为 512x512，子图为 256x256
    batch_size = 2
    in_channels = 1
    subgraph_size = 256

    # 生成随机子图
    lr1 = torch.randn(batch_size, in_channels, subgraph_size, subgraph_size)
    lr2 = torch.randn(batch_size, in_channels, subgraph_size, subgraph_size)
    lr3 = torch.randn(batch_size, in_channels, subgraph_size, subgraph_size)
    lr4 = torch.randn(batch_size, in_channels, subgraph_size, subgraph_size)
    subgraphs = [lr1, lr2, lr3, lr4]

    # 初始化网络
    model = MSPFE(in_channels=in_channels)

    # 前向传播
    features = model(subgraphs)

    # 期望的输出 shape
    expected_shapes = [
        (batch_size, 64, 256, 256),   # 分支1
        (batch_size, 128, 128, 128),  # 分支2
        (batch_size, 256, 64, 64),    # 分支3
        (batch_size, 512, 32, 32)     # 分支4
    ]

    print("改进版子图分支输出验证：")
    for i, (feat, exp_shape) in enumerate(zip(features, expected_shapes)):
        print(f"分支{i+1}输出形状: {feat.shape} → {'匹配' if feat.shape == exp_shape else ' 不匹配'} {exp_shape}")