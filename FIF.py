import torch
import torch.nn as nn
import torch.nn.functional as F


class FIF(nn.Module):
    """
    MSF-FlowFusion：分阶段流式多尺度融合（无注意力）
    - 先 dec + curr 融合，再与 prev 融合
    - 每阶段都有轻量 cross-interaction 卷积促进特征交互
    - Progressive Residual 保留主干信息
    - 参数量低、效果优于简单拼接
    """

    def __init__(self, c_dec=512, c_curr=512, c_prev=256, out_c=512):
        super().__init__()

        # 尺度 / 通道对齐
        self.up_dec = nn.ConvTranspose2d(c_dec, out_c, 2, 2, bias=False)
        self.align_curr = nn.Conv2d(c_curr, out_c, 1, bias=False)
        self.down_prev = nn.Conv2d(c_prev, out_c, 3, 2, 1, bias=False)

        # ---------- Stage 1：dec + curr ----------
        # 先两路融合，再卷积
        self.mix1 = nn.Sequential(
            nn.Conv2d(out_c * 2, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            # 轻量交互卷积：group=4 提升不同尺度信息融合
            nn.Conv2d(out_c, out_c, 3, padding=1, groups=4, bias=False),
            nn.BatchNorm2d(out_c)
        )

        # ---------- Stage 2：上一步结果 + prev ----------
        self.mix2 = nn.Sequential(
            nn.Conv2d(out_c * 2, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, groups=4, bias=False),
            nn.BatchNorm2d(out_c)
        )

        # Progressive residual（从 curr 保留主干语义）
        self.res_curr = nn.Conv2d(out_c, out_c, 1, bias=False)

    def forward(self, x_dec_prev, x_enc_curr, x_enc_prev):

        # 尺度对齐
        x_dec = self.up_dec(x_dec_prev)         # 32→64
        x_curr = self.align_curr(x_enc_curr)    # 64
        x_prev = self.down_prev(x_enc_prev)     # 128→64

        # ---------- Step 1 ----------
        s1 = torch.cat([x_dec, x_curr], dim=1)
        s1 = self.mix1(s1)   # (B, out_c, H, W)

        # ---------- Step 2 ----------
        s2 = torch.cat([s1, x_prev], dim=1)
        s2 = self.mix2(s2)

        # Progressive residual
        out = s2 + self.res_curr(x_curr)
        return out


if __name__ == "__main__":
    model = FIF()
    l1 = torch.randn(1, 512, 32, 32)
    l2 = torch.randn(1, 512, 64, 64)
    l3 = torch.randn(1, 256, 128, 128)
    y = model(l1, l2, l3)
    print("输出形状:", y.shape)
