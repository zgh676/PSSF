import torch
from torch import nn
from model.SCMIAttention import TripletAttention
from model.pre import *
from model.MSPFE import *
from model.VSTA import *
from model.FIF import *



class CompositeBlock(nn.Module):
    def __init__(self, in_channel, out_channel, b=False, z=False):
        super(CompositeBlock, self).__init__()

        # 通道调整层（保留）
        self.conv1x1 = nn.Conv2d(in_channel, out_channel, 1)

        # 第一层卷积：标准3x3卷积
        self.conv3x3_1 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, 3, padding=1),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True)
        )

        # 第二层卷积：引入空洞卷积增强感受野（多尺度感知）
        self.conv3x3_2 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, 3, padding=2, dilation=2),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True)
        )

        # 新增轻量边界引导卷积
        self.edge_conv = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.Sigmoid()  # 生成边界权重图
        )

        # TripletAttention（保留）
        self.attention = TripletAttention(out_channel)

        # 小幅增强激活
        self.final_act = nn.GELU()

    def forward(self, x):
        w4 = self.conv1x1(x)                # 通道调整
        w3 = self.conv3x3_1(w4) + w4        # 局部特征提取
        w2 = self.conv3x3_2(w3)             # 引入空洞卷积，多尺度语义

        w = w4 + w2 + w3                    # 层间融合

        # 边界权重增强（轻量边缘引导）
        edge_weight = self.edge_conv(w)
        w = w * (1 + edge_weight)           # 边界细节增强

        # 注意力增强
        w = self.attention(w)

        # 更平滑的非线性激活
        output = self.final_act(w)
        return output

class PSSFNet(nn.Module):
    def __init__(self,inch,outch):
        super(PSSFNet, self).__init__()

        self.sub1 = MSPFE(3,1)
        self.sub2 = MSPFE(3,2)
        self.sub3 = MSPFE(3,3)
        self.sub4 = MSPFE(3,4)

        self.gate1 = VSTA(64)
        self.gate2 = VSTA(128)
        self.gate3 = VSTA(256)
        self.gate4 = VSTA(512)

        self.pre1 = HalfResolutionUpsampler(64,1)
        self.pre2 = HalfResolutionUpsampler(128, 1)
        self.pre3 = HalfResolutionUpsampler(256, 1)
        self.pre4 = HalfResolutionUpsampler(512, 1)

        self.mpm1 = FIF(512,512,256,512)
        self.mpm2 = FIF(256,256,128,256)
        self.mpm3 = FIF(128,128,64,128)


        self.conv1 = CompositeBlock(inch, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = CompositeBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = CompositeBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.conv4 = CompositeBlock(256, 512)
        self.pool4 = nn.MaxPool2d(2)

        self.conv5 = CompositeBlock(512, 1024)
        self.up5_2 = nn.ConvTranspose2d(1024, 2, 16, stride=16)
        # self.up5_2 = nn.ConvTranspose2d(1024, 64, 16, stride=16)
        self.up6 = nn.ConvTranspose2d(1024, 512, 2, stride=2)

        self.conv6 = CompositeBlock(1024, 512)
        self.up6_2 = nn.ConvTranspose2d(512, 6, 8, stride=8)
        # self.up6_2 = nn.ConvTranspose2d(512, 64, 8, stride=8)
        self.up7 = nn.ConvTranspose2d(512, 256, 2, stride=2)

        self.conv7 = CompositeBlock(512, 256)
        self.up7_2 = nn.ConvTranspose2d(256, 8, 4, stride=4)
        # self.up7_2 = nn.ConvTranspose2d(256, 64, 4, stride=4)
        self.up8 = nn.ConvTranspose2d(256, 128, 2, stride=2)

        self.conv8 = CompositeBlock(256, 128)
        self.up8_2 = nn.ConvTranspose2d(128, 16, 2, stride=2)
        self.up9 = nn.ConvTranspose2d(128, 64, 2, stride=2)

        self.conv9 = CompositeBlock(128, 64)

        self.conv10 = nn.Conv2d(32, outch, 1)


        self.ch1 = nn.Conv2d(256,1024,padding=0,kernel_size=2,stride=2)
        self.ch2 = nn.Conv2d(128, 512, padding=0, kernel_size=2, stride=2)
        self.ch3 = nn.Conv2d(64, 256, padding=0, kernel_size=2, stride=2)

        self.upf4 = nn.ConvTranspose2d(512, 512, 2, stride=2)
        self.convd4 = nn.Sequential(
            nn.Conv2d(1024, 512, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )

        self.upf3 = nn.ConvTranspose2d(256, 256, 2, stride=2)
        self.convd3 = nn.Sequential(
            nn.Conv2d(512, 256, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        self.upf2 = nn.ConvTranspose2d(128, 128, 2, stride=2)
        self.convd2 = nn.Sequential(
            nn.Conv2d(256, 128, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        self.upf1 = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.convd1 = nn.Sequential(
            nn.Conv2d(128, 32, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )



    def forward(self, x, l1, l2, l3, l4):

        l1 = self.sub1(l1)
        l2 = self.sub2(l2)
        l3 = self.sub3(l3)
        l4 = self.sub4(l4)

        e1=self.conv1(x)
        #print(e1.shape,l1.shape,l2.shape,l3.shape,l4.shape)
        p1=self.pool1(e1)
        p1 = self.gate1(p1, l1)
        logit1 = self.pre1(p1,(x.size(2),x.size(3)))
        #print(logit1.shape)

        e2=self.conv2(p1)
        p2=self.pool2(e2)
        p2 = self.gate2(p2, l2)
        logit2 = self.pre2(p2, (x.size(2), x.size(3)))
        #print(logit2.shape)

        e3=self.conv3(p2)
        p3=self.pool3(e3)
        p3 = self.gate3(p3, l3)
        logit3 = self.pre3(p3, (x.size(2), x.size(3)))
        #print(logit3.shape)

        e4=self.conv4(p3)
        c1=self.pool4(e4)
        c1 = self.gate4(c1, l4)
        logit4 = self.pre4(c1, (x.size(2), x.size(3)))
        #print(logit4.shape)

        c2=self.conv5(c1)

        f4 = self.conv6(c2)
        d4 = self.mpm1(f4,e4,e3)
        #d4 = torch.cat([self.upf4(f4), e4], dim=1) + self.ch1(e3)
        #d4 = self.convd4(d4)


        f3 = self.conv7(d4)
        d3 = self.mpm2(f3, e3, e2)
        #d3 = torch.cat([self.upf3(f3), e3], dim=1) + self.ch2(e2)
        #d3 = self.convd3(d3)

        f2 = self.conv8(d3)
        d2 = self.mpm3(f2, e2, e1)
        #d2 = torch.cat([self.upf2(f2), e2], dim=1) + self.ch3(e1)
        #d2 = self.convd2(d2)

        f1 = self.conv9(d2)
        d1 = torch.cat([self.upf1(f1), e1], dim=1)
        d1 = self.convd1(d1)
        c10=self.conv10(d1)
        #out = nn.Sigmoid()(c10)
        return c10, logit1, logit2, logit3, logit4

        # return {"out": c10}
if __name__ == '__main__':
    model = PSSFNet(3,1)
    input = torch.rand(1,3,224,224)
    l1 = torch.rand(1,3,112,112)
    output, logit1, logit2, logit3, logit4 = model(input,l1,l1,l1,l1)
    print(output.shape)


    #summary(model, (3, 224, 224), device='cpu')
