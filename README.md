# PSSF

训练入口 train.py 取自本地 newwww.py，使用 PSSFNet，以三个尺度训练。主输出与四个子图输出的损失权重依次为 0.60、0.20、0.10、0.05、0.05。训练和测试共用 utils/utils.py 中的 build_pssf()，构造时将上游的分支调用接到 ImprovedSubgraphBranch。model/ 的七个 Python 文件逐字节对应 [PSSF 上游版本](https://github.com/zgh676/PSSF/tree/8c52e17c151e7cb3fc491e7aa9d0650ad4ceabea)。

在本目录安装依赖并运行：

```powershell
python -m pip install -r requirements.txt
python train.py --train_path datasets/train --val_path datasets/val
python test.py --test_path datasets --pth_path snapshots/PSSF/PSSF.pth --train_save results
python eval.py --path datasets --testpath results
```

`datasets/` 留空。运行时提供 train、val、test 三个划分，每个划分含 image（也支持 images）和 masks 两个子目录，图像与掩膜一一同名。建议使用 PNG，掩膜前景值为 255、背景为 0。训练默认边长 256，批量 6，每轮用验证集 Dice 选择权重。测试将预测保存至 results/test，eval 读取预测和真实掩膜计算指标。
