import os
import argparse
from PIL import Image
import numpy as np
from tools.utils import AverageMeter
from metrics import dice_coef, iou_score,get_F1,get_accuracy,get_recall,get_precision
if __name__=='__main__':
    parse=argparse.ArgumentParser()
    parse.add_argument('--testpath', type=str,
                       default="results")
    parse.add_argument('--path', type=str, default="datasets")
    args=parse.parse_args()

    dataname=os.listdir(args.path)

    #for _dataname in dataname:
    for _dataname in ['test']:
        # gt 路径
        gtpath=os.path.join(args.path,_dataname,"masks")
        prepath=os.path.join(args.testpath,_dataname)
        # 每一个gt的name
        files=os.listdir(gtpath)
        lens=len(files)
        print("##"*20)
        print(_dataname,"length: ",lens)
        print("##"*20)
        # 保存变量
        iou= AverageMeter()
        dice= AverageMeter()
        f1=AverageMeter()
        acc=AverageMeter()
        recall=AverageMeter()
        precision=AverageMeter()
        # 遍历gt
        for file in files:
            gtfile=os.path.join(gtpath,file)
            prefile=os.path.join(prepath,os.path.splitext(file)[0]+".png")
            # 预处理
            gt=Image.open(gtfile).convert('L')
            pre=Image.open(prefile).convert('L')
            gt=np.asarray(gt)
            pre=np.asarray(pre)
            h,w=gt.shape[:2]
            gt=gt.reshape(h,w,1)/255.0
            pre=pre.reshape(h,w,1)/255.0

            # 计算指标
            iou.update(iou_score(pre,gt))
            dice.update(dice_coef(pre,gt))
            f1.update(get_F1(pre,gt))
            acc.update(get_accuracy(pre,gt))
            recall.update(get_recall(pre,gt))
            precision.update(get_precision(pre,gt))

        print("Dice",dice.avg)
        print("Iou",iou.avg)
        print("recall",recall.avg)
        print("precision",precision.avg)
        print("acc:",acc.avg)
        print("f1",f1.avg)
