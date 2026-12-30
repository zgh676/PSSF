import os

from model.Split import split_13hw_image

os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

import torch
import torch.nn.functional as F
import numpy as np
import os, argparse

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from PIL import Image
from utils.dataloader import test_dataset, image_directory
from collections import OrderedDict


from utils.utils import build_pssf
# from demo330.unet5_M2_2_add import Unet # mei you te zhenf rong he
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)

parser = argparse.ArgumentParser()
parser.add_argument('--testsize', type=int, default=256, help='testing size')
# parser.add_argument('--pth_path', type=str, default='./Train/snapshots/unet5_322/unet5_322.pth')
parser.add_argument('--pth_path', type=str, default='snapshots/PSSF/PSSF.pth')  # Train_ISIC/snapshots/ISIC_1080_2/ISIC_1080_2.pth
# parser.add_argument('--pth_path', type=str, default='./demo330/snapshots/xnao330/xnao330.pth')  # mei you te zhenf rong he
parser.add_argument('--test_path', type=str , default='datasets')
parser.add_argument('--train_save', type=str, default='results')

opt = parser.parse_args()
with torch.no_grad():
    _data_name = 'test'
    data_path = os.path.join(opt.test_path, _data_name)
    print("#" * 20)
    print("Now test dir is: ", data_path)
    print("#" * 20)

    save_path = os.path.join(opt.train_save, _data_name)
    model = build_pssf()
    weights = torch.load(opt.pth_path,map_location='cpu')
    new_state_dict = OrderedDict()

    for k, v in weights.items():
        if 'total_ops' not in k and 'total_params' not in k:
            name = k
            new_state_dict[name] = v

    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()

    os.makedirs(save_path, exist_ok=True)
    image_root = image_directory(data_path)
    gt_root = '{}/masks/'.format(data_path)
    test_loader = test_dataset(image_root, gt_root, opt.testsize)

    for i in range(test_loader.size):
        image, gt, name = test_loader.load_data()
        l1, l2, l3, l4 = split_13hw_image(image)
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.to(device)
        l1 = l1.to(device)
        l2 = l2.to(device)
        l3 = l3.to(device)
        l4 = l4.to(device)
        res,res2,res3,res4,res5 = model(image, l1, l2, l3, l4)
        print(res.shape)
        res = F.interpolate(res, size=(gt.shape), mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)

        Image.fromarray((255 * res).round().astype(np.uint8)).save(os.path.join(save_path, name))
