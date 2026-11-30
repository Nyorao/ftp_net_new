"""Legacy 2D-PNG -> 3D-MHA reconstruction and evaluation (voxel-unit HD95/ASD).

Used by ``test.py``. For the stricter evaluator with physical spacing, see
``evaluation3d/``.
"""
import os

import numpy as np
import SimpleITK as sitk
from medpy import metric
from tqdm import tqdm


# 排序方式
def sort_by_filename(image_name):
    # 分离文件名中的数字部分
    number_part = image_name.split('_')[-1].split('.')[0]
    return int(number_part)


# Share exactly the same reconstruction as test.py. Prediction PNGs include
# the extra vertical flip applied by utils.utils.test_slice.
if __package__:
    from .spider_reconstruction import pngs2mha
else:
    from spider_reconstruction import pngs2mha


def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    # print(f'pred shape:{pred.shape}  gt shape:{gt.shape}')
    if pred.sum() > 0 and gt.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        jc = metric.binary.jc(pred, gt)
        asd = metric.binary.asd(pred, gt)
        return dice, hd95, jc, asd
    elif gt.sum() == 0:
        return np.nan, np.nan, np.nan, np.nan
    else:
        return 0, np.nan, 0, np.nan


def evaluate(predict_dir, label_dir):
    gts = sorted(os.listdir(label_dir))
    metric_list = []
    mean = []
    for filename in tqdm(gts, desc="Processing images"):
        predict_path = os.path.join(predict_dir, filename)
        gt_path = os.path.join(label_dir, filename)
        predict = sitk.ReadImage(predict_path)
        predict = sitk.GetArrayFromImage(predict)
        gt = sitk.ReadImage(gt_path)
        gt = sitk.GetArrayFromImage(gt)
        # predict = predict.transpose(2, 1, 0)
        # print(f'predict shape {predict.shape}  gt shape {gt.shape}')
        metric_i = []
        for i in range(1, 20):
            metric_i.append(calculate_metric_percase(predict == i, gt == i))
        # for i in range(len(metric_i)):
        #     if metric_i[i][1] == 0:
        #         metric_i[i] = list(metric_i[i])
        #         metric_i[i][0] = np.nan
        #         metric_i[i][1] = np.nan
        metric_list.append(np.array(metric_i))
        mean_i = np.nanmean(np.array(metric_i), axis=0)
        print(f'case {filename} dice:{mean_i[0]}  HD95:{mean_i[1]}  jc:{mean_i[2]}  ASD:{mean_i[3]}')
        mean.append(mean_i)

    metric_list = np.array(metric_list)
    for i in range(1, 20):
        print(f"Mean class {i} mean_dice {np.nanmean(metric_list, axis=0)[i - 1][0]} mean_hd95 {np.nanmean(metric_list, axis=0)[i - 1][1]}  "
              f"mean jc {np.nanmean(metric_list, axis=0)[i - 1][2]}  mean ASD {np.nanmean(metric_list, axis=0)[i - 1][3]}")

    mean = np.array(mean)
    print(f'mean Dice:{np.nanmean(mean, axis=0)[0]}  mean HD95:{np.nanmean(mean, axis=0)[1]}  '
          f'mean jc:{np.nanmean(mean, axis=0)[2]}  mean ASD:{np.nanmean(mean, axis=0)[3]}')



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--label-path', default='/data/zhp/dateset_spine copy/spider/mha/test/label')
    parser.add_argument('--slice-path', default='/home/zhp/ftp_net_new/save_models_qwen3_8_flash_valid_20260923/test')
    parser.add_argument('--output-path', default='/home/zhp/ftp_net_tmp')
    args = parser.parse_args()
    os.makedirs(args.output_path, exist_ok=True)
    for file in tqdm(sorted(f for f in os.listdir(args.label_path) if f.endswith('.mha'))):
        label = sitk.ReadImage(os.path.join(args.label_path, file))
        pngs2mha(args.slice_path, args.output_path, file, label)
    print('Distance metrics below use voxel units (legacy convention), not physical mm.')
    evaluate(args.output_path, args.label_path)
