import argparse
import os
import random
import sys

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
import logging

import config
from model.model_ftp import CPS
from utils.utils import test_slice
from dataset.dataset_frequency_text import Spider_dataset, TwoStreamBatchSampler, MultiEpochsDataLoader
from PIL import Image
import SimpleITK as sitk
from medpy import metric

from monai.metrics import DiceMetric
from tqdm import tqdm
import cv2


def inference(args, model, test_save_path=None):
    metric_list = []
    mean = []

    ds_valid = Spider_dataset(image_path=args.root_path,
                              # mask_path=args.mask_path,
                              image_size=args.image_size,
                              mode='test',
                              num_classes=args.num_classes,
                              tokenizer=args.bert_type,
                              text_length=args.text_length,
                              text_subdir=getattr(args, "text_subdir", "text"),
                              strict_text=getattr(args, "strict_text", None))
    val_loader = DataLoader(ds_valid, batch_size=1, shuffle=False, num_workers=1)
    model.eval()
    for i_batch, sampled_batch in enumerate(val_loader):
        volume_batch, label_batch, text_batch = sampled_batch['image'].cuda(), sampled_batch['label'], sampled_batch[
            'text']
        file_name = sampled_batch['file_name'][0]
        lf_batch, hf_batch = sampled_batch['lf'].cuda(), sampled_batch['hf'].cuda()
        metric_i = test_slice(image=volume_batch, lf_batch=lf_batch, hf_batch=hf_batch,
                                                               label=label_batch, text=text_batch, net=model,
                                                               classes=args.num_classes,
                                                               patch_size=[args.image_size, args.image_size],
                                                               test_save_path=test_save_path, case=file_name,
                                                               z_spacing=args.z_spacing)

        metric_list.append(np.array(metric_i))

        mean_i = np.nanmean(np.array(metric_i), axis=0)
        logging.info('case %s dice:%f  HD95:%f' % (
            file_name, mean_i[0], mean_i[1]))
        mean.append(mean_i)

    # 所有测试数据结果
    metric_list = np.array(metric_list)
    for i in range(1, args.num_classes):
        logging.info("Mean class %d mean_dice %f mean_hd95 %f" % (
            i, np.nanmean(metric_list, axis=0)[i - 1][0], np.nanmean(metric_list, axis=0)[i - 1][1]))

    mean = np.array(mean)
    logging.info('mean Dice:%f  mean HD95:%f' % (np.nanmean(mean, axis=0)[0], np.nanmean(mean, axis=0)[1]))

    return "Testing Finished!"

# 排序方式
def sort_by_filename(image_name):
    # 分离文件名中的数字部分
    number_part = image_name.split('_')[-1].split('.')[0]
    return int(number_part)


from utils.spider_reconstruction import pngs2mha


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


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',
                        default='configs/ftp_net.yaml',
                        type=str,
                        help='config file')

    args = parser.parse_args()
    assert args.config is not None
    cfg = config.load_cfg_from_cfg_file(args.config)

    return cfg


if __name__ == "__main__":
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    args = get_parser()
    print(args)
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    dataset_name = args.dataset
    dataset_config = {
        "spider": {
            "root_path": args.root_path,
            "num_classes": 20,
        },
    }
    args.num_classes = dataset_config[dataset_name]["num_classes"]
    args.root_path = dataset_config[dataset_name]["root_path"]
    args.is_pretrain = True

    print(torch.cuda.is_available())

    txt_emb = torch.load(args.text_emb_path).cuda()
    net = CPS(in_chans=args.in_chans, num_classes=args.num_classes, bert_type=args.bert_type,
              txt_emb=txt_emb, text_length=args.text_length, vision_type=args.vision_type).cuda()

    suffix = "_final_model.pth" if getattr(args, "final_test_only", False) else "_best_model.pth"
    snapshot = os.path.join(args.output_dir, args.model_name + suffix)

    msg = net.load_state_dict(torch.load(snapshot))
    print("self trained swin unet", msg)
    snapshot_name = snapshot.split("/")[-1]

    log_folder = "./test_log/test_log_"
    os.makedirs(log_folder, exist_ok=True)
    logging.basicConfig(
        filename=log_folder + "/" + snapshot_name + ".txt",
        level=logging.INFO,
        format="[%(asctime)s.%(msecs)03d] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info(snapshot_name)
    print(args.is_save)
    if args.is_save:
        args.test_save_dir = os.path.join(args.output_dir, "predictions")
        test_save_path = args.test_save_dir
        os.makedirs(test_save_path, exist_ok=True)
    else:
        test_save_path = None
    inference(args, net, test_save_path)

    label_path = getattr(args, 'mha_label_path', os.path.join(os.path.dirname(args.root_path), 'mha', 'test', 'label'))
    slice_path = test_save_path
    os.makedirs(slice_path, exist_ok=True)
    output_path = os.path.join(test_save_path, 'mha')
    os.makedirs(output_path, exist_ok=True)
    files = sorted(os.listdir(label_path))
    for file in tqdm(files, desc="Processing images"):
        original_mha_path = os.path.join(label_path, file)
        label = sitk.ReadImage(original_mha_path)
        # 对mask图像进行处理
        pngs2mha(slice_path, output_path, file, label)
    evaluate(output_path, label_path)
