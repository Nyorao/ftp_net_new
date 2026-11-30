"""Evaluate a trained FTP-Net checkpoint on the test split.

Steps: 2D slice inference -> save prediction PNGs -> rebuild 3D volumes in the
format of the 3D labels (.mha for SPIDER, .nii.gz for MRSpineSeg) -> per-class
Dice / HD95 / Jaccard / ASD (see utils/png2mha_evaluate_order.py).

Usage (from the project root):
    CUDA_VISIBLE_DEVICES=0 python test.py --config configs/ftp_net.yaml
"""
import logging
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset.dataset_frequency_text import Spider_dataset
from utils.png2mha_evaluate_order import evaluator_from_config
from utils.runtime import (
    build_model,
    configure_cudnn,
    parse_config,
    resolve_num_classes,
    seed_everything,
)
from utils.utils import test_slice


def inference(args, model, test_save_path=None, compute_metrics=True):
    metric_list = []
    mean = []

    ds_valid = Spider_dataset(image_path=args.root_path,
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
                              z_spacing=args.z_spacing, compute_metrics=compute_metrics)
        if not compute_metrics:
            continue

        metric_list.append(np.array(metric_i))

        mean_i = np.nanmean(np.array(metric_i), axis=0)
        logging.info('case %s dice:%f  HD95:%f' % (
            file_name, mean_i[0], mean_i[1]))
        mean.append(mean_i)

    if not compute_metrics:
        return "Testing Finished!"
    # 所有测试数据结果
    metric_list = np.array(metric_list)
    for i in range(1, args.num_classes):
        logging.info("Mean class %d mean_dice %f mean_hd95 %f" % (
            i, np.nanmean(metric_list, axis=0)[i - 1][0], np.nanmean(metric_list, axis=0)[i - 1][1]))

    mean = np.array(mean)
    logging.info('mean Dice:%f  mean HD95:%f' % (np.nanmean(mean, axis=0)[0], np.nanmean(mean, axis=0)[1]))

    return "Testing Finished!"


def main():
    args, _ = parse_config(description=__doc__.splitlines()[0])
    print(args)
    configure_cudnn(args.deterministic)
    seed_everything(args.seed)

    args.num_classes = resolve_num_classes(args)
    args.is_pretrain = True

    print(torch.cuda.is_available())

    # Check 3D labels, complete cases and slice/volume alignment before inference.
    evaluator = evaluator_from_config(args, "test")
    evaluator.prepare(sorted(os.listdir(os.path.join(args.root_path, "test", "image"))))

    net = build_model(args)

    suffix = "_final_model.pth" if getattr(args, "final_test_only", False) else "_best_model.pth"
    snapshot = os.path.join(args.output_dir, args.model_name + suffix)

    msg = net.load_state_dict(torch.load(snapshot))
    print("self trained swin unet", msg)
    snapshot_name = os.path.basename(snapshot)

    log_folder = os.path.join(args.output_dir, "test_log")
    os.makedirs(log_folder, exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(log_folder, snapshot_name + ".txt"),
        level=logging.INFO,
        format="[%(asctime)s.%(msecs)03d] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info(snapshot_name)
    print(args.is_save)
    if not args.is_save:
        # The 3D reconstruction below reads the saved prediction PNGs.
        raise ValueError("test.py needs is_save: true to rebuild 3D volumes")
    test_save_path = os.path.join(args.output_dir, "predictions")
    args.test_save_dir = test_save_path
    os.makedirs(test_save_path, exist_ok=True)
    # 2D per-slice metrics are only computed in the legacy mode (eval_3d: false).
    inference(args, net, test_save_path, compute_metrics=not getattr(args, "eval_3d", True))

    logging.info("3D labels: %s (spacing=%s, orientation=%s)", evaluator.reference_dir,
                 evaluator.spacing, evaluator.orientation)
    evaluator.evaluate(test_save_path, os.path.join(test_save_path, "volumes"), log=logging.info)


if __name__ == "__main__":
    main()
