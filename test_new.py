"""Evaluate a trained FTP-Net checkpoint on the validation split and save
"image / GT / prediction" comparison figures.

Usage (from the project root):
    CUDA_VISIBLE_DEVICES=0 python test_new.py --config configs/ftp_net.yaml --max_visual 10
"""
import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")  # headless servers: figures are only written to disk
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.dataset_frequency_text import Spider_dataset
from utils.png2mha_evaluate_order import evaluator_from_config
from utils.runtime import build_model, configure_cudnn, parse_config, seed_everything
from utils.utils import test_slice


def inference_and_visualize(args, model, val_save_path, visual_save_path, max_visualize=10):
    """
    跑验证集指标，并可视化其中的前几张
    :param args: 配置参数
    :param model: 训练好的网络模型
    :param val_save_path: 验证集 2D 预测结果保存路径
    :param visual_save_path: 画图可视化结果保存路径
    :param max_visualize: 最多可视化多少张切片（防止把硬盘撑爆）
    """
    metric_list = []
    mean = []

    # 1. 构建验证集 DataLoader (将 mode 设为 'valid')
    ds_valid = Spider_dataset(image_path=args.root_path,
                              image_size=args.image_size,
                              mode='valid',  # 切换为验证集
                              num_classes=args.num_classes,
                              tokenizer=args.bert_type,
                              text_length=args.text_length,
                              text_subdir=getattr(args, "text_subdir", "text"),
                              strict_text=getattr(args, "strict_text", None))
    val_loader = DataLoader(ds_valid, batch_size=1, shuffle=False, num_workers=1)
    
    model.eval()
    visual_count = 0  # 计数器

    logging.info(f"开始跑验证集，总计样本数: {len(val_loader)}...")
    
    for i_batch, sampled_batch in enumerate(tqdm(val_loader, desc="Validation Inference")):
        volume_batch = sampled_batch['image'].cuda()
        label_batch = sampled_batch['label']
        text_batch = sampled_batch['text']
        file_name = sampled_batch['file_name'][0]
        lf_batch = sampled_batch['lf'].cuda()
        hf_batch = sampled_batch['hf'].cuda()

        # 2. 调用原本的 test_slice 函数生成预测，并保存 2D 预测图到 val_save_path
        metric_i = test_slice(image=volume_batch, lf_batch=lf_batch, hf_batch=hf_batch,
                              label=label_batch, text=text_batch, net=model,
                              classes=args.num_classes,
                              patch_size=[args.image_size, args.image_size],
                              test_save_path=val_save_path, case=file_name,
                              z_spacing=args.z_spacing)

        metric_list.append(np.array(metric_i))
        mean_i = np.nanmean(np.array(metric_i), axis=0)
        logging.info('Case %s -> Dice: %.4f  HD95: %.4f' % (file_name, mean_i[0], mean_i[1]))
        mean.append(mean_i)

        # 3. 核心可视化逻辑：挑选前 max_visualize 张切片进行画图对比
        if visual_count < max_visualize:
            try:
                # 从刚刚生成的 val_save_path 中读取模型输出的预测图片
                pred_img_name = file_name.split('.')[0] + "_pred.png"
                pred_img_path = os.path.join(val_save_path, pred_img_name)
                
                if os.path.exists(pred_img_path):
                    # 读取已经预测好的图
                    pred_mask = plt.imread(pred_img_path)
                    
                    # 修复点 1：使用 .squeeze() 强行压缩大小为 1 的多余维度，将 (1, 512, 512) 转换为 (512, 512)
                    raw_img = volume_batch[0, 0].cpu().numpy().squeeze()
                    
                    # 修复点 2：同样对标签进行 .squeeze() 降维
                    gt_mask = label_batch[0].cpu().numpy().squeeze()

                    # 创建 1行3列 的画布：原图 | 真实标签 | 模型预测
                    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                    
                    # 子图 1：原始 MRI
                    axes[0].imshow(raw_img, cmap='gray')
                    axes[0].set_title(f"Original MRI\n({file_name})", fontsize=10)
                    axes[0].axis('off')
                    
                    # 子图 2：Ground Truth (脊柱 20 类包含丰富色彩)
                    axes[1].imshow(gt_mask, cmap='jet', vmin=0, vmax=args.num_classes - 1)
                    axes[1].set_title("Ground Truth (GT)", fontsize=10)
                    axes[1].axis('off')
                    
                    # 子图 3：模型预测图
                    # 修复点 3：如果 test_slice 保存的本来就是彩色 RGB 图，去掉 cmap='jet' 避免颜色错乱
                    axes[2].imshow(pred_mask)
                    axes[2].set_title(f"Model Prediction\n(Dice: {mean_i[0]:.4f})", fontsize=10)
                    axes[2].axis('off')

                    # 保存拼接图
                    save_fig_name = f"val_compare_{file_name.split('.')[0]}.png"
                    plt.savefig(os.path.join(visual_save_path, save_fig_name), bbox_inches='tight', dpi=150)
                    plt.close()
                    
                    visual_count += 1
            except Exception as e:
                logging.error(f"可视化 Case {file_name} 失败，错误原因: {e}")

    # 4. 统计并输出验证集全量平均指标
    metric_list = np.array(metric_list)
    for i in range(1, args.num_classes):
        logging.info("Mean class %d mean_dice %f mean_hd95 %f" % (
            i, np.nanmean(metric_list, axis=0)[i - 1][0], np.nanmean(metric_list, axis=0)[i - 1][1]))

    mean = np.array(mean)
    logging.info('--- 验证集最终总指标 ---')
    logging.info('Mean Validation Dice: %f  Mean Validation HD95: %f' % (np.nanmean(mean, axis=0)[0], np.nanmean(mean, axis=0)[1]))


def main():
    args, cli = parse_config(
        description=__doc__.splitlines()[0],
        add_arguments=lambda p: p.add_argument(
            '--max_visual', default=10, type=int, help='max images to visualize'),
    )
    args.max_visual = cli.max_visual

    # 设置随机种子保证可复现性
    seed_everything(args.seed)
    configure_cudnn(args.deterministic)

    args.num_classes = 20
    args.is_pretrain = True

    # 初始化网络并加载最优权重
    net = build_model(args)

    snapshot = os.path.join(args.output_dir, args.model_name + "_best_model.pth")
    msg = net.load_state_dict(torch.load(snapshot))
    print("加载最佳模型权重成功:", msg)

    # 日志写到实验目录下，避免不同实验互相覆盖
    log_folder = os.path.join(args.output_dir, "val_log")
    os.makedirs(log_folder, exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(log_folder, "val_metrics_log.txt"),
        level=logging.INFO,
        format="[%(asctime)s.%(msecs)03d] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))

    # 验证集 2D 预测切片保存路径
    val_save_path = os.path.join(args.output_dir, "val_predictions")
    os.makedirs(val_save_path, exist_ok=True)

    # 验证集【三视图拼接可视化】保存路径
    visual_save_path = os.path.join(args.output_dir, "val_visualizations")
    os.makedirs(visual_save_path, exist_ok=True)

    evaluator = None
    if getattr(args, "eval_3d", True):
        evaluator = evaluator_from_config(args, "valid")
        evaluator.prepare(sorted(os.listdir(os.path.join(args.root_path, "valid", "image"))))

    # 运行推理并画图
    inference_and_visualize(args, net, val_save_path, visual_save_path, max_visualize=args.max_visual)

    # 2D 切片重组为 3D 体数据后评估（eval_3d: false 时跳过）
    if evaluator is not None:
        evaluator.evaluate(val_save_path, os.path.join(val_save_path, "volumes"), log=logging.info)
    print(f"验证集运行完成！对比可视化图片已保存在: {visual_save_path}")


if __name__ == "__main__":
    main()
