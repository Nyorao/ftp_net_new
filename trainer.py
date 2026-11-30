import argparse
import logging
import os
import random
import sys
import time

import monai
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils.utils import DiceLoss
from utils.utils import test_slice
from dataset.dataset_frequency_text import (
    Spider_dataset,
    TwoStreamBatchSampler,
    MultiEpochsDataLoader,
)
import SimpleITK as sitk
import torch.nn.functional as F
from utils.utils import hf_weighted_ce_loss,get_boundary_and_interior_masks


def inference(model, args, test_save_path=None):
    metric_list = []
    mean = []
    track_classes = bool(getattr(args, "track_class_metrics", False))
    class_counts = np.zeros((3, args.num_classes), dtype=np.int64)

    ds_valid = Spider_dataset(
        image_path=args.root_path,
        # mask_path=args.mask_path,
        image_size=args.image_size,
        mode=getattr(args, "eval_split", "test"),
        num_classes=args.num_classes,
        tokenizer=args.bert_type,
        text_length=args.text_length,
        text_subdir=getattr(args, "text_subdir", "text"),
        strict_text=getattr(args, "strict_text", None),
    )
    val_loader = DataLoader(ds_valid, batch_size=1, shuffle=False, num_workers=1)
    model.eval()
    for i_batch, sampled_batch in enumerate(val_loader):
        volume_batch, label_batch, text_batch = (
            sampled_batch["image"].cuda(),
            sampled_batch["label"],
            sampled_batch["text"],
        )
        file_name = sampled_batch["file_name"][0]
        lf_batch, hf_batch = sampled_batch["lf"].cuda(), sampled_batch["hf"].cuda()
        metric_i = test_slice(
            image=volume_batch,
            lf_batch=lf_batch,
            hf_batch=hf_batch,
            label=label_batch,
            text=text_batch,
            net=model,
            classes=args.num_classes,
            patch_size=[args.image_size, args.image_size],
            test_save_path=test_save_path,
            case=file_name,
            z_spacing=args.z_spacing,
            return_counts=track_classes,
        )
        if track_classes:
            metric_i, counts_i = metric_i
            class_counts += counts_i

        # unique_labels = np.unique(label_batch.squeeze(0).cpu().detach().numpy())
        metric_list.append(np.array(metric_i))

        mean_i = np.nanmean(np.array(metric_i), axis=0)
        logging.info("case %s dice:%f  HD95:%f" % (file_name, mean_i[0], mean_i[1]))
        mean.append(mean_i)

        # 所有测试数据结果
    metric_list = np.array(metric_list)
    for i in range(1, args.num_classes):
        logging.info(
            "Mean class %d mean_dice %f mean_hd95 %f"
            % (
                i,
                np.nanmean(metric_list, axis=0)[i - 1][0],
                np.nanmean(metric_list, axis=0)[i - 1][1],
            )
        )
        

    mean = np.array(mean)
    if track_classes:
        import json
        tp, gt_count, pred_count = class_counts
        recall = np.divide(tp, gt_count, out=np.full(args.num_classes, np.nan), where=gt_count > 0)
        per_class = np.nanmean(metric_list, axis=0)[:, 0]
        record = dict(epoch=getattr(args, "current_epoch", None),
                      split=getattr(args, "eval_split", "test"),
                      mean_dice=float(np.nanmean(mean, axis=0)[0]),
                      classes={str(c): dict(dice=float(per_class[c-1]), recall=float(recall[c]),
                                           true_positive=int(tp[c]), gt_pixels=int(gt_count[c]),
                                           predicted_pixels=int(pred_count[c]))
                               for c in range(1, args.num_classes)})
        with open(os.path.join(args.output_dir, "class_metrics.jsonl"), "a") as stream:
            stream.write(json.dumps(record) + "\n")
        logging.info("Rare-class validation/test metrics: %s", {c: record["classes"][c] for c in ("9", "19")})
    logging.info(
        "mean Dice:%f  mean HD95:%f"
        % (np.nanmean(mean, axis=0)[0], np.nanmean(mean, axis=0)[1])
    )

    return np.nanmean(mean, axis=0)[0], np.nanmean(mean, axis=0)[1]


def trainer_spider(args, model, snapshot_path):
    final_only = bool(getattr(args, "final_test_only", False))
    if getattr(args, "test_after_training", False) and getattr(args, "eval_split", "test") != "valid":
        raise ValueError("test_after_training requires model selection on valid")
    if final_only and int(getattr(args, "region_eval_interval", 0)) > 0:
        raise ValueError("final_test_only requires region_eval_interval=0")
    os.makedirs(os.path.join(snapshot_path, "test"), exist_ok=True)
    test_save_path = os.path.join(snapshot_path, "test")
    if getattr(args, "eval_split", "test") == "valid":
        test_save_path = None
    logging.basicConfig(
        filename=snapshot_path + "/log.txt",
        level=logging.INFO,
        format="[%(asctime)s.%(msecs)03d] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size * args.n_gpu
    db_train = Spider_dataset(
        image_path=args.root_path,
        image_size=args.image_size,
        mode="train",
        num_classes=args.num_classes,
        tokenizer=args.bert_type,
        text_length=args.text_length,
        text_subdir=getattr(args, "text_subdir", "text"),
        strict_text=getattr(args, "strict_text", None),
        augmentation=getattr(args, "augmentation", None),
        labeled_count=args.labelnum,
    )
    print("The length of train set is: {}".format(len(db_train)))

    labelnum = args.labelnum
    labeled_idxs = list(range(labelnum))
    unlabeled_idxs = list(range(labelnum, args.max_samples))

    rare_labeled_idxs = [idx for idx in db_train.rare_indices if idx < labelnum]
    print("Rare labeled samples:", len(rare_labeled_idxs))
    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    # batch_sampler = TwoStreamBatchSampler(
    #     labeled_idxs, unlabeled_idxs, batch_size, batch_size - args.labeled_bs
    # )
    batch_sampler = TwoStreamBatchSampler(
        labeled_idxs,
        unlabeled_idxs,
        batch_size,
        batch_size - args.labeled_bs,
        rare_indices=rare_labeled_idxs,
        rare_weight=3.0,#oversamle小类别超采样开关
    )

    trainloader = MultiEpochsDataLoader(
        db_train,
        batch_sampler=batch_sampler,
        num_workers=4,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )
    # 定义两个优化器
    optimizer_l = optim.AdamW(
        model.branch1.parameters(),
        lr=base_lr,
        weight_decay=0.05,
        eps=1e-5,
        betas=(0.9, 0.999),
    )
    optimizer_r = optim.AdamW(
        model.branch2.parameters(),
        lr=base_lr,
        weight_decay=0.05,
        eps=1e-5,
        betas=(0.9, 0.999),
    )

    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()
    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(num_classes)
    writer = SummaryWriter(snapshot_path + "/log")
    # Optional diagnostics use a fixed validation set, never the changing
    # training pseudo-label regions. They do not contribute to optimization.
    region_history = None
    region_interval = int(getattr(args, "region_eval_interval", 0))
    if region_interval > 0:
        from datetime import datetime
        from utils.region_diagnostics import RegionHistory, measure_model, plot_history

        region_radius = int(getattr(args, "region_boundary_radius", 2))
        if region_radius < 1:
            raise ValueError("region_boundary_radius must be positive")
        region_dataset = Spider_dataset(
            image_path=args.root_path, image_size=args.image_size, mode="valid",
            num_classes=args.num_classes, tokenizer=args.bert_type,
            text_length=args.text_length,
            text_subdir=getattr(args, "text_subdir", "text"),
            strict_text=getattr(args, "strict_text", None),
        )
        if not len(region_dataset):
            raise ValueError("Region diagnostics require a nonempty valid split")
        region_loader = DataLoader(
            region_dataset, batch_size=1, shuffle=False, num_workers=0,
            generator=torch.Generator().manual_seed(args.seed),
        )
        run_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        region_history = RegionHistory(
            os.path.join(snapshot_path, "region_diagnostics", run_name),
            {
                "split": "valid", "root_path": os.path.abspath(args.root_path),
                "image_size": args.image_size, "boundary_radius_pixels": region_radius,
                "boundary_definition": "GT label changes within square neighborhood; nearest padding",
                "aggregation": "pooled misclassified pixels / region pixels",
                "prompt_source": getattr(args, "region_prompt_source", "unverified-existing-files"),
                "samples": region_dataset.image_list,
                "config": dict(args),
            },
        )
        logging.info("Region diagnostics: %s; prompt provenance: %s", region_history.path,
                     getattr(args, "region_prompt_source", "unverified-existing-files"))

        def record_regions(epoch, iteration):
            # Validation must not advance RNGs used by training augmentation.
            python_state, numpy_state = random.getstate(), np.random.get_state()
            try:
                with torch.random.fork_rng():
                    measurements = measure_model(model, region_loader, region_radius)
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
            region_history.append(epoch, iteration, measurements)
            for view in ("visual", "guided"):
                plot_history(region_history.path, view=view)
            logging.info("Recorded regional errors at epoch %d: %s", epoch, region_history.path)

        record_regions(0, 0)
    iter_num = 0
    max_epoch = args.max_epochs
    max_iterations = args.max_epochs * len(
        trainloader
    )  # max_epoch = max_iterations // len(trainloader) + 1
    logging.info(
        "{} iterations per epoch. {} max iterations ".format(
            len(trainloader), max_iterations
        )
    )

    iterator = tqdm(range(max_epoch), ncols=70, file=sys.stdout)
    best_dice = 0
    best_epoch = None
    for epoch_num in iterator:
        args.current_epoch = epoch_num + 1
        for i_batch, sampled_batch in enumerate(trainloader):
            if "rare_aug_applied" in sampled_batch and i_batch % 100 == 0:
                active = sampled_batch["rare_aug_applied"].bool()
                logging.info("Augmentation batch: rare=%d crop=%d text2_drop=%d fallback=%d min_retention=%s",
                             int(active.sum()), int(sampled_batch["aug_crop"].sum()),
                             int(sampled_batch["text2_dropped"].sum()),
                             int(sampled_batch["rare_aug_fallback"].sum()),
                             float(sampled_batch["rare_retention_ratio"][active].min()) if active.any() else None)
            volume_batch, label_batch, text_batch = (
                sampled_batch["image"].cuda(),
                sampled_batch["label"].cuda(),
                sampled_batch["text"],
            )
            lf_batch, hf_batch = sampled_batch["lf"].cuda(), sampled_batch["hf"].cuda()
            text_batch["input_ids"] = text_batch["input_ids"].cuda()
            text_batch["attention_mask"] = text_batch["attention_mask"].cuda()

            text_batch["input_ids2"] = text_batch["input_ids2"].cuda()
            text_batch["attention_mask2"] = text_batch["attention_mask2"].cuda()

            gts = label_batch[: args.labeled_bs]
            gts = gts.squeeze(1)
            imgs = volume_batch[: args.labeled_bs]
            unsup_imgs = volume_batch[args.labeled_bs :]
            lf = lf_batch[: args.labeled_bs]
            unsup_lf = lf_batch[args.labeled_bs :]
            hf = hf_batch[: args.labeled_bs]
            unsup_hf = hf_batch[args.labeled_bs :]
            sup_text = {
                "input_ids": text_batch["input_ids"][: args.labeled_bs],
                "attention_mask": text_batch["attention_mask"][: args.labeled_bs],
            }
            sup_text2 = {
                "input_ids": text_batch["input_ids2"][: args.labeled_bs],
                "attention_mask": text_batch["attention_mask2"][: args.labeled_bs],
            }
            unsup_text = {
                "input_ids": text_batch["input_ids"][args.labeled_bs :],
                "attention_mask": text_batch["attention_mask"][args.labeled_bs :],
            }
            unsup_text2 = {
                "input_ids": text_batch["input_ids2"][args.labeled_bs :],
                "attention_mask": text_batch["attention_mask2"][args.labeled_bs :],
            }

            pred_sup_l, pred_sup_l_text = model(
                [torch.cat([imgs, lf], dim=1), sup_text,sup_text2], step=1
            )
            pred_unsup_l, pred_unsup_l_text = model(
                [torch.cat([unsup_imgs, unsup_lf], dim=1), unsup_text,unsup_text2], step=1
            )

            pred_sup_r, pred_sup_r_pixel = model(torch.cat([imgs, hf], dim=1), step=2)
            pred_unsup_r, pred_unsup_r_pixel = model(
                torch.cat([unsup_imgs, unsup_hf], dim=1), step=2
            )

            # 有监督损失
            loss_sup_ce_l = ce_loss(pred_sup_l_text, gts[:].long())
            loss_sup_dice_l = dice_loss(pred_sup_l_text, gts, softmax=True)
            # loss_sup_l = 0.4 * loss_sup_ce_l + 0.6 * loss_sup_dice_l
            
            # 引入原创的文本驱动高频重建损失 (权重给到 0.5，逼迫它学习)
            loss_sup_l = 0.4 * loss_sup_ce_l + 0.6 * loss_sup_dice_l 

            loss_sup_ce_r = ce_loss(pred_sup_r_pixel, gts[:].long())
            loss_sup_dice_r = dice_loss(pred_sup_r_pixel, gts, softmax=True)
            loss_sup_r = 0.4 * loss_sup_ce_r + 0.6 * loss_sup_dice_r
            # 原损失
            # loss_sup_ce_r = ce_loss(pred_sup_r_pixel, gts[:].long())
            # loss_sup_dice_r = dice_loss(pred_sup_r_pixel, gts, softmax=True)
            # loss_sup_r = 0.4 * loss_sup_ce_r + 0.6 * loss_sup_dice_r

            # CPS损失
            pred_l_text = torch.cat([pred_sup_l_text, pred_unsup_l_text], dim=0)
            pred_r_pixel = torch.cat([pred_sup_r_pixel, pred_unsup_r_pixel], dim=0)
            #生成伪标签
            max_l_text = torch.argmax(torch.softmax(pred_l_text, dim=1), dim=1)
            max_r_pixel = torch.argmax(torch.softmax(pred_r_pixel, dim=1), dim=1)
            #原处理
            # loss_ce_l = ce_loss(pred_l_text, max_r_pixel[:].long())
            # loss_dice_l = dice_loss(pred_l_text, max_r_pixel, softmax=True)
            # cps_loss_l = 0.4 * loss_ce_l + 0.6 * loss_dice_l

            # loss_ce_r = hf_weighted_ce_loss(pred_r_pixel, max_l_text[:].long(), hf_batch, alpha=2.0)
            # loss_dice_r = dice_loss(pred_r_pixel, max_l_text, softmax=True)
            # cps_loss_r = 0.4 * loss_ce_r + 0.6 * loss_dice_r
            # cps_loss = cps_loss_l + cps_loss_r

            # 提取右分支 (高频) 的锐利边界
            boundary_mask_r, _ = get_boundary_and_interior_masks(max_r_pixel, num_classes=20, kernel_size=5)
            _, interior_mask_l = get_boundary_and_interior_masks(max_l_text, num_classes=20, kernel_size=5)

            # 2. 左分支向右分支学习 (只学边界)
            # ---> 修复此处：使用 F.cross_entropy <---
            ce_l_raw = F.cross_entropy(pred_l_text, max_r_pixel[:].long(), reduction='none')
            loss_ce_l = (ce_l_raw * boundary_mask_r).sum() / (boundary_mask_r.sum() + 1e-8)
            
            # 3. 右分支向左分支学习 (只学内部核心语义)
            # ---> 修复此处：使用 F.cross_entropy <---
            ce_r_raw = F.cross_entropy(pred_r_pixel, max_l_text[:].long(), reduction='none')
            loss_ce_r = (ce_r_raw * interior_mask_l).sum() / (interior_mask_l.sum() + 1e-8)
            
            # 4. 汇总 CPS 损失
            loss_dice_l = dice_loss(pred_l_text, max_r_pixel, softmax=True)
            loss_dice_r = dice_loss(pred_r_pixel, max_l_text, softmax=True)
            
            cps_loss_l = 0.4 * loss_ce_l + 0.6 * loss_dice_l
            cps_loss_r = 0.4 * loss_ce_r + 0.6 * loss_dice_r
            cps_loss = cps_loss_l + cps_loss_r
            # 提示监督
            max_l_unsup_text = torch.argmax(
                torch.softmax(pred_unsup_l_text, dim=1), dim=1
            )
            loss_unsup_ce_l = ce_loss(pred_unsup_l, max_l_unsup_text[:].long())
            loss_unsup_dice_l = dice_loss(pred_unsup_l, max_l_unsup_text, softmax=True)
            # 原损失
            loss_unsup_l = 0.4 * loss_unsup_ce_l + 0.6 * loss_unsup_dice_l
            
            # 将其加入到左分支的无监督总损失中 (权重同样给 0.5)
            loss_unsup_l = 0.4 * loss_unsup_ce_l + 0.6 * loss_unsup_dice_l 

            max_r_unsup_pixel = torch.argmax(
                torch.softmax(pred_unsup_r_pixel, dim=1), dim=1
            )
            loss_unsup_ce_r = ce_loss(pred_unsup_r, max_r_unsup_pixel[:].long())
            loss_unsup_dice_r = dice_loss(pred_unsup_r, max_r_unsup_pixel, softmax=True)
            loss_unsup_r = 0.4 * loss_unsup_ce_r + 0.6 * loss_unsup_dice_r

            a = max(1, 1.25 - 0.005 * epoch_num)
            b = min(0.25, 0.005 * epoch_num)
            # logging.info('a: %f, b: %f', a, b)
            loss = (
                a * loss_sup_l
                + a * loss_sup_r
                + cps_loss
                + b * loss_unsup_l
                + b * loss_unsup_r
            )
            # loss = loss_sup_l + loss_sup_r
            optimizer_l.zero_grad()
            optimizer_r.zero_grad()
            loss.backward()
            optimizer_l.step()
            optimizer_r.step()

            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer_l.param_groups:
                param_group["lr"] = lr_
            for param_group in optimizer_r.param_groups:
                param_group["lr"] = lr_
            iter_num = iter_num + 1

            writer.add_scalar("info/lr", lr_, iter_num)
            writer.add_scalar(
                "info/total_loss",
                loss.as_tensor() if isinstance(loss, monai.data.MetaTensor) else loss,
                iter_num,
            )
            writer.add_scalar(
                "info/loss_sup_l",
                loss_sup_l.as_tensor()
                if isinstance(loss_sup_l, monai.data.MetaTensor)
                else loss_sup_l,
                iter_num,
            )
            writer.add_scalar(
                "info/loss_sup_r",
                loss_sup_r.as_tensor()
                if isinstance(loss_sup_r, monai.data.MetaTensor)
                else loss_sup_r,
                iter_num,
            )
            writer.add_scalar(
                "info/loss_cps_l",
                cps_loss_l.as_tensor()
                if isinstance(cps_loss_l, monai.data.MetaTensor)
                else cps_loss_l,
                iter_num,
            )
            writer.add_scalar(
                "info/loss_cps_r",
                cps_loss_r.as_tensor()
                if isinstance(cps_loss_r, monai.data.MetaTensor)
                else cps_loss_r,
                iter_num,
            )
            writer.add_scalar(
                "info/loss_unsup_l",
                loss_unsup_l.as_tensor()
                if isinstance(loss_unsup_l, monai.data.MetaTensor)
                else loss_unsup_l,
                iter_num,
            )
            writer.add_scalar(
                "info/loss_unsup_r",
                loss_unsup_r.as_tensor()
                if isinstance(loss_unsup_r, monai.data.MetaTensor)
                else loss_unsup_r,
                iter_num,
            )

            logging.info(
                "iteration %d : loss : %f, loss_sup_l: %f, loss_sup_r: %f, cps_loss_l: %f, cps_loss_r: %f, loss_unsup_l: %f, loss_unsup_r: %f"
                % (
                    iter_num,
                    loss.item(),
                    loss_sup_l.item(),
                    loss_sup_r.item(),
                    cps_loss_l.item(),
                    cps_loss_r.item(),
                    loss_unsup_l.item(),
                    loss_unsup_r.item(),
                )
            )
            

        if region_history is not None and (
            (epoch_num + 1) % region_interval == 0 or epoch_num + 1 == max_epoch
        ):
            record_regions(epoch_num + 1, iter_num)

        # Fixed-budget protocol: never evaluate/select on test during training.
        if final_only:
            if epoch_num + 1 == max_epoch:
                import json
                final_path = os.path.join(snapshot_path, f"{args.model_name}_final_model.pth")
                torch.save(model.state_dict(), final_path)
                logging.info("Saved final model after %d epochs: %s", max_epoch, final_path)
                mean_dice, mean_hd95 = inference(model, args, test_save_path=test_save_path)
                with open(os.path.join(snapshot_path, "final_test_metrics.json"), "w") as stream:
                    json.dump(dict(epoch=max_epoch, iteration=iter_num,
                                   checkpoint=final_path, split=args.eval_split,
                                   text_subdir=getattr(args, "text_subdir", "text"),
                                   mean_dice=float(mean_dice), mean_hd95=float(mean_hd95)),
                              stream, indent=2)
                iterator.close()
                break
            continue

        # Validation/model selection for the existing protocol.
        eval_interval = args.eval_interval
        if epoch_num >= int(getattr(args, "eval_start_epoch", max_epoch / 4)) and (epoch_num + 1) % eval_interval == 0:
            logging.info("*" * 20)
            logging.info(f"Running Inference after epoch {epoch_num}")
            print(f"Epoch {epoch_num}")
            mean_dice, mean_hd95 = inference(model, args, test_save_path=test_save_path)

            if mean_dice > best_dice:
                best_dice = mean_dice
                best_epoch = epoch_num + 1
                filename = f"{args.model_name}_best_model.pth"
                save_mode_path = os.path.join(snapshot_path, filename)
                torch.save(model.state_dict(), save_mode_path)
                logging.info("save best model to {}".format(save_mode_path))

            model.train()

        if epoch_num >= max_epoch - 1:
            if not (epoch_num + 1) % args.eval_interval == 0:
                logging.info("*" * 20)
                logging.info(f"Running Inference after epoch {epoch_num} (Last Epoch)")
                print(f"Epoch {epoch_num}, Last Epcoh")
                mean_dice, mean_hd95 = inference(
                    model, args, test_save_path=test_save_path
                )

                if mean_dice > best_dice:
                    best_dice = mean_dice
                    best_epoch = epoch_num + 1
                    filename = f"{args.model_name}_best_model.pth"
                    save_mode_path = os.path.join(snapshot_path, filename)
                    torch.save(model.state_dict(), save_mode_path)
                    logging.info("save model to {}".format(save_mode_path))

                model.train()
            iterator.close()
            break
    # plot_result(dice_, hd95_, snapshot_path, args)
    if not final_only and getattr(args, "test_after_training", False):
        import copy
        import json
        final_path = os.path.join(snapshot_path, f"{args.model_name}_final_model.pth")
        torch.save(model.state_dict(), final_path)
        best_path = os.path.join(snapshot_path, f"{args.model_name}_best_model.pth")
        model.load_state_dict(torch.load(best_path, map_location="cpu"))
        test_args = copy.deepcopy(args)
        test_args.eval_split = "test"
        mean_dice, mean_hd95 = inference(model, test_args,
                                        test_save_path=os.path.join(snapshot_path, "test"))
        with open(os.path.join(snapshot_path, "final_test_metrics.json"), "w") as stream:
            json.dump(dict(epoch=max_epoch, iteration=iter_num, checkpoint=best_path,
                           selection_split="valid", best_valid_dice=float(best_dice),
                           best_epoch=best_epoch,
                           split="test", text_subdir=args.text_subdir,
                           mean_dice=float(mean_dice), mean_hd95=float(mean_hd95)), stream, indent=2)
    writer.close()
    return "Training Finished!"
