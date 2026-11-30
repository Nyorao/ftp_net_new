import os
import argparse
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import config
from trainer import trainer_spider
from model.model_ftp import CPS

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
    # Respect an explicitly selected physical GPU (e.g. CUDA_VISIBLE_DEVICES=0).
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')
    args = get_parser()
    print(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print()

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
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    txt_emb = torch.load(args.text_emb_path).cuda()
    net = CPS(in_chans=args.in_chans, num_classes=args.num_classes, bert_type=args.bert_type,
              txt_emb=txt_emb, text_length=args.text_length, vision_type=args.vision_type).cuda()

    trainer = {
        "spider": trainer_spider,
    }
    trainer[dataset_name](args, net, args.output_dir)
