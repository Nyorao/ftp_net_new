"""Train FTP-Net (two-branch CPS) on the SPIDER 2D slice dataset.

Usage (from the project root):
    CUDA_VISIBLE_DEVICES=0 python train.py --config configs/ftp_net.yaml
    CUDA_VISIBLE_DEVICES=0 python train.py --config configs/ftp_net.yaml --opts output_dir ./runs/exp1
"""
import os

import torch

from trainer import trainer_spider
from utils.runtime import (
    build_model,
    configure_cudnn,
    parse_config,
    resolve_num_classes,
    seed_everything,
)


def main():
    args, _ = parse_config(description=__doc__.splitlines()[0])
    print(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print()

    configure_cudnn(args.deterministic)
    seed_everything(args.seed)

    args.num_classes = resolve_num_classes(args)
    os.makedirs(args.output_dir, exist_ok=True)

    net = build_model(args)

    trainers = {
        "spider": trainer_spider,
    }
    trainers[args.dataset](args, net, args.output_dir)


if __name__ == "__main__":
    main()
