"""Shared start-up helpers for the training and inference entry points.

These helpers only move code that used to be duplicated in ``train.py``,
``test.py`` and ``test_new.py``. The seeding order and model construction are
kept exactly as before so that existing experiments remain reproducible.
"""
import argparse
import random

import numpy as np

import config

DEFAULT_CONFIG = "configs/ftp_net.yaml"

# Number of classes per supported dataset (background included).
DATASET_NUM_CLASSES = {"spider": 20}


def parse_config(description=None, add_arguments=None, argv=None):
    """Parse ``--config`` (and optional ``--opts``) into a ``CfgNode``.

    ``add_arguments(parser)`` may register script-specific flags; their values
    are returned alongside the config so callers can copy what they need.
    ``--opts KEY VALUE [KEY VALUE ...]`` overrides existing top-level YAML keys,
    e.g. ``--opts root_path /data/spider output_dir ./runs/exp1``.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=str, help="YAML config file")
    parser.add_argument(
        "--opts",
        default=None,
        nargs=argparse.REMAINDER,
        help="override existing config keys: KEY VALUE [KEY VALUE ...]",
    )
    if add_arguments is not None:
        add_arguments(parser)
    cli = parser.parse_args(argv)
    cfg = config.load_cfg_from_cfg_file(cli.config)
    if cli.opts:
        cfg = config.merge_cfg_from_list(cfg, cli.opts)
    return cfg, cli


def configure_cudnn(deterministic):
    import torch.backends.cudnn as cudnn

    if not deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True


def seed_everything(seed):
    """Seed Python, NumPy and PyTorch (CPU + current CUDA device)."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def resolve_num_classes(cfg):
    if cfg.dataset not in DATASET_NUM_CLASSES:
        raise ValueError(
            f"Unsupported dataset '{cfg.dataset}'. Supported: {sorted(DATASET_NUM_CLASSES)}"
        )
    return DATASET_NUM_CLASSES[cfg.dataset]


def build_model(cfg):
    """Build the two-branch CPS network on CUDA, as all entry points did before."""
    import torch

    from model.model_ftp import CPS

    txt_emb = torch.load(cfg.text_emb_path).cuda()
    return CPS(
        in_chans=cfg.in_chans,
        num_classes=cfg.num_classes,
        bert_type=cfg.bert_type,
        txt_emb=txt_emb,
        text_length=cfg.text_length,
        vision_type=cfg.vision_type,
        text_fusion=getattr(cfg, "text_fusion", "legacy"),
        freeze_text_eval=bool(getattr(cfg, "freeze_text_eval", False)),
        hires_head=bool(getattr(cfg, "hires_head", False)),
    ).cuda()
