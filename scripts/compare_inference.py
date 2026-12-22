"""Compare inference options on ONE existing checkpoint, without retraining.

The network runs once per slice; every combination of eval_upsample,
eval_ensemble and eval_postprocess is then scored in 3D with the same functions
as test.py. ``label_grid`` is taken from the config (it must describe how the
checkpoint was trained).

Usage (from the project root):
    CUDA_VISIBLE_DEVICES=0 python scripts/compare_inference.py --config configs/ftp_net.yaml
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.inference_ops import (InferenceOptions, checkpoint_path, eval_loader, network_probabilities,
                                 predict_native, save_prediction)
from utils.png2mha_evaluate_order import evaluator_from_config
from utils.runtime import build_model, configure_cudnn, parse_config, resolve_num_classes, seed_everything

CANDIDATES = {
    "legacy": dict(upsample="legacy", ensemble=0.0),
    "logits": dict(upsample="logits", ensemble=0.0),
    "logits+ens0.3": dict(upsample="logits", ensemble=0.3),
    "logits+ens0.5": dict(upsample="logits", ensemble=0.5),
}
METRICS = ("dice", "hd95", "jaccard", "asd")


def compare(args, net, split):
    """Return {name: 3D report} for every candidate, with and without post-processing."""
    evaluator = evaluator_from_config(args, split)
    evaluator.prepare(sorted(os.listdir(os.path.join(args.root_path, split, "image"))))
    label_grid = InferenceOptions.from_config(args).label_grid
    candidates = {name: InferenceOptions(label_grid=label_grid, **kw) for name, kw in CANDIDATES.items()}
    reports = {}
    with tempfile.TemporaryDirectory() as root:
        for name in candidates:
            os.makedirs(os.path.join(root, name))
        for batch in eval_loader(args, split):
            prob1, prob2 = network_probabilities(net, batch["image"].cuda(), batch["lf"].cuda(),
                                                 batch["hf"].cuda(), batch["text"], with_branch2=True)
            for name, options in candidates.items():
                prediction = predict_native(prob1, prob2, batch["label"].shape[-2:], options)
                save_prediction(prediction, os.path.join(root, name), batch["file_name"][0])
        for name in candidates:
            for postprocess in (False, True):
                evaluator.postprocess = postprocess
                report = evaluator.evaluate(os.path.join(root, name), verbose=False, log=lambda _: None)
                del report["prediction_dir"]  # temporary
                reports[name + ("+post" if postprocess else "")] = report
    return reports


def format_table(reports):
    lines = [f"{'combination':<20}" + "".join(f"{m:>10}" for m in METRICS) + f"{'d_dice':>10}"]
    rows = {name: [float("nan") if report["mean"][m] is None else report["mean"][m] for m in METRICS]
            for name, report in reports.items()}
    base = rows["legacy"][0]
    for name, values in rows.items():
        lines.append(f"{name:<20}" + "".join(f"{v:>10.4f}" for v in values) + f"{values[0] - base:>+10.4f}")
    return "\n".join(lines)


def main():
    def add_arguments(parser):
        parser.add_argument("--split", choices=("valid", "test"), default="valid")
        parser.add_argument("--checkpoint", help="default: the checkpoint test.py would load")
        parser.add_argument("--output", help="JSON path; default OUTPUT_DIR/compare_inference_<split>.json")

    args, cli = parse_config(description=__doc__.splitlines()[0], add_arguments=add_arguments)
    if cli.split == "test":
        print("WARNING: choosing inference options on the test split biases the reported test result. "
              "Choose them with --split valid, then run test.py once.", file=sys.stderr)
    configure_cudnn(args.deterministic)
    seed_everything(args.seed)
    args.num_classes = resolve_num_classes(args)
    args.is_pretrain = True
    checkpoint = cli.checkpoint or checkpoint_path(args)
    net = build_model(args)
    print(net.load_state_dict(torch.load(checkpoint)))

    reports = compare(args, net, cli.split)
    print(f"split={cli.split}, checkpoint={checkpoint}, label_grid={InferenceOptions.from_config(args).label_grid}")
    print(format_table(reports))
    output = cli.output or os.path.join(args.output_dir, f"compare_inference_{cli.split}.json")
    with open(output, "w") as stream:
        json.dump({"split": cli.split, "checkpoint": checkpoint,
                   "label_grid": InferenceOptions.from_config(args).label_grid,
                   "combinations": reports}, stream, indent=2)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
