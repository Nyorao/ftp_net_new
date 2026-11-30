"""Command-line entry point for the side-by-side 3D evaluator."""

from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import evaluate_all, reconstruct_all


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reconstruct 2D *_pred.png slices and evaluate 3D MHA volumes"
    )
    parser.add_argument("--prediction-dir", type=Path)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-classes", type=int, default=20)
    parser.add_argument(
        "--overwrite", action="store_true", help="replace existing reconstructed MHA files"
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="skip reconstruction and evaluate MHA files already in output-dir/mha",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    mha_dir = args.output_dir / "mha"
    if not args.evaluate_only:
        if args.prediction_dir is None:
            raise SystemExit("--prediction-dir is required unless --evaluate-only is used")
        reconstructed_cases = reconstruct_all(
            args.prediction_dir,
            args.reference_dir,
            mha_dir,
            overwrite=args.overwrite,
        )
        print(f"Reconstructed {reconstructed_cases} cases into {mha_dir}")

    results = evaluate_all(
        mha_dir,
        args.reference_dir,
        num_classes=args.num_classes,
    )
    print(_format_results(results))


def _format_metric(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.6f}"


def _format_results(results: dict[str, object]) -> str:
    classes = results["classes"]
    mean = results["mean"]
    assert isinstance(classes, list)
    assert isinstance(mean, dict)

    lines = [
        "",
        f"Per-class 3D metrics ({results['case_count']} cases, background excluded)",
        f"{'Class':>5}  {'Dice':>10}  {'HD95':>10}  {'Jaccard':>10}  {'ASD':>10}",
        "-" * 63,
    ]
    for summary in classes:
        assert isinstance(summary, dict)
        lines.append(
            f"{summary['class_id']:>5}  "
            f"{_format_metric(summary['dice']):>10}  "
            f"{_format_metric(summary['hd95']):>10}  "
            f"{_format_metric(summary['jaccard']):>10}  "
            f"{_format_metric(summary['asd']):>10}"
        )

    lines.extend(
        [
            "-" * 63,
            f"MeanDice:    {_format_metric(mean['dice'])}",
            f"MeanHD95:    {_format_metric(mean['hd95'])}",
            f"MeanJaccard: {_format_metric(mean['jaccard'])}",
            f"MeanASD:     {_format_metric(mean['asd'])}",
            "HD95/ASD use physical MHA spacing; undefined distances are excluded from means.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
