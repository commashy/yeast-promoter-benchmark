import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.logging_utils import append_jsonl, create_logger, to_serializable
from src.metrics import compute_benchmark_metrics

REQUIRED_COLUMNS = ["seq", "library", "target_a", "target_b", "pred_a", "pred_b"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Average sequence-model prediction files and score the ensemble."
    )
    run_group = parser.add_mutually_exclusive_group(required=True)
    run_group.add_argument(
        "--run-dirs",
        nargs="+",
        type=Path,
        help="Explicit run directories that contain run_summary.json and test_predictions.csv.",
    )
    run_group.add_argument(
        "--run-glob",
        type=str,
        help="Glob pattern, relative to the current working directory, used to discover run directories.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prediction-file", type=str, default="test_predictions.csv")
    parser.add_argument(
        "--paper-metrics-path",
        type=Path,
        default=Path("data/metadata/paper_release_metrics.json"),
    )
    return parser.parse_args()


def resolve_run_dirs(args: argparse.Namespace) -> list[Path]:
    if args.run_dirs is not None:
        run_dirs = [path.resolve() for path in args.run_dirs]
    else:
        run_dirs = sorted(Path.cwd().glob(args.run_glob))
        run_dirs = [path.resolve() for path in run_dirs if path.is_dir()]

    if not run_dirs:
        raise ValueError("No run directories were provided or matched the requested glob.")
    return run_dirs


def load_member(run_dir: Path, prediction_file: str) -> tuple[dict, pd.DataFrame]:
    run_summary_path = run_dir / "run_summary.json"
    prediction_path = run_dir / prediction_file
    if not run_summary_path.exists():
        raise FileNotFoundError(f"Missing run summary: {run_summary_path}")
    if not prediction_path.exists():
        raise FileNotFoundError(f"Missing prediction file: {prediction_path}")

    run_summary = json.loads(run_summary_path.read_text())
    predictions = pd.read_csv(prediction_path)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in predictions.columns]
    if missing_columns:
        raise ValueError(
            f"Prediction file {prediction_path} is missing required columns: {missing_columns}"
        )
    return run_summary, predictions


def assert_alignment(reference: pd.DataFrame, candidate: pd.DataFrame, candidate_name: str) -> None:
    if len(reference) != len(candidate):
        raise ValueError(
            f"Prediction row count mismatch for {candidate_name}: "
            f"expected {len(reference)}, found {len(candidate)}"
        )

    key_columns = ["seq", "library"]
    if not reference[key_columns].equals(candidate[key_columns]):
        raise ValueError(
            f"Prediction rows are not aligned for {candidate_name}. "
            "All ensemble members must share the same test set order."
        )

    reference_targets = reference[["target_a", "target_b"]].to_numpy(dtype=np.float64)
    candidate_targets = candidate[["target_a", "target_b"]].to_numpy(dtype=np.float64)
    if not np.allclose(reference_targets, candidate_targets):
        raise ValueError(
            f"Prediction targets differ for {candidate_name}. "
            "All ensemble members must share the same labels."
        )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger = create_logger(
        args.output_dir / "ensemble.log",
        logger_name=f"ensemble::{args.output_dir.resolve()}",
    )
    metrics_path = args.output_dir / "metrics.jsonl"

    run_dirs = resolve_run_dirs(args)
    logger.info("Starting prediction ensembling for %d runs.", len(run_dirs))
    logger.info("config=%s", json.dumps(to_serializable(vars(args)), sort_keys=True))

    member_summaries: list[dict] = []
    member_predictions: list[pd.DataFrame] = []
    for run_dir in run_dirs:
        run_summary, predictions = load_member(run_dir, args.prediction_file)
        member_summaries.append(
            {
                "run_dir": str(run_dir),
                "model": run_summary.get("model"),
                "library": run_summary.get("library"),
                "valid_partition": run_summary.get("valid_partition"),
                "best_selection_score": run_summary.get("best_selection_score"),
                "test_selection_score": run_summary.get("test_metrics", {}).get("selection_score"),
            }
        )
        member_predictions.append(predictions)

    reference = member_predictions[0]
    for member_summary, predictions in zip(member_summaries[1:], member_predictions[1:]):
        assert_alignment(reference, predictions, member_summary["run_dir"])

    pred_a = np.stack(
        [predictions["pred_a"].to_numpy(dtype=np.float64) for predictions in member_predictions],
        axis=0,
    )
    pred_b = np.stack(
        [predictions["pred_b"].to_numpy(dtype=np.float64) for predictions in member_predictions],
        axis=0,
    )

    ensemble_df = reference[["seq", "library", "target_a", "target_b"]].copy()
    ensemble_df["pred_a"] = pred_a.mean(axis=0)
    ensemble_df["pred_b"] = pred_b.mean(axis=0)

    ensemble_metrics = compute_benchmark_metrics(
        targets=ensemble_df[["target_a", "target_b"]].to_numpy(dtype=np.float64),
        predictions=ensemble_df[["pred_a", "pred_b"]].to_numpy(dtype=np.float64),
        libraries=ensemble_df["library"].to_numpy(),
    )
    append_jsonl(metrics_path, {"event": "ensemble_metrics", **ensemble_metrics})
    logger.info("ensemble_metrics=%s", json.dumps(to_serializable(ensemble_metrics), sort_keys=True))

    paper_metrics = None
    paper_gap = None
    if args.paper_metrics_path.exists():
        paper_metrics = json.loads(args.paper_metrics_path.read_text())
        paper_gap = {
            "selection_score": ensemble_metrics["selection_score"] - paper_metrics["selection_score"],
            "gpd_strength_r2": ensemble_metrics["gpd_strength_r2"] - paper_metrics["gpd_strength_r2"],
            "zev_uninduced_r2": ensemble_metrics["zev_uninduced_r2"] - paper_metrics["zev_uninduced_r2"],
            "zev_induced_r2": ensemble_metrics["zev_induced_r2"] - paper_metrics["zev_induced_r2"],
            "zev_activation_r2": ensemble_metrics["zev_activation_r2"] - paper_metrics["zev_activation_r2"],
        }
        append_jsonl(metrics_path, {"event": "paper_gap", **paper_gap})
        logger.info("paper_gap=%s", json.dumps(to_serializable(paper_gap), sort_keys=True))
    else:
        logger.info("paper_metrics_path_missing=%s", args.paper_metrics_path)

    output_predictions_path = args.output_dir / "ensemble_test_predictions.csv"
    ensemble_df.to_csv(output_predictions_path, index=False)

    ensemble_summary = {
        "n_members": len(member_summaries),
        "members": member_summaries,
        "ensemble_metrics": ensemble_metrics,
        "paper_release_metrics": paper_metrics,
        "paper_gap": paper_gap,
        "prediction_file": args.prediction_file,
        "output_predictions_path": str(output_predictions_path),
    }
    output_summary_path = args.output_dir / "ensemble_summary.json"
    output_summary_path.write_text(json.dumps(to_serializable(ensemble_summary), indent=2))
    logger.info("ensemble_summary=%s", json.dumps(to_serializable(ensemble_summary), sort_keys=True))
    print(json.dumps(to_serializable(ensemble_summary), indent=2))


if __name__ == "__main__":
    main()
