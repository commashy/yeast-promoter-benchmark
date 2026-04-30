import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import MemmapEmbeddingDataset, load_benchmark_splits
from src.logging_utils import append_jsonl, create_logger, to_serializable
from src.metrics import compute_benchmark_metrics
from src.models import EmbeddingMLP


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def embedding_path(embedding_dir: Path, valid_partition: int, library: str, subset: str) -> Path:
    return embedding_dir / f"gena_yeast_vp{valid_partition}_{library}_{subset}.npy"


def load_embeddings(embedding_dir: Path, valid_partition: int, library: str, subset: str) -> np.ndarray:
    path = embedding_path(embedding_dir, valid_partition, library, subset)
    if not path.exists():
        raise FileNotFoundError(f"Embedding file not found: {path}")
    return np.load(path, mmap_mode="r")


def inverse_scale(predictions: np.ndarray, target_mean: np.ndarray, target_std: np.ndarray) -> np.ndarray:
    return predictions * target_std + target_mean


def scale_targets(targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target_mean = targets.mean(axis=0)
    target_std = targets.std(axis=0)
    target_std[target_std < 1e-6] = 1.0
    return (targets - target_mean) / target_std, target_mean, target_std


@torch.no_grad()
def predict_mlp(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    split_name: str = "eval",
    disable_tqdm: bool = False,
) -> np.ndarray:
    model.eval()
    predictions = []
    for batch_embeddings, _ in tqdm(
        loader,
        desc=split_name,
        leave=False,
        disable=disable_tqdm,
    ):
        batch_embeddings = batch_embeddings.to(device, non_blocking=True)
        predictions.append(model(batch_embeddings).cpu().numpy())
    return np.concatenate(predictions, axis=0)


def run_mlp_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    logger=None,
    log_every: int = 0,
    disable_tqdm: bool = False,
) -> float:
    model.train()
    total_loss = 0.0
    total_items = 0
    progress = tqdm(loader, desc="train", leave=False, disable=disable_tqdm)
    for step, (batch_embeddings, batch_targets) in enumerate(progress, start=1):
        batch_embeddings = batch_embeddings.to(device, non_blocking=True)
        batch_targets = batch_targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        predictions = model(batch_embeddings)
        loss = loss_fn(predictions, batch_targets)
        loss.backward()
        optimizer.step()

        batch_size = batch_targets.shape[0]
        total_loss += loss.item() * batch_size
        total_items += batch_size
        avg_loss = total_loss / max(total_items, 1)
        progress.set_postfix(loss=f"{loss.item():.4f}", avg=f"{avg_loss:.4f}")
        if logger is not None and log_every > 0 and (
            step == 1 or step % log_every == 0 or step == len(loader)
        ):
            logger.info(
                "train_step=%d/%d batch_loss=%.6f running_avg_loss=%.6f",
                step,
                len(loader),
                loss.item(),
                avg_loss,
            )
    return total_loss / max(total_items, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a regression head on GENA-LM yeast embeddings.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=["ridge", "mlp"], required=True)
    parser.add_argument("--library", choices=["all", "GPD", "ZEV"], default="all")
    parser.add_argument("--valid-partition", type=int, default=0)
    parser.add_argument("--alpha-grid", type=str, default="0.01,0.1,1.0,10.0")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", choices=["huber", "mse"], default="huber")
    parser.add_argument("--huber-delta", type=float, default=0.15)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--bottleneck-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2017)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--disable-tqdm", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger = create_logger(
        args.output_dir / "train.log",
        logger_name=f"embedding_model::{args.output_dir.resolve()}",
    )
    metrics_path = args.output_dir / "metrics.jsonl"
    logger.info("Starting embedding model run.")
    logger.info("config=%s", json.dumps(to_serializable(vars(args)), sort_keys=True))

    train_df, valid_df, test_df = load_benchmark_splits(
        data_dir=args.data_dir,
        valid_partition=args.valid_partition,
        library=args.library,
    )
    train_embeddings = load_embeddings(args.embedding_dir, args.valid_partition, args.library, "train")
    valid_embeddings = load_embeddings(args.embedding_dir, args.valid_partition, args.library, "valid")
    test_embeddings = load_embeddings(args.embedding_dir, args.valid_partition, args.library, "test")
    logger.info(
        "dataset_summary train_rows=%d valid_rows=%d test_rows=%d embedding_dim=%d library=%s",
        len(train_df),
        len(valid_df),
        len(test_df),
        train_embeddings.shape[1],
        args.library,
    )

    train_targets = train_df[["target_a", "target_b"]].to_numpy(dtype=np.float32)
    valid_targets = valid_df[["target_a", "target_b"]].to_numpy(dtype=np.float32)
    test_targets = test_df[["target_a", "target_b"]].to_numpy(dtype=np.float32)

    train_targets_scaled, target_mean, target_std = scale_targets(train_targets)
    valid_targets_scaled = (valid_targets - target_mean) / target_std
    test_targets_scaled = (test_targets - target_mean) / target_std

    if args.model == "ridge":
        alpha_grid = [float(value) for value in args.alpha_grid.split(",") if value]
        best_alpha = None
        best_score = -np.inf
        best_model = None

        train_matrix = np.asarray(train_embeddings, dtype=np.float32)
        valid_matrix = np.asarray(valid_embeddings, dtype=np.float32)
        logger.info("ridge_search_start alpha_grid=%s", alpha_grid)

        for alpha in alpha_grid:
            model = Ridge(alpha=alpha)
            model.fit(train_matrix, train_targets_scaled)
            valid_predictions = inverse_scale(
                model.predict(valid_matrix),
                target_mean=target_mean,
                target_std=target_std,
            )
            valid_metrics = compute_benchmark_metrics(
                targets=valid_targets,
                predictions=valid_predictions,
                libraries=valid_df["library"].to_numpy(),
            )
            alpha_record = {
                "event": "ridge_alpha_eval",
                "alpha": alpha,
                "valid_metrics": valid_metrics,
            }
            append_jsonl(metrics_path, alpha_record)
            logger.info("ridge_alpha_metrics=%s", json.dumps(to_serializable(alpha_record), sort_keys=True))
            if valid_metrics["selection_score"] is not None and valid_metrics["selection_score"] > best_score:
                best_score = valid_metrics["selection_score"]
                best_alpha = alpha
                best_model = model
                logger.info("ridge_new_best alpha=%.6f selection_score=%.6f", alpha, best_score)

        if best_model is None:
            raise RuntimeError("Ridge tuning did not produce a model.")

        test_predictions = inverse_scale(
            best_model.predict(np.asarray(test_embeddings, dtype=np.float32)),
            target_mean=target_mean,
            target_std=target_std,
        )
        valid_predictions = inverse_scale(
            best_model.predict(valid_matrix),
            target_mean=target_mean,
            target_std=target_std,
        )

        valid_metrics = compute_benchmark_metrics(valid_targets, valid_predictions, valid_df["library"].to_numpy())
        test_metrics = compute_benchmark_metrics(test_targets, test_predictions, test_df["library"].to_numpy())

        run_summary = {
            "model": "ridge",
            "library": args.library,
            "valid_partition": args.valid_partition,
            "best_alpha": best_alpha,
            "config": to_serializable(vars(args)),
            "valid_metrics": valid_metrics,
            "test_metrics": test_metrics,
        }

    else:
        device = torch.device(args.device)
        model = EmbeddingMLP(
            input_dim=train_embeddings.shape[1],
            hidden_dim=args.hidden_dim,
            bottleneck_dim=args.bottleneck_dim,
            dropout=args.dropout,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        loss_fn = nn.HuberLoss(delta=args.huber_delta) if args.loss == "huber" else nn.MSELoss()

        train_dataset = MemmapEmbeddingDataset(train_embeddings, train_targets_scaled)
        valid_dataset = MemmapEmbeddingDataset(valid_embeddings, valid_targets_scaled)
        test_dataset = MemmapEmbeddingDataset(test_embeddings, test_targets_scaled)

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        best_score = -np.inf
        best_epoch = -1
        best_state = None
        history = []
        no_improvement_epochs = 0

        for epoch in range(1, args.max_epochs + 1):
            logger.info("epoch_start=%d", epoch)
            epoch_start = time.time()
            train_loss = run_mlp_epoch(
                model,
                train_loader,
                optimizer,
                loss_fn,
                device,
                logger=logger,
                log_every=args.log_every,
                disable_tqdm=args.disable_tqdm,
            )
            valid_predictions_scaled = predict_mlp(
                model,
                valid_loader,
                device,
                split_name="valid",
                disable_tqdm=args.disable_tqdm,
            )
            valid_predictions = inverse_scale(valid_predictions_scaled, target_mean, target_std)
            valid_metrics = compute_benchmark_metrics(valid_targets, valid_predictions, valid_df["library"].to_numpy())
            selection_score = valid_metrics["selection_score"] if valid_metrics["selection_score"] is not None else -np.inf

            record = {
                "epoch": epoch,
                "epoch_seconds": time.time() - epoch_start,
                "train_loss": train_loss,
                **valid_metrics,
            }
            history.append(record)
            append_jsonl(metrics_path, {"event": "epoch_end", **record})
            logger.info("epoch_metrics=%s", json.dumps(to_serializable(record), sort_keys=True))

            if selection_score > best_score:
                best_score = selection_score
                best_epoch = epoch
                best_state = {
                    "model": copy.deepcopy(model.state_dict()),
                    "optimizer": copy.deepcopy(optimizer.state_dict()),
                    "epoch": epoch,
                }
                no_improvement_epochs = 0
                logger.info("new_best epoch=%d selection_score=%.6f", epoch, best_score)
                append_jsonl(
                    metrics_path,
                    {"event": "new_best", "epoch": epoch, "selection_score": best_score},
                )
            else:
                no_improvement_epochs += 1
                logger.info(
                    "no_improvement epoch=%d patience_progress=%d/%d current_selection_score=%.6f best_selection_score=%.6f",
                    epoch,
                    no_improvement_epochs,
                    args.patience,
                    selection_score,
                    best_score,
                )

            if no_improvement_epochs >= args.patience:
                logger.info("early_stopping epoch=%d", epoch)
                break

        if best_state is None:
            raise RuntimeError("MLP tuning did not produce a model.")

        torch.save(best_state, args.output_dir / "best_model.pt")
        with (args.output_dir / "train_history.json").open("w") as output_file:
            json.dump(history, output_file, indent=2)

        model.load_state_dict(best_state["model"])
        valid_predictions = inverse_scale(
            predict_mlp(
                model,
                valid_loader,
                device,
                split_name="valid-final",
                disable_tqdm=args.disable_tqdm,
            ),
            target_mean,
            target_std,
        )
        test_predictions = inverse_scale(
            predict_mlp(
                model,
                test_loader,
                device,
                split_name="test",
                disable_tqdm=args.disable_tqdm,
            ),
            target_mean,
            target_std,
        )

        valid_metrics = compute_benchmark_metrics(valid_targets, valid_predictions, valid_df["library"].to_numpy())
        test_metrics = compute_benchmark_metrics(test_targets, test_predictions, test_df["library"].to_numpy())

        run_summary = {
            "model": "mlp",
            "library": args.library,
            "valid_partition": args.valid_partition,
            "best_epoch": best_epoch,
            "best_selection_score": best_score,
            "config": to_serializable(vars(args)),
            "valid_metrics": valid_metrics,
            "test_metrics": test_metrics,
        }

    valid_output = valid_df.copy()
    valid_output["pred_a"] = valid_predictions[:, 0]
    valid_output["pred_b"] = valid_predictions[:, 1]
    test_output = test_df.copy()
    test_output["pred_a"] = test_predictions[:, 0]
    test_output["pred_b"] = test_predictions[:, 1]

    valid_output.to_csv(args.output_dir / "valid_predictions.csv", index=False)
    test_output.to_csv(args.output_dir / "test_predictions.csv", index=False)
    with (args.output_dir / "run_summary.json").open("w") as output_file:
        json.dump(to_serializable(run_summary), output_file, indent=2)

    append_jsonl(metrics_path, {"event": "run_summary", **run_summary})
    logger.info("run_summary=%s", json.dumps(to_serializable(run_summary), sort_keys=True))
    print(json.dumps(to_serializable(run_summary), indent=2))


if __name__ == "__main__":
    main()
