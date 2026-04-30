import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import TokenSequenceDataset, load_benchmark_splits
from src.logging_utils import append_jsonl, create_logger, to_serializable
from src.metrics import compute_benchmark_metrics
from src.models import build_sequence_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loss(name: str, delta: float) -> nn.Module:
    if name == "huber":
        return nn.HuberLoss(delta=delta)
    if name == "mse":
        return nn.MSELoss()
    raise ValueError(f"Unsupported loss: {name}")


class SequenceRegressionLoss(nn.Module):
    def __init__(
        self,
        name: str,
        huber_delta: float,
        objective: str = "standard",
        activation_loss_weight: float = 0.0,
        correlation_loss_weight: float = 0.0,
        correlation_warmup_epochs: int = 0,
        correlation_eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.name = name
        self.huber_delta = huber_delta
        self.objective = objective
        self.activation_loss_weight = activation_loss_weight
        self.correlation_loss_weight = correlation_loss_weight
        self.correlation_warmup_epochs = correlation_warmup_epochs
        self.correlation_eps = correlation_eps
        self.current_epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = epoch

    def _effective_correlation_weight(self) -> float:
        if self.correlation_loss_weight <= 0.0:
            return 0.0
        if self.correlation_warmup_epochs <= 0:
            return self.correlation_loss_weight
        warmup_progress = min(1.0, max(0.0, (self.current_epoch - 1) / self.correlation_warmup_epochs))
        return self.correlation_loss_weight * warmup_progress

    def _regression_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.name == "huber":
            return F.huber_loss(predictions, targets, delta=self.huber_delta, reduction="mean")
        if self.name == "mse":
            return F.mse_loss(predictions, targets, reduction="mean")
        raise ValueError(f"Unsupported loss: {self.name}")

    def _correlation_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if predictions.numel() < 2:
            return predictions.new_zeros(())
        predictions = predictions.float()
        targets = targets.float()
        pred_centered = predictions - predictions.mean()
        target_centered = targets - targets.mean()
        denominator = torch.sqrt(
            pred_centered.square().sum() * target_centered.square().sum() + self.correlation_eps
        )
        correlation = (pred_centered * target_centered).sum() / denominator
        return 1.0 - correlation.clamp(min=-1.0, max=1.0)

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        library_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if library_ids is None:
            return self._regression_loss(predictions, targets)

        gpd_mask = library_ids == 0
        zev_mask = library_ids == 1

        if self.objective == "standard":
            loss = self._regression_loss(predictions, targets)
        elif self.objective == "metric_aligned":
            task_losses = []
            if gpd_mask.any():
                task_losses.append(self._regression_loss(predictions[gpd_mask, 0], targets[gpd_mask, 0]))
            if zev_mask.any():
                task_losses.append(self._regression_loss(predictions[zev_mask, 0], targets[zev_mask, 0]))
                task_losses.append(self._regression_loss(predictions[zev_mask, 1], targets[zev_mask, 1]))

            if not task_losses:
                loss = self._regression_loss(predictions, targets)
            else:
                loss = torch.stack(task_losses).mean()
        else:
            raise ValueError(f"Unsupported objective: {self.objective}")

        if self.activation_loss_weight > 0.0 and zev_mask.any():
            predicted_activation = predictions[zev_mask, 1] - predictions[zev_mask, 0]
            target_activation = targets[zev_mask, 1] - targets[zev_mask, 0]
            activation_loss = self._regression_loss(predicted_activation, target_activation)
            loss = loss + self.activation_loss_weight * activation_loss

        effective_correlation_weight = self._effective_correlation_weight()
        if effective_correlation_weight > 0.0:
            correlation_losses = []
            if gpd_mask.sum() > 1:
                correlation_losses.append(self._correlation_loss(predictions[gpd_mask, 0], targets[gpd_mask, 0]))
            if zev_mask.sum() > 1:
                correlation_losses.append(self._correlation_loss(predictions[zev_mask, 0], targets[zev_mask, 0]))
                correlation_losses.append(self._correlation_loss(predictions[zev_mask, 1], targets[zev_mask, 1]))
                correlation_losses.append(
                    self._correlation_loss(
                        predictions[zev_mask, 1] - predictions[zev_mask, 0],
                        targets[zev_mask, 1] - targets[zev_mask, 0],
                    )
                )
            if correlation_losses:
                loss = loss + effective_correlation_weight * torch.stack(correlation_losses).mean()

        return loss


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: SequenceRegressionLoss,
    device: torch.device,
    logger=None,
    log_every: int = 0,
    disable_tqdm: bool = False,
) -> float:
    model.train()
    total_loss = 0.0
    total_items = 0

    progress = tqdm(loader, desc="train", leave=False, disable=disable_tqdm)
    for step, batch in enumerate(progress, start=1):
        input_ids, targets, library_ids = batch
        input_ids = input_ids.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        library_ids = library_ids.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        predictions = model(input_ids)
        loss = loss_fn(predictions, targets, library_ids)
        loss.backward()
        optimizer.step()

        batch_size = targets.shape[0]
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


@torch.no_grad()
def predict_dataframe(
    model: nn.Module,
    loader: DataLoader,
    dataframe,
    device: torch.device,
    split_name: str = "eval",
    disable_tqdm: bool = False,
):
    model.eval()
    predictions = []
    targets = []

    for batch in tqdm(
        loader,
        desc=split_name,
        leave=False,
        disable=disable_tqdm,
    ):
        input_ids, batch_targets = batch[:2]
        input_ids = input_ids.to(device, non_blocking=True)
        batch_predictions = model(input_ids).cpu().numpy()
        predictions.append(batch_predictions)
        targets.append(batch_targets.numpy())

    predictions = np.concatenate(predictions, axis=0)
    targets = np.concatenate(targets, axis=0)
    metrics = compute_benchmark_metrics(
        targets=targets,
        predictions=predictions,
        libraries=dataframe["library"].to_numpy(),
    )

    prediction_df = dataframe.copy()
    prediction_df["pred_a"] = predictions[:, 0]
    prediction_df["pred_b"] = predictions[:, 1]
    return metrics, prediction_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a sequence model on the yeast promoter benchmark.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model",
        choices=[
            "paper_cnn",
            "multiscale_cnn",
            "multiscale_transformer",
            "multiscale_residual_attention",
            "small_transformer",
        ],
        required=True,
    )
    parser.add_argument("--library", choices=["all", "GPD", "ZEV"], default="all")
    parser.add_argument("--valid-partition", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--loss", choices=["huber", "mse"], default="huber")
    parser.add_argument("--objective", choices=["standard", "metric_aligned"], default="standard")
    parser.add_argument("--huber-delta", type=float, default=0.15)
    parser.add_argument("--activation-loss-weight", type=float, default=0.0)
    parser.add_argument("--correlation-loss-weight", type=float, default=0.0)
    parser.add_argument("--correlation-warmup-epochs", type=int, default=0)
    parser.add_argument("--correlation-eps", type=float, default=1e-8)
    parser.add_argument("--crop-length", type=int, default=None)
    parser.add_argument("--disable-random-shift", action="store_true")
    parser.add_argument("--seed", type=int, default=2017)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--nhead", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--dim-feedforward", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--kernel-sizes", type=str, default="5,9,15,21")
    parser.add_argument("--cnn-num-blocks", type=int, default=4)
    parser.add_argument("--transformer-pool-length", type=int, default=None)
    parser.add_argument("--residual-delta-scale", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--disable-tqdm", action="store_true")
    return parser.parse_args()


def resolve_model_defaults(args: argparse.Namespace) -> None:
    if args.model == "multiscale_transformer":
        args.d_model = args.d_model if args.d_model is not None else 256
        args.nhead = args.nhead if args.nhead is not None else 8
        args.num_layers = args.num_layers if args.num_layers is not None else 6
        args.dim_feedforward = args.dim_feedforward if args.dim_feedforward is not None else 1024
        args.transformer_pool_length = (
            args.transformer_pool_length if args.transformer_pool_length is not None else 64
        )
    elif args.model == "multiscale_residual_attention":
        args.d_model = args.d_model if args.d_model is not None else 192
        args.nhead = args.nhead if args.nhead is not None else 8
        args.num_layers = args.num_layers if args.num_layers is not None else 2
        args.dim_feedforward = args.dim_feedforward if args.dim_feedforward is not None else 512
        args.transformer_pool_length = (
            args.transformer_pool_length if args.transformer_pool_length is not None else 128
        )
    elif args.model == "small_transformer":
        args.d_model = args.d_model if args.d_model is not None else 128
        args.nhead = args.nhead if args.nhead is not None else 8
        args.num_layers = args.num_layers if args.num_layers is not None else 4
        args.dim_feedforward = args.dim_feedforward if args.dim_feedforward is not None else 256


def main() -> None:
    args = parse_args()
    resolve_model_defaults(args)
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger = create_logger(
        args.output_dir / "train.log",
        logger_name=f"sequence_model::{args.output_dir.resolve()}",
    )
    metrics_path = args.output_dir / "metrics.jsonl"
    logger.info("Starting sequence model training run.")
    logger.info("config=%s", json.dumps(to_serializable(vars(args)), sort_keys=True))

    train_df, valid_df, test_df = load_benchmark_splits(
        data_dir=args.data_dir,
        valid_partition=args.valid_partition,
        library=args.library,
    )

    default_crop = 355 if args.model == "paper_cnn" else None
    crop_length = args.crop_length if args.crop_length is not None else default_crop
    random_shift = args.model == "paper_cnn" and not args.disable_random_shift
    kernel_sizes = tuple(int(value) for value in args.kernel_sizes.split(",") if value.strip())
    if not kernel_sizes:
        raise ValueError("At least one kernel size must be provided.")

    train_dataset = TokenSequenceDataset(
        train_df,
        crop_length=crop_length,
        random_shift=random_shift,
    )
    valid_dataset = TokenSequenceDataset(
        valid_df,
        crop_length=crop_length,
        random_shift=False,
    )
    test_dataset = TokenSequenceDataset(
        test_df,
        crop_length=crop_length,
        random_shift=False,
    )
    logger.info(
        "dataset_summary train_rows=%d valid_rows=%d test_rows=%d seq_len=%d crop_length=%d random_shift=%s library=%s",
        len(train_dataset),
        len(valid_dataset),
        len(test_dataset),
        train_dataset.seq_len,
        train_dataset.crop_length,
        random_shift,
        args.library,
    )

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

    seq_len = train_dataset.crop_length
    model_kwargs = {}
    if args.model == "paper_cnn":
        model_kwargs = {
            "channels": args.channels,
            "hidden_dim": args.hidden_dim,
        }
    elif args.model == "multiscale_cnn":
        model_kwargs = {
            "channels": args.channels,
            "hidden_dim": args.hidden_dim,
            "kernel_sizes": kernel_sizes,
            "num_blocks": args.cnn_num_blocks,
            "dropout": args.dropout,
        }
    elif args.model == "multiscale_transformer":
        model_kwargs = {
            "channels": args.channels,
            "d_model": args.d_model,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
            "dim_feedforward": args.dim_feedforward,
            "hidden_dim": args.hidden_dim,
            "kernel_sizes": kernel_sizes,
            "num_blocks": args.cnn_num_blocks,
            "transformer_pool_length": args.transformer_pool_length,
            "dropout": args.dropout,
        }
    elif args.model == "multiscale_residual_attention":
        model_kwargs = {
            "channels": args.channels,
            "d_model": args.d_model,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
            "dim_feedforward": args.dim_feedforward,
            "hidden_dim": args.hidden_dim,
            "kernel_sizes": kernel_sizes,
            "num_blocks": args.cnn_num_blocks,
            "transformer_pool_length": args.transformer_pool_length,
            "dropout": args.dropout,
            "residual_delta_scale": args.residual_delta_scale,
        }
    elif args.model == "small_transformer":
        model_kwargs = {
            "d_model": args.d_model,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
            "dim_feedforward": args.dim_feedforward,
            "dropout": args.dropout,
        }

    model = build_sequence_model(args.model, seq_len=seq_len, **model_kwargs)
    device = torch.device(args.device)
    model = model.to(device)
    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    logger.info(
        "device=%s model=%s num_parameters=%d trainable_parameters=%d",
        device,
        args.model,
        num_parameters,
        trainable_parameters,
    )

    if args.lr is None:
        args.lr = 1e-5 if args.model == "paper_cnn" else 3e-4

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = SequenceRegressionLoss(
        name=args.loss,
        huber_delta=args.huber_delta,
        objective=args.objective,
        activation_loss_weight=args.activation_loss_weight,
        correlation_loss_weight=args.correlation_loss_weight,
        correlation_warmup_epochs=args.correlation_warmup_epochs,
        correlation_eps=args.correlation_eps,
    )

    best_score = -np.inf
    best_epoch = -1
    best_state = None
    history = []
    no_improvement_epochs = 0

    for epoch in range(1, args.max_epochs + 1):
        logger.info("epoch_start=%d", epoch)
        loss_fn.set_epoch(epoch)
        epoch_start = time.time()
        train_loss = run_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            device,
            logger=logger,
            log_every=args.log_every,
            disable_tqdm=args.disable_tqdm,
        )
        valid_metrics, _ = predict_dataframe(
            model,
            valid_loader,
            valid_df,
            device,
            split_name="valid",
            disable_tqdm=args.disable_tqdm,
        )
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
        raise RuntimeError("Training finished without producing a checkpoint.")

    torch.save(best_state, args.output_dir / "best_model.pt")
    with (args.output_dir / "train_history.json").open("w") as output_file:
        json.dump(history, output_file, indent=2)

    model.load_state_dict(best_state["model"])
    valid_metrics, valid_predictions = predict_dataframe(
        model,
        valid_loader,
        valid_df,
        device,
        split_name="valid-final",
        disable_tqdm=args.disable_tqdm,
    )
    test_metrics, test_predictions = predict_dataframe(
        model,
        test_loader,
        test_df,
        device,
        split_name="test",
        disable_tqdm=args.disable_tqdm,
    )

    run_summary = {
        "model": args.model,
        "library": args.library,
        "valid_partition": args.valid_partition,
        "best_epoch": best_epoch,
        "best_selection_score": best_score,
        "config": to_serializable(vars(args)),
        "valid_metrics": valid_metrics,
        "test_metrics": test_metrics,
    }

    valid_predictions.to_csv(args.output_dir / "valid_predictions.csv", index=False)
    test_predictions.to_csv(args.output_dir / "test_predictions.csv", index=False)
    with (args.output_dir / "run_summary.json").open("w") as output_file:
        json.dump(to_serializable(run_summary), output_file, indent=2)

    append_jsonl(metrics_path, {"event": "run_summary", **run_summary})
    logger.info("run_summary=%s", json.dumps(to_serializable(run_summary), sort_keys=True))
    print(json.dumps(to_serializable(run_summary), indent=2))


if __name__ == "__main__":
    main()
