import math
from typing import Dict, Iterable, Optional

import numpy as np


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    if y_true.size < 2:
        return None
    y_true = y_true.astype(np.float64, copy=False)
    y_pred = y_pred.astype(np.float64, copy=False)
    mean = y_true.mean()
    ss_tot = np.square(y_true - mean).sum()
    if ss_tot <= 0:
        return None
    ss_res = np.square(y_true - y_pred).sum()
    return float(1.0 - (ss_res / ss_tot))


def compute_benchmark_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
    libraries: Iterable[str],
) -> Dict[str, Optional[float]]:
    libraries = np.asarray(list(libraries))
    targets = np.asarray(targets)
    predictions = np.asarray(predictions)

    metrics: Dict[str, Optional[float]] = {
        "n_rows": int(len(libraries)),
        "selection_score": None,
        "gpd_strength_r2": None,
        "zev_uninduced_r2": None,
        "zev_induced_r2": None,
        "zev_activation_r2": None,
        "gpd_n": int((libraries == "GPD").sum()),
        "zev_n": int((libraries == "ZEV").sum()),
    }

    gpd_mask = libraries == "GPD"
    if gpd_mask.any():
        metrics["gpd_strength_r2"] = _r2_score(
            targets[gpd_mask, 0],
            predictions[gpd_mask, 0],
        )

    zev_mask = libraries == "ZEV"
    if zev_mask.any():
        metrics["zev_uninduced_r2"] = _r2_score(
            targets[zev_mask, 0],
            predictions[zev_mask, 0],
        )
        metrics["zev_induced_r2"] = _r2_score(
            targets[zev_mask, 1],
            predictions[zev_mask, 1],
        )
        metrics["zev_activation_r2"] = _r2_score(
            targets[zev_mask, 1] - targets[zev_mask, 0],
            predictions[zev_mask, 1] - predictions[zev_mask, 0],
        )

    scores = [
        metrics["gpd_strength_r2"],
        metrics["zev_uninduced_r2"],
        metrics["zev_induced_r2"],
        metrics["zev_activation_r2"],
    ]
    scores = [score for score in scores if score is not None and not math.isnan(score)]
    if scores:
        metrics["selection_score"] = float(np.mean(scores))

    return metrics
