from __future__ import annotations

from dataclasses import replace
from typing import Any
import numpy as np

from .config import SegmentationConfig

try:
    from skimage.filters import threshold_otsu
except Exception:  # pragma: no cover - optional dependency
    threshold_otsu = None

try:
    from scipy import ndimage as ndi
except Exception:  # pragma: no cover - optional dependency
    ndi = None


def scale_to_unit_interval(arr: np.ndarray, mode: str = "auto") -> np.ndarray:
    """Scale or normalize numeric data before thresholding/segmentation.

    Modes that return data in [0, 1]:
      - auto, uint8, tanh, unit, minmax

    Modes that return standardized data, not clipped to [0, 1]:
      - zscore, standardize, normalize: dataset/global z-score
      - sample_zscore, sample_standardize, sample_normalize: per-sample z-score

    For z-score modes, a binary threshold of 0.0 means thresholding at the
    dataset/sample mean after standardization.
    """
    v = np.asarray(arr)
    if mode == "none":
        return v
    mode = str(mode).lower().replace("-", "_")
    v = v.astype(np.float32, copy=False)
    if v.size == 0:
        return v

    if mode in {"zscore", "standardize", "standardise", "normalize", "normalise"}:
        mean = float(np.nanmean(v))
        std = float(np.nanstd(v))
        if std > 0.0:
            return (v - mean) / std
        return np.zeros_like(v, dtype=np.float32)

    if mode in {"sample_zscore", "sample_standardize", "sample_standardise", "sample_normalize", "sample_normalise"}:
        if v.ndim < 2:
            mean = float(np.nanmean(v))
            std = float(np.nanstd(v))
            return (v - mean) / std if std > 0.0 else np.zeros_like(v, dtype=np.float32)
        axes = tuple(range(1, v.ndim))
        mean = np.nanmean(v, axis=axes, keepdims=True)
        std = np.nanstd(v, axis=axes, keepdims=True)
        std = np.where(std > 0.0, std, 1.0)
        return (v - mean) / std

    if mode == "minmax":
        vmin = float(np.nanmin(v))
        vmax = float(np.nanmax(v))
        if vmax > vmin:
            v = (v - vmin) / (vmax - vmin)
        else:
            v = np.zeros_like(v, dtype=np.float32)
    elif mode == "uint8" or (mode == "auto" and float(np.nanmax(v)) > 1.5):
        v = v / 255.0
    elif mode == "tanh" or (mode == "auto" and float(np.nanmin(v)) < 0.0):
        v = 0.5 * (v + 1.0)
    elif mode in ("auto", "unit"):
        pass
    else:
        raise ValueError(f"Unknown scale mode: {mode}")
    return np.clip(v, 0.0, 1.0)


def apply_filters(arr: np.ndarray, filters: list[dict[str, Any]]) -> np.ndarray:
    out = np.asarray(arr)
    for f in filters or []:
        name = f.get("name") or f.get("type")
        if not name:
            raise ValueError(f"Filter missing name/type: {f}")
        times = int(f.get("times", 1))
        params = {k: v for k, v in f.items() if k not in {"name", "type", "times"}}
        for _ in range(times):
            out = _apply_filter_once(out, name, params)
    return out


def _apply_filter_once(arr: np.ndarray, name: str, params: dict[str, Any]) -> np.ndarray:
    if ndi is None:
        raise ImportError("scipy is required for filters")
    name = name.lower().replace("-", "_")
    size = params.get("size", 3)
    sigma = params.get("sigma", 1.0)

    if name in {"mean", "uniform", "box"}:
        return ndi.uniform_filter(arr, size=size)
    if name == "median":
        return ndi.median_filter(arr, size=size)
    if name == "gaussian":
        return ndi.gaussian_filter(arr, sigma=sigma)
    if name in {"erosion", "binary_erosion"}:
        return ndi.binary_erosion(arr.astype(bool), iterations=int(params.get("iterations", 1))).astype(arr.dtype)
    if name in {"dilation", "binary_dilation"}:
        return ndi.binary_dilation(arr.astype(bool), iterations=int(params.get("iterations", 1))).astype(arr.dtype)
    if name in {"opening", "binary_opening"}:
        return ndi.binary_opening(arr.astype(bool), iterations=int(params.get("iterations", 1))).astype(arr.dtype)
    if name in {"closing", "binary_closing"}:
        return ndi.binary_closing(arr.astype(bool), iterations=int(params.get("iterations", 1))).astype(arr.dtype)
    raise ValueError(f"Unknown filter: {name}")


def prepare_phase_edges(num_phases: int, checkpoints: list[float] | None) -> np.ndarray:
    if checkpoints is not None:
        edges = np.asarray(checkpoints, dtype=np.float32)
        if edges.ndim != 1 or edges.size < 2:
            raise ValueError("checkpoints must be a 1D list with at least two values")
        edges = np.unique(np.clip(edges, 0.0, 1.0))
        edges.sort()
        if edges[0] > 0.0:
            edges = np.r_[0.0, edges]
        if edges[-1] < 1.0:
            edges = np.r_[edges, 1.0]
    else:
        if int(num_phases) < 2:
            raise ValueError("num_phases must be >= 2 for multiphase segmentation")
        edges = np.linspace(0.0, 1.0, int(num_phases) + 1, dtype=np.float32)
    if np.any(np.diff(edges) <= 0):
        raise ValueError(f"Phase checkpoints must be strictly increasing: {edges}")
    return edges


def segment_binary(arr: np.ndarray, cfg: SegmentationConfig) -> np.ndarray:
    v = scale_to_unit_interval(arr, cfg.scale_mode)
    if cfg.use_otsu:
        if threshold_otsu is None:
            raise ImportError("scikit-image is required for Otsu thresholding")
        thr = float(threshold_otsu(v.ravel()))
    else:
        thr = float(cfg.threshold)
    pore = v <= thr if cfg.pores_are_dark else v > thr
    labels = np.where(pore, int(cfg.pore_label), 1 - int(cfg.pore_label)).astype(np.int16)
    return labels


def segment_multiphase(arr: np.ndarray, cfg: SegmentationConfig) -> np.ndarray:
    v = scale_to_unit_interval(arr, cfg.scale_mode)
    edges = prepare_phase_edges(cfg.num_phases, cfg.checkpoints)
    n_phases = len(edges) - 1
    labels = np.digitize(v, edges[1:-1], right=False)
    return np.clip(labels, 0, n_phases - 1).astype(np.int16)


def labels_from_channels(arr: np.ndarray, cfg: SegmentationConfig) -> np.ndarray:
    """Convert C-channel data to integer labels.

    Expected layout is (N,C,H,W) or (N,C,H,W,D). The main use case is a
    truncated one-hot encoding of K phases by K-1 channels, where all-zero
    channel vectors encode the implicit last phase.
    """
    a = scale_to_unit_interval(arr, cfg.scale_mode)
    if a.ndim not in (4, 5):
        raise ValueError(f"Channeled data must be (N,C,H,W) or (N,C,H,W,D); got {a.shape}")
    c = a.shape[1]
    implicit = cfg.implicit_phase_label if cfg.implicit_phase_label is not None else c

    if cfg.channel_strategy == "argmax":
        return np.argmax(a, axis=1).astype(np.int16)
    if cfg.channel_strategy == "threshold":
        active = a > cfg.channel_threshold
        # first active channel wins; no active channel -> implicit label
        labels = np.full(a.shape[:1] + a.shape[2:], int(implicit), dtype=np.int16)
        for ch in range(c - 1, -1, -1):
            labels[active[:, ch]] = ch
        return labels
    if cfg.channel_strategy == "truncated_one_hot":
        active = a > cfg.channel_threshold
        labels = np.full(a.shape[:1] + a.shape[2:], int(implicit), dtype=np.int16)
        any_active = active.any(axis=1)
        labels[any_active] = np.argmax(a, axis=1)[any_active]
        return labels
    raise ValueError(f"Unknown channel strategy: {cfg.channel_strategy}")


def segment(arr: np.ndarray, cfg: SegmentationConfig, has_channels: bool = False) -> np.ndarray:
    if cfg.method == "none":
        return np.asarray(arr).astype(np.int16)
    if cfg.method == "from_channels" or has_channels:
        return labels_from_channels(arr, cfg)
    if cfg.method == "binary":
        return segment_binary(arr, cfg)
    if cfg.method == "multiphase":
        return segment_multiphase(arr, cfg)
    raise ValueError(f"Unknown segmentation method: {cfg.method}")


def number_of_phases(labels: np.ndarray) -> int:
    if labels.size == 0:
        return 0
    return int(np.nanmax(labels)) + 1
