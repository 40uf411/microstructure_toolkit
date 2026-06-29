from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import numpy as np

from .config import LoaderConfig


@dataclass
class LoadedDataset:
    name: str
    raw: np.ndarray
    dimension: int
    has_channels: bool
    channel_axis: int | None
    source_files: list[Path]


def _load_np_file(path: Path, npz_key: str | None = None) -> np.ndarray:
    obj = np.load(path, allow_pickle=False)
    if isinstance(obj, np.lib.npyio.NpzFile):
        keys = list(obj.keys())
        if not keys:
            raise ValueError(f"NPZ file contains no arrays: {path}")
        key = npz_key or ("arr_0" if "arr_0" in keys else keys[0])
        if key not in obj:
            raise KeyError(f"Key {key!r} not found in {path}; available keys: {keys}")
        return np.asarray(obj[key])
    return np.asarray(obj)


def _discover_files(path: Path, pattern: str) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.exists():
        raise FileNotFoundError(path)
    files = sorted([p for p in path.glob(pattern) if p.suffix.lower() in {".npy", ".npz"}])
    if not files:
        raise FileNotFoundError(f"No .npy/.npz files found in {path} with pattern {pattern!r}")
    return files


def _normalize_sample_axis(arr: np.ndarray, dimension: int, sample_axis: int | None, channel_axis: int | str | None):
    """Return array with sample axis first. Channel axis is preserved and remapped."""
    arr = np.asarray(arr)
    ndim = arr.ndim

    if sample_axis is None:
        arr = arr[None, ...]
        sample_axis = 0
        if isinstance(channel_axis, int):
            channel_axis += 1
        return arr, channel_axis

    sample_axis = sample_axis % ndim
    if sample_axis != 0:
        arr = np.moveaxis(arr, sample_axis, 0)
        if isinstance(channel_axis, int):
            if channel_axis == sample_axis:
                raise ValueError("sample_axis and channel_axis cannot be the same")
            # Track where the original channel axis moved after sample axis is placed first.
            axes = list(range(ndim))
            axes.insert(0, axes.pop(sample_axis))
            channel_axis = axes.index(channel_axis)
    return arr, channel_axis


def infer_dimension(arr: np.ndarray, configured_dimension: int | str = "auto", channel_axis: int | str | None = "auto") -> int:
    if configured_dimension in (2, 3):
        return int(configured_dimension)

    a = np.asarray(arr)
    # A raw 2D array is a single image. For 3D, prefer setting `sample_axis: null`
    # in the loader when the file is a single volume rather than a batch of 2D images.
    if a.ndim == 2:
        return 2
    # Assume sample axis has already been added/moved to axis 0 when present.
    spatial_ndim = a.ndim - 1
    if channel_axis not in (None, "none"):
        if isinstance(channel_axis, int):
            spatial_ndim -= 1
        elif channel_axis == "auto":
            # Common channel axes: N,C,... where C <= 8, or N,...,C where C <= 8.
            if a.ndim >= 4 and a.shape[1] <= 8:
                spatial_ndim -= 1
            elif a.ndim >= 4 and a.shape[-1] <= 8:
                spatial_ndim -= 1
    if spatial_ndim not in (2, 3):
        raise ValueError(f"Could not infer dimension from shape {a.shape}; set dimension: 2 or 3 in config")
    return spatial_ndim


def _resolve_channel_axis(arr: np.ndarray, dimension: int, channel_axis: int | str | None) -> int | None:
    if channel_axis in (None, "none"):
        return None
    if isinstance(channel_axis, int):
        return channel_axis % arr.ndim
    if channel_axis != "auto":
        raise ValueError(f"Unsupported channel_axis={channel_axis!r}")

    # After normalization, expected layouts are:
    # 2D: N,H,W or N,C,H,W or N,H,W,C
    # 3D: N,H,W,D or N,C,H,W,D or N,H,W,D,C
    no_channel_ndim = dimension + 1
    if arr.ndim == no_channel_ndim:
        return None
    if arr.ndim == no_channel_ndim + 1:
        if arr.shape[1] <= 8:
            return 1
        if arr.shape[-1] <= 8:
            return arr.ndim - 1
        raise ValueError(f"Ambiguous channel axis for shape {arr.shape}; set channel_axis explicitly")
    raise ValueError(f"Expected {no_channel_ndim} or {no_channel_ndim + 1} dims, got shape {arr.shape}")


def _ensure_layout(arr: np.ndarray, dimension: int, sample_axis: int | None, channel_axis: int | str | None):
    arr = np.asarray(arr)
    # Single unchanneled image/volume, e.g. (H,W) or (H,W,D).
    if arr.ndim == dimension:
        arr = arr[None, ...]
        channel_axis = None if channel_axis == "auto" else channel_axis
    else:
        arr, channel_axis = _normalize_sample_axis(arr, dimension, sample_axis, channel_axis)
    resolved_channel_axis = _resolve_channel_axis(arr, dimension, channel_axis)

    expected_no_channel = dimension + 1
    expected_with_channel = dimension + 2
    if resolved_channel_axis is None:
        # H,W -> N,H,W or H,W,D -> N,H,W,D handled by sample_axis=None. If user passed sample_axis=0
        # and a single item lacks sample axis, infer it here.
        if arr.ndim == dimension:
            arr = arr[None, ...]

        # Common model-output layout for scalar data is (N, 1, H, W) or
        # (N, 1, H, W, D). When channel_axis is explicitly none, this singleton
        # axis is a dummy network channel, not a categorical/multiphase channel.
        # Squeeze it so scalar binary/grayscale volumes can be analysed normally.
        if arr.ndim == expected_no_channel + 1 and arr.shape[1] == 1:
            arr = arr[:, 0, ...]
        elif arr.ndim == expected_no_channel + 1 and arr.shape[-1] == 1:
            arr = arr[..., 0]

        if arr.ndim != expected_no_channel:
            raise ValueError(f"Expected array shape (N,{','.join(['S']*dimension)}) but got {arr.shape}")
    else:
        if arr.ndim == dimension + 1 and arr.shape[resolved_channel_axis] <= 8:
            pass
        if arr.ndim != expected_with_channel:
            # Single sample with channels but no N axis.
            if arr.ndim == dimension + 1:
                arr = arr[None, ...]
                resolved_channel_axis += 1
            else:
                raise ValueError(f"Expected channeled array with {expected_with_channel} dims but got {arr.shape}")
        if resolved_channel_axis != 1:
            arr = np.moveaxis(arr, resolved_channel_axis, 1)
            resolved_channel_axis = 1

    return np.asarray(arr), resolved_channel_axis


def load_dataset(name: str, cfg: LoaderConfig, configured_dimension: int | str = "auto") -> LoadedDataset:
    path = Path(cfg.path).expanduser()
    files = _discover_files(path, cfg.pattern)
    arrays = []
    channel_axis_result = None
    dimension_result = None

    for f in files:
        arr = _load_np_file(f, cfg.npz_key)
        # Infer using the raw array first, then normalize.
        dim = infer_dimension(arr if cfg.sample_axis is not None else arr[None, ...], configured_dimension, cfg.channel_axis)
        arr, ch_axis = _ensure_layout(arr, dim, cfg.sample_axis, cfg.channel_axis)
        arrays.append(arr)
        channel_axis_result = ch_axis
        dimension_result = dim

    # Concatenate across samples. All spatial/channel shapes must match.
    try:
        data = np.concatenate(arrays, axis=0)
    except ValueError as exc:
        shapes = [a.shape for a in arrays]
        raise ValueError(f"Cannot concatenate files for {name}; shapes differ: {shapes}") from exc

    if cfg.max_samples is not None and cfg.max_samples < data.shape[0]:
        rng = np.random.default_rng(cfg.seed)
        idx = rng.choice(data.shape[0], size=int(cfg.max_samples), replace=False)
        data = data[idx]

    return LoadedDataset(
        name=name,
        raw=data,
        dimension=int(dimension_result),
        has_channels=channel_axis_result is not None,
        channel_axis=channel_axis_result,
        source_files=files,
    )
