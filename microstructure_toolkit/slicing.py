from __future__ import annotations

import numpy as np

ORIENTATION_ALIASES = {
    "xy": "xy", "d": "xy", "z": "xy",
    "xz": "xz", "v": "xz", "y": "xz",
    "yz": "yz", "h": "yz", "x": "yz",
}


def normalize_orientation(orientation: str) -> str:
    key = str(orientation).lower()
    if key not in ORIENTATION_ALIASES:
        raise ValueError(f"Unsupported orientation {orientation!r}; use xy/xz/yz or d/v/h")
    return ORIENTATION_ALIASES[key]


def central_slice(volume: np.ndarray, orientation: str = "xy") -> np.ndarray:
    v = np.asarray(volume)
    if v.ndim == 2:
        return v
    if v.ndim != 3:
        raise ValueError(f"Expected a 2D image or 3D volume, got {v.shape}")
    ori = normalize_orientation(orientation)
    if ori == "xy":
        return v[:, :, v.shape[2] // 2]
    if ori == "xz":
        return v[:, v.shape[1] // 2, :]
    if ori == "yz":
        return v[v.shape[0] // 2, :, :]
    raise AssertionError


def iter_slices(volume: np.ndarray, orientation: str = "xy", n_slices: int = 5):
    v = np.asarray(volume)
    if v.ndim == 2:
        yield v
        return
    if v.ndim != 3:
        raise ValueError(f"Expected 2D or 3D sample, got {v.shape}")
    ori = normalize_orientation(orientation)
    if ori == "xy":
        axis = 2
    elif ori == "xz":
        axis = 1
    else:
        axis = 0
    count = min(int(n_slices), v.shape[axis])
    indices = np.linspace(0, v.shape[axis] - 1, count + 2, dtype=int)[1:-1]
    for idx in indices:
        if ori == "xy":
            yield v[:, :, idx]
        elif ori == "xz":
            yield v[:, idx, :]
        else:
            yield v[idx, :, :]


def sample_to_2d(sample: np.ndarray, orientation: str = "xy", seed: int | None = None) -> np.ndarray:
    s = np.asarray(sample)
    if s.ndim == 2:
        return s
    if s.ndim != 3:
        raise ValueError(f"Expected sample with 2 or 3 dims, got {s.shape}")
    rng = np.random.default_rng(seed)
    ori = normalize_orientation(orientation)
    if ori == "xy":
        return s[:, :, rng.integers(0, s.shape[2])]
    if ori == "xz":
        return s[:, rng.integers(0, s.shape[1]), :]
    return s[rng.integers(0, s.shape[0]), :, :]
