from __future__ import annotations

from dataclasses import dataclass
import numpy as np

try:
    from scipy import ndimage as ndi
    from scipy.signal import fftconvolve
except Exception:  # pragma: no cover
    ndi = None
    fftconvolve = None

try:
    from skimage.measure import euler_number
except Exception:  # pragma: no cover
    euler_number = None

from .slicing import iter_slices


@dataclass
class CurveStats:
    x: np.ndarray
    mean: np.ndarray
    std: np.ndarray


def choose_sample_indices(n_available: int, n_target: int | None = None, seed: int = 0) -> np.ndarray:
    """Return deterministic sample indices without replacement.

    If n_target is None or exceeds n_available, all samples are used. The
    function intentionally avoids resampling with replacement because repeated
    samples would distort spread/variance diagnostics.
    """
    n_available = int(n_available)
    if n_available <= 0:
        raise ValueError("Cannot choose samples from an empty dataset")
    if n_target is None or int(n_target) >= n_available:
        return np.arange(n_available, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_available, size=int(n_target), replace=False)).astype(np.int64)


def phase_fractions(labels: np.ndarray, num_phases: int | None = None) -> np.ndarray:
    lab = np.asarray(labels)
    if lab.ndim < 3:
        raise ValueError("labels must have shape (N, ...)")
    if num_phases is None:
        num_phases = int(np.max(lab)) + 1
    reduce_axes = tuple(range(1, lab.ndim))
    out = np.zeros((lab.shape[0], int(num_phases)), dtype=np.float64)
    for p in range(int(num_phases)):
        out[:, p] = (lab == p).mean(axis=reduce_axes)
    return out


def phase_fraction_summary(labels_by_dataset: dict[str, np.ndarray], num_phases: int | None = None) -> list[dict]:
    rows = []
    for name, labels in labels_by_dataset.items():
        fractions = phase_fractions(labels, num_phases)
        for phase in range(fractions.shape[1]):
            values = fractions[:, phase]
            rows.append({
                "dataset": name,
                "phase": phase,
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "median": float(np.median(values)),
                "max": float(np.max(values)),
            })
    return rows


def _run_lengths_1d(row: np.ndarray) -> np.ndarray:
    r = np.asarray(row, dtype=bool)
    padded = np.r_[False, r, False]
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return (ends - starts).astype(np.int32)


def chord_lengths_2d(mask: np.ndarray, axes=(0, 1)) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    lengths = []
    for axis in axes:
        arr = np.moveaxis(m, axis, -1).reshape(-1, m.shape[axis])
        for row in arr:
            lens = _run_lengths_1d(row)
            if lens.size:
                lengths.append(lens)
    if not lengths:
        return np.asarray([], dtype=np.float32)
    return np.concatenate(lengths).astype(np.float32)


def collect_chord_lengths(samples: np.ndarray, phase: int = 0, orientation: str = "xy", n_slices: int = 5, axes=(0, 1)) -> list[np.ndarray]:
    arr = np.asarray(samples)
    out = []
    for sample in arr:
        per_sample = []
        if sample.ndim == 2:
            masks = [sample == phase]
        else:
            masks = [(sl == phase) for sl in iter_slices(sample, orientation, n_slices)]
        for mask in masks:
            lens = chord_lengths_2d(mask, axes=axes)
            if lens.size:
                per_sample.append(lens)
        out.append(np.concatenate(per_sample).astype(np.float32) if per_sample else np.asarray([], dtype=np.float32))
    return out


def histogram_from_lengths(lengths_per_sample: list[np.ndarray], bins: int | list[float] | np.ndarray = 32) -> CurveStats:
    non_empty = [x for x in lengths_per_sample if x.size]
    if not non_empty:
        raise RuntimeError("No lengths available for histogram")
    all_lengths = np.concatenate(non_empty)
    if isinstance(bins, int):
        xmax = max(1.0, float(np.percentile(all_lengths, 99.5)))
        bin_edges = np.linspace(0.5, np.ceil(xmax) + 0.5, int(bins) + 1)
    else:
        bin_edges = np.asarray(bins, dtype=np.float64)
    x = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    hists = []
    for lens in lengths_per_sample:
        if lens.size:
            hist, _ = np.histogram(lens, bins=bin_edges, density=True)
            hist = np.nan_to_num(hist, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            hist = np.zeros_like(x, dtype=np.float64)
        hists.append(hist)
    y = np.stack(hists, axis=0)
    return CurveStats(x=x, mean=y.mean(axis=0), std=y.std(axis=0))


def lineal_path_curve_2d(mask: np.ndarray, max_length: int = 32, axes=(0, 1)) -> tuple[np.ndarray, np.ndarray]:
    m = np.asarray(mask, dtype=bool)
    x = np.arange(1, int(max_length) + 1)
    numer = np.zeros_like(x, dtype=np.float64)
    denom = np.zeros_like(x, dtype=np.float64)
    for axis in axes:
        arr = np.moveaxis(m, axis, -1).reshape(-1, m.shape[axis])
        row_len = arr.shape[-1]
        for i, r in enumerate(x):
            denom[i] += arr.shape[0] * max(row_len - r + 1, 0)
        for row in arr:
            lens = _run_lengths_1d(row)
            for L in lens:
                valid = x <= L
                numer[valid] += (L - x[valid] + 1)
    y = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0)
    return x, y


def lineal_path_stats(samples: np.ndarray, phase: int = 0, max_length: int = 32, orientation: str = "xy", n_slices: int = 5, axes=(0, 1)) -> CurveStats:
    ys = []
    x_ref = np.arange(1, int(max_length) + 1)
    for sample in np.asarray(samples):
        sample_ys = []
        if sample.ndim == 2:
            iterable = [sample]
        else:
            iterable = list(iter_slices(sample, orientation, n_slices))
        for sl in iterable:
            x, y = lineal_path_curve_2d(sl == phase, max_length=max_length, axes=axes)
            sample_ys.append(y)
        ys.append(np.mean(sample_ys, axis=0) if sample_ys else np.zeros_like(x_ref, dtype=np.float64))
    stack = np.stack(ys, axis=0)
    return CurveStats(x=x_ref, mean=stack.mean(axis=0), std=stack.std(axis=0))


def pore_size_distribution(samples: np.ndarray, phase: int = 0, bins: int = 32, max_samples: int | None = None, seed: int = 0) -> CurveStats:
    if ndi is None:
        raise ImportError("scipy is required for pore-size distribution")
    arr = np.asarray(samples)
    indices = np.arange(arr.shape[0])
    if max_samples is not None and max_samples < len(indices):
        rng = np.random.default_rng(seed)
        indices = rng.choice(indices, size=int(max_samples), replace=False)
    dist_values = []
    per_sample_values = []
    for i in indices:
        mask = arr[i] == phase
        if not np.any(mask):
            vals = np.asarray([], dtype=np.float32)
        else:
            vals = ndi.distance_transform_edt(mask)[mask].astype(np.float32)
        per_sample_values.append(vals)
        if vals.size:
            dist_values.append(vals)
    if not dist_values:
        raise RuntimeError("No phase voxels/pixels available for pore-size distribution")
    all_vals = np.concatenate(dist_values)
    xmax = max(1.0, float(np.percentile(all_vals, 99.5)))
    edges = np.linspace(0.0, np.ceil(xmax), int(bins) + 1)
    x = 0.5 * (edges[:-1] + edges[1:])
    hists = []
    for vals in per_sample_values:
        if vals.size:
            hist, _ = np.histogram(vals, bins=edges, density=True)
            hist = np.nan_to_num(hist, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            hist = np.zeros_like(x)
        hists.append(hist)
    stack = np.stack(hists, axis=0)
    return CurveStats(x=x, mean=stack.mean(axis=0), std=stack.std(axis=0))


def two_point_correlation_single(mask: np.ndarray, bins: int = 50) -> tuple[np.ndarray, np.ndarray]:
    if fftconvolve is None:
        raise ImportError("scipy is required for two-point correlation")
    m = np.asarray(mask, dtype=np.float64)
    ones = np.ones_like(m, dtype=np.float64)
    ac = fftconvolve(m, m[(slice(None, None, -1),) * m.ndim], mode="full")
    counts = fftconvolve(ones, ones[(slice(None, None, -1),) * ones.ndim], mode="full")
    corr = np.divide(ac, counts, out=np.zeros_like(ac), where=counts > 0)
    coords = np.indices(corr.shape)
    center = np.array([(s - 1) / 2 for s in corr.shape]).reshape((-1,) + (1,) * corr.ndim)
    r = np.sqrt(((coords - center) ** 2).sum(axis=0))
    rmax = min(mask.shape) / 2
    edges = np.linspace(0, rmax, int(bins) + 1)
    x = 0.5 * (edges[:-1] + edges[1:])
    y = np.zeros_like(x)
    for i in range(len(x)):
        sel = (r >= edges[i]) & (r < edges[i + 1])
        y[i] = np.nanmean(corr[sel]) if np.any(sel) else 0.0
    return x, np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)


def two_point_correlation_stats(samples: np.ndarray, phase: int = 0, bins: int = 50, orientation: str = "xy", n_slices: int = 3) -> CurveStats:
    xs, ys = [], []
    for sample in np.asarray(samples):
        sample_curves = []
        iterable = [sample] if sample.ndim == 2 else list(iter_slices(sample, orientation, n_slices))
        for sl in iterable:
            x, y = two_point_correlation_single(sl == phase, bins=bins)
            sample_curves.append(y)
        xs.append(x)
        ys.append(np.mean(sample_curves, axis=0))
    stack = np.stack(ys, axis=0)
    return CurveStats(x=xs[0], mean=stack.mean(axis=0), std=stack.std(axis=0))


def minkowski_basic(labels: np.ndarray, phase: int = 0, dilation_radii: list[int] | None = None) -> list[dict]:
    """Approximate Minkowski-style descriptors for binary masks.

    Returns volume fraction, boundary voxel/pixel fraction, and Euler characteristic after optional dilations.
    The integrated mean curvature is intentionally not estimated because a robust 3D implementation requires a
    dedicated digital-geometry estimator.
    """
    if ndi is None:
        raise ImportError("scipy is required for Minkowski descriptors")
    radii = dilation_radii or [0]
    rows = []
    for dataset_index, sample in enumerate(np.asarray(labels)):
        base = sample == phase
        for r in radii:
            mask = base
            if r > 0:
                struct = ndi.generate_binary_structure(mask.ndim, 1)
                mask = ndi.binary_dilation(mask, structure=struct, iterations=int(r))
            eroded = ndi.binary_erosion(mask) if np.any(mask) else mask
            boundary = mask & ~eroded
            euler = float(euler_number(mask)) if euler_number is not None else np.nan
            rows.append({
                "sample": dataset_index,
                "phase": int(phase),
                "radius": int(r),
                "volume_fraction": float(mask.mean()),
                "boundary_fraction": float(boundary.mean()),
                "euler_number": euler,
            })
    return rows


def phase_fraction_std_rows(
    labels_by_dataset: dict[str, np.ndarray],
    gt_name: str,
    num_phases: int | None = None,
    n_target: int | None = None,
    seed: int = 0,
    std_ratio_threshold: float = 0.5,
) -> list[dict]:
    """Compute per-dataset phase-fraction variability and compare it to GT."""
    if gt_name not in labels_by_dataset:
        raise KeyError(f"GT dataset {gt_name!r} was not found")
    if num_phases is None:
        num_phases = int(max(np.max(v) for v in labels_by_dataset.values())) + 1

    selected: dict[str, np.ndarray] = {}
    for j, (name, labels) in enumerate(labels_by_dataset.items()):
        idx = choose_sample_indices(labels.shape[0], n_target=n_target, seed=seed + j)
        selected[name] = phase_fractions(np.asarray(labels)[idx], num_phases)

    gt_stds = selected[gt_name].std(axis=0, ddof=0)
    rows: list[dict] = []
    for name, fr in selected.items():
        for phase in range(fr.shape[1]):
            vals = fr[:, phase]
            gt_std = float(gt_stds[phase])
            std = float(vals.std(ddof=0))
            ratio = float(std / gt_std) if gt_std > 0 else np.nan
            rows.append({
                "dataset": name,
                "metric": "phase_fraction",
                "phase": int(phase),
                "n_available": int(labels_by_dataset[name].shape[0]),
                "n_used": int(fr.shape[0]),
                "target_n_samples": int(n_target) if n_target is not None else "all",
                "mean": float(vals.mean()),
                "std": std,
                "gt_dataset": gt_name,
                "gt_std": gt_std,
                "std_ratio_to_gt": ratio,
                "std_ratio_threshold": float(std_ratio_threshold),
                "low_variability_vs_gt": bool(np.isfinite(ratio) and name != gt_name and ratio < float(std_ratio_threshold)),
                "undersampled": bool(n_target is not None and labels_by_dataset[name].shape[0] < int(n_target)),
            })
    return rows


def two_point_correlation_values_at_radii(
    labels: np.ndarray,
    phase: int = 0,
    radii: list[float] | np.ndarray | None = None,
    bins: int = 80,
    orientation: str = "xy",
    n_slices: int = 3,
    sample_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(labels)
    radii_arr = np.asarray(radii if radii is not None else [2, 4, 8, 16, 32], dtype=np.float64)
    indices = np.arange(arr.shape[0]) if sample_indices is None else np.asarray(sample_indices, dtype=np.int64)
    values = []
    for i in indices:
        sample = arr[i]
        curves = []
        iterable = [sample] if sample.ndim == 2 else list(iter_slices(sample, orientation, n_slices))
        for sl in iterable:
            x, y = two_point_correlation_single(sl == phase, bins=bins)
            curves.append(np.interp(radii_arr, x, y, left=np.nan, right=np.nan))
        values.append(np.nanmean(np.stack(curves, axis=0), axis=0))
    return radii_arr, np.stack(values, axis=0)


def two_point_std_rows(
    labels_by_dataset: dict[str, np.ndarray],
    gt_name: str,
    phase: int = 0,
    radii: list[float] | np.ndarray | None = None,
    orientations: list[str] | None = None,
    bins: int = 80,
    n_slices: int = 3,
    n_target: int | None = None,
    seed: int = 0,
    std_ratio_threshold: float = 0.5,
) -> list[dict]:
    """Compute sample-to-sample variability of segmented S2 at selected radii."""
    if gt_name not in labels_by_dataset:
        raise KeyError(f"GT dataset {gt_name!r} was not found")
    first = np.asarray(next(iter(labels_by_dataset.values())))
    orientations = orientations or (["xy"] if first.ndim == 3 else ["xy", "xz", "yz"])

    selected: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, int, int]] = {}
    for j, (name, labels) in enumerate(labels_by_dataset.items()):
        idx = choose_sample_indices(labels.shape[0], n_target=n_target, seed=seed + 1009 + j)
        for ori in orientations:
            r_req, vals = two_point_correlation_values_at_radii(
                labels,
                phase=phase,
                radii=radii,
                bins=bins,
                orientation=ori,
                n_slices=n_slices,
                sample_indices=idx,
            )
            selected[(name, ori)] = (r_req, vals, int(labels.shape[0]), int(vals.shape[0]))

    rows: list[dict] = []
    for ori in orientations:
        gt_r, gt_vals, _, _ = selected[(gt_name, ori)]
        gt_stds = np.nanstd(gt_vals, axis=0, ddof=0)
        for name in labels_by_dataset:
            r_req, vals, n_avail, n_used = selected[(name, ori)]
            means = np.nanmean(vals, axis=0)
            stds = np.nanstd(vals, axis=0, ddof=0)
            for k, radius in enumerate(r_req):
                gt_std = float(gt_stds[k])
                std = float(stds[k])
                ratio = float(std / gt_std) if gt_std > 0 else np.nan
                rows.append({
                    "dataset": name,
                    "metric": "two_point_correlation",
                    "phase": int(phase),
                    "orientation": str(ori),
                    "radius": float(radius),
                    "n_available": n_avail,
                    "n_used": n_used,
                    "target_n_samples": int(n_target) if n_target is not None else "all",
                    "mean": float(means[k]),
                    "std": std,
                    "gt_dataset": gt_name,
                    "gt_std": gt_std,
                    "std_ratio_to_gt": ratio,
                    "std_ratio_threshold": float(std_ratio_threshold),
                    "low_variability_vs_gt": bool(np.isfinite(ratio) and name != gt_name and ratio < float(std_ratio_threshold)),
                    "undersampled": bool(n_target is not None and n_avail < int(n_target)),
                })
    return rows


def robust_percentile_normalize(stack: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0) -> tuple[np.ndarray, tuple[float, float]]:
    """Normalize a stack to [0, 1] using its own robust percentiles."""
    a = np.asarray(stack, dtype=np.float32)
    lo = float(np.nanpercentile(a, float(low_pct)))
    hi = float(np.nanpercentile(a, float(high_pct)))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.nanmin(a))
        hi = float(np.nanmax(a))
        if hi <= lo:
            hi = lo + 1e-8
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0).astype(np.float32), (lo, hi)


def grayscale_normalize_datasets(raw_by_dataset: dict[str, np.ndarray], low_pct: float = 1.0, high_pct: float = 99.0) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Robustly normalize each dataset independently for grayscale comparison."""
    normalized: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    for name, arr in raw_by_dataset.items():
        a = np.asarray(arr)
        # If data still contains a singleton channel axis (N,1,...), remove it for grayscale analysis.
        if a.ndim in (4, 5) and a.shape[1] == 1:
            a = a[:, 0]
        norm, bounds = robust_percentile_normalize(a, low_pct=low_pct, high_pct=high_pct)
        normalized[name] = norm
        rows.append({
            "dataset": name,
            "low_pct": float(low_pct),
            "high_pct": float(high_pct),
            "low_value": float(bounds[0]),
            "high_value": float(bounds[1]),
            "n_samples": int(norm.shape[0]),
            "shape": "x".join(str(v) for v in norm.shape),
        })
    return normalized, rows


def grayscale_cross_volume_spread_rows(
    norm_by_dataset: dict[str, np.ndarray],
    gt_name: str,
    n_target: int | None = None,
    seed: int = 0,
    std_ratio_threshold: float = 0.5,
) -> tuple[list[dict], list[dict]]:
    """T1 grayscale spread: std across volumes of per-volume mean intensity."""
    values_by_name: dict[str, np.ndarray] = {}
    per_sample_rows: list[dict] = []
    for j, (name, arr) in enumerate(norm_by_dataset.items()):
        idx = choose_sample_indices(arr.shape[0], n_target=n_target, seed=seed + 3001 + j)
        vals = np.asarray(arr)[idx].reshape(len(idx), -1).mean(axis=1)
        values_by_name[name] = vals
        for k, sample_idx in enumerate(idx):
            per_sample_rows.append({
                "dataset": name,
                "sample": int(sample_idx),
                "grayscale_mean": float(vals[k]),
            })

    gt_vals = values_by_name[gt_name]
    gt_std = float(gt_vals.std(ddof=0))
    rows: list[dict] = []
    for name, vals in values_by_name.items():
        std = float(vals.std(ddof=0))
        ratio = float(std / gt_std) if gt_std > 0 else np.nan
        rows.append({
            "dataset": name,
            "metric": "grayscale_per_volume_mean",
            "n_available": int(norm_by_dataset[name].shape[0]),
            "n_used": int(vals.shape[0]),
            "target_n_samples": int(n_target) if n_target is not None else "all",
            "mean": float(vals.mean()),
            "std": std,
            "gt_dataset": gt_name,
            "gt_std": gt_std,
            "std_ratio_to_gt": ratio,
            "std_ratio_threshold": float(std_ratio_threshold),
            "low_variability_vs_gt": bool(np.isfinite(ratio) and name != gt_name and ratio < float(std_ratio_threshold)),
            "undersampled": bool(n_target is not None and norm_by_dataset[name].shape[0] < int(n_target)),
        })
    return rows, per_sample_rows


def _spatial_axes_for_stack(arr: np.ndarray) -> list[tuple[int, str]]:
    sample = np.asarray(arr)[0]
    if sample.ndim == 2:
        return [(0, "y"), (1, "x")]
    if sample.ndim == 3:
        return [(0, "x"), (1, "y"), (2, "z")]
    raise ValueError(f"Expected scalar 2D or 3D samples; got sample shape {sample.shape}")


def grayscale_intra_volume_texture_rows(
    norm_by_dataset: dict[str, np.ndarray],
    gt_name: str,
    n_target: int | None = None,
    seed: int = 0,
) -> list[dict]:
    """T2 grayscale texture: slice-to-slice std of per-slice means, per axis."""
    values: dict[tuple[str, str], np.ndarray] = {}
    for j, (name, arr) in enumerate(norm_by_dataset.items()):
        idx = choose_sample_indices(arr.shape[0], n_target=n_target, seed=seed + 4001 + j)
        arr_sel = np.asarray(arr)[idx]
        for axis, axis_name in _spatial_axes_for_stack(arr_sel):
            vals = []
            for vol in arr_sel:
                reduce_axes = tuple(a for a in range(vol.ndim) if a != axis)
                slice_means = vol.mean(axis=reduce_axes)
                vals.append(float(slice_means.std(ddof=0)) if slice_means.size > 1 else 0.0)
            values[(name, axis_name)] = np.asarray(vals, dtype=np.float64)

    rows: list[dict] = []
    axis_names = [axis_name for _, axis_name in _spatial_axes_for_stack(next(iter(norm_by_dataset.values())))]
    for axis_name in axis_names:
        gt_vals = values[(gt_name, axis_name)]
        gt_mean = float(gt_vals.mean())
        for name in norm_by_dataset:
            vals = values[(name, axis_name)]
            mean = float(vals.mean())
            rows.append({
                "dataset": name,
                "metric": "grayscale_intra_volume_slice_mean_std",
                "axis": axis_name,
                "n_available": int(norm_by_dataset[name].shape[0]),
                "n_used": int(vals.shape[0]),
                "target_n_samples": int(n_target) if n_target is not None else "all",
                "mean": mean,
                "std_across_volumes": float(vals.std(ddof=0)),
                "gt_dataset": gt_name,
                "gt_mean": gt_mean,
                "ratio_to_gt": float(mean / gt_mean) if gt_mean > 0 else np.nan,
                "undersampled": bool(n_target is not None and norm_by_dataset[name].shape[0] < int(n_target)),
            })
    return rows


def grayscale_s2_per_sample_along_axis(stack: np.ndarray, axis: int, max_r: int, sample_indices: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample grayscale S2(r)=<I(x)I(x+r)> using line-wise FFT autocorrelation."""
    arr = np.asarray(stack, dtype=np.float32)
    idx = np.arange(arr.shape[0]) if sample_indices is None else np.asarray(sample_indices, dtype=np.int64)
    first = arr[idx[0]]
    L = int(first.shape[axis])
    r_count = min(int(max_r), L)
    curves = []
    for i in idx:
        vol = arr[i]
        L = int(vol.shape[axis])
        r = min(int(max_r), L)
        lines = np.moveaxis(vol, axis, -1).reshape(-1, L)
        f = np.fft.rfft(lines, n=2 * L, axis=1)
        ac = np.fft.irfft(f * np.conj(f), n=2 * L, axis=1)[:, :L]
        norm = np.arange(L, 0, -1, dtype=np.float64)[None, :]
        y = (ac / norm).mean(axis=0)[:r]
        if r < r_count:
            padded = np.full(r_count, np.nan, dtype=np.float64)
            padded[:r] = y
            y = padded
        else:
            y = y[:r_count]
        curves.append(y)
    return np.arange(r_count, dtype=np.float64), np.stack(curves, axis=0)


def grayscale_s2_curve_stats(
    norm_by_dataset: dict[str, np.ndarray],
    axis: int,
    max_r: int = 32,
    n_target: int | None = None,
    seed: int = 0,
) -> dict[str, CurveStats]:
    curves: dict[str, CurveStats] = {}
    for j, (name, arr) in enumerate(norm_by_dataset.items()):
        idx = choose_sample_indices(arr.shape[0], n_target=n_target, seed=seed + 5001 + j)
        x, values = grayscale_s2_per_sample_along_axis(arr, axis=axis, max_r=max_r, sample_indices=idx)
        curves[name] = CurveStats(x=x, mean=np.nanmean(values, axis=0), std=np.nanstd(values, axis=0, ddof=0))
    return curves


def grayscale_s2_std_rows(
    norm_by_dataset: dict[str, np.ndarray],
    gt_name: str,
    radii: list[float] | np.ndarray | None = None,
    max_r: int = 32,
    n_target: int | None = None,
    seed: int = 0,
    std_ratio_threshold: float = 0.5,
) -> tuple[list[dict], dict[str, dict[str, CurveStats]]]:
    """Grayscale S2 spread at selected radii plus complete mean±std curves."""
    first = next(iter(norm_by_dataset.values()))
    axes = _spatial_axes_for_stack(first)
    radii_arr = np.asarray(radii if radii is not None else [2, 4, 8, 16, 32], dtype=np.float64)
    curves_by_axis: dict[str, dict[str, CurveStats]] = {}
    rows: list[dict] = []
    for axis, axis_name in axes:
        curves = grayscale_s2_curve_stats(norm_by_dataset, axis=axis, max_r=max_r, n_target=n_target, seed=seed)
        curves_by_axis[axis_name] = curves
        gt_curve = curves[gt_name]
        gt_stds = np.interp(radii_arr, gt_curve.x, gt_curve.std, left=np.nan, right=np.nan)
        for name, curve in curves.items():
            means = np.interp(radii_arr, curve.x, curve.mean, left=np.nan, right=np.nan)
            stds = np.interp(radii_arr, curve.x, curve.std, left=np.nan, right=np.nan)
            for k, radius in enumerate(radii_arr):
                gt_std = float(gt_stds[k])
                std = float(stds[k])
                ratio = float(std / gt_std) if gt_std > 0 else np.nan
                rows.append({
                    "dataset": name,
                    "metric": "grayscale_two_point_correlation",
                    "axis": axis_name,
                    "radius": float(radius),
                    "n_available": int(norm_by_dataset[name].shape[0]),
                    "n_used": int(min(norm_by_dataset[name].shape[0], n_target)) if n_target is not None else int(norm_by_dataset[name].shape[0]),
                    "target_n_samples": int(n_target) if n_target is not None else "all",
                    "mean": float(means[k]),
                    "std": std,
                    "gt_dataset": gt_name,
                    "gt_std": gt_std,
                    "std_ratio_to_gt": ratio,
                    "std_ratio_threshold": float(std_ratio_threshold),
                    "low_variability_vs_gt": bool(np.isfinite(ratio) and name != gt_name and ratio < float(std_ratio_threshold)),
                    "undersampled": bool(n_target is not None and norm_by_dataset[name].shape[0] < int(n_target)),
                })
    return rows, curves_by_axis
