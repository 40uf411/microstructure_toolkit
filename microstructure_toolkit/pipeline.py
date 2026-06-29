from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import csv
import json
from typing import Any
import numpy as np

from .config import PipelineConfig, DatasetConfig, SegmentationConfig, load_config
from .data import load_dataset, LoadedDataset
from .preprocessing import apply_filters, segment, number_of_phases, scale_to_unit_interval
from .descriptors import (
    CurveStats,
    phase_fraction_summary,
    collect_chord_lengths,
    histogram_from_lengths,
    lineal_path_stats,
    pore_size_distribution,
    two_point_correlation_stats,
    phase_fraction_std_rows,
    two_point_std_rows,
    grayscale_normalize_datasets,
    grayscale_cross_volume_spread_rows,
    grayscale_intra_volume_texture_rows,
    grayscale_s2_std_rows,
    minkowski_basic,
)
from .visualization import (
    ensure_dir,
    plot_histograms,
    plot_random_grid,
    plot_phase_fraction_boxplot,
    plot_curves,
)
from .vtk_io import save_samples_as_vtk, render_vtk_folder


class PipelineResult(dict):
    """Dictionary-like result object returned by run_pipeline."""


def _merge_segmentation(default: SegmentationConfig, override: SegmentationConfig | None) -> SegmentationConfig:
    if override is None:
        return default
    return override


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _write_curve(path: Path, curves: dict[str, CurveStats]) -> None:
    ensure_dir(path.parent)
    # Long format is easier to aggregate downstream.
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "x", "mean", "std"])
        writer.writeheader()
        for name, c in curves.items():
            for x, m, s in zip(c.x, c.mean, c.std):
                writer.writerow({"dataset": name, "x": float(x), "mean": float(m), "std": float(s)})


def _descriptor_params(item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    name = str(item.get("name") or item.get("type") or "").lower()
    if not name:
        raise ValueError(f"Descriptor missing name/type: {item}")
    params = {k: v for k, v in item.items() if k not in {"name", "type"}}
    return name, params


def _find_gt_dataset_name(cfg: PipelineConfig, available: dict[str, Any], requested: str | None = None) -> str:
    """Resolve the ground-truth/reference dataset used for comparison descriptors."""
    if requested:
        if requested not in available:
            raise ValueError(f"Requested GT dataset {requested!r} is not present. Available: {list(available)}")
        return requested
    for ds in cfg.datasets:
        if ds.role and ds.role.strip().lower() in {"gt", "ground_truth", "reference", "real"}:
            if ds.name in available:
                return ds.name
    for name in available:
        if name.strip().lower() in {"gt", "ground_truth", "ground truth", "reference", "real"}:
            return name
    return next(iter(available))


def _load_and_prepare_dataset(ds_cfg: DatasetConfig, cfg: PipelineConfig) -> tuple[LoadedDataset, np.ndarray, np.ndarray]:
    loaded = load_dataset(ds_cfg.name, ds_cfg.loader, cfg.dimension)
    filtered = apply_filters(loaded.raw, ds_cfg.filters)
    seg_cfg = _merge_segmentation(cfg.default_segmentation, ds_cfg.segmentation)
    labels = segment(filtered, seg_cfg, loaded.has_channels)
    return loaded, filtered, labels


def run_pipeline(config: PipelineConfig | str | Path) -> PipelineResult:
    if not isinstance(config, PipelineConfig):
        config = load_config(config)
    cfg = config
    outdir = ensure_dir(cfg.output.outdir)
    (outdir / "tables").mkdir(exist_ok=True)
    (outdir / "figures").mkdir(exist_ok=True)

    loaded_by_name: dict[str, LoadedDataset] = {}
    raw_by_name: dict[str, np.ndarray] = {}
    labels_by_name: dict[str, np.ndarray] = {}

    if not cfg.datasets:
        raise ValueError("Config contains no datasets")

    for ds_cfg in cfg.datasets:
        loaded, filtered, labels = _load_and_prepare_dataset(ds_cfg, cfg)
        loaded_by_name[ds_cfg.name] = loaded
        raw_by_name[ds_cfg.name] = filtered
        labels_by_name[ds_cfg.name] = labels

    dims = {name: ds.dimension for name, ds in loaded_by_name.items()}
    if len(set(dims.values())) != 1:
        raise ValueError(f"All datasets in one run must have the same dimension; got {dims}")
    dimension = next(iter(dims.values()))
    n_phases = max(number_of_phases(labels) for labels in labels_by_name.values())

    manifest = {
        "dimension": dimension,
        "num_phases": n_phases,
        "datasets": {
            name: {
                "shape_raw": list(loaded_by_name[name].raw.shape),
                "shape_labels": list(labels_by_name[name].shape),
                "source_files": [str(p) for p in loaded_by_name[name].source_files],
            }
            for name in loaded_by_name
        },
        "config": asdict(cfg),
    }
    with (outdir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    colors = {**cfg.colors}
    for ds in cfg.datasets:
        if ds.color:
            colors[ds.name] = ds.color

    # Visualizations.
    if cfg.output.save_raw_images:
        for i, (name, arr) in enumerate(raw_by_name.items()):
            # If raw is channeled, show first channel for inspection.
            show = arr[:, 0] if arr.ndim in (4, 5) and loaded_by_name[name].has_channels else arr
            plot_random_grid(show, outdir / "figures" / f"raw_grid_{name}.png", rows=cfg.output.grid_rows, cols=cfg.output.grid_cols, seed=cfg.seed + i, orientation="random", title=name, dpi=cfg.output.dpi)
    if cfg.output.save_segmented_images:
        for i, (name, labels) in enumerate(labels_by_name.items()):
            plot_random_grid(labels, outdir / "figures" / f"segmented_grid_{name}.png", rows=cfg.output.grid_rows, cols=cfg.output.grid_cols, seed=cfg.seed + 101 + i, orientation="random", title=f"{name} labels", dpi=cfg.output.dpi, cmap="viridis")
    if cfg.output.save_histograms:
        # Only histogram non-channeled raw arrays. For channeled arrays, histogram labels instead.
        hist_data = {}
        for name, arr in raw_by_name.items():
            hist_data[name] = arr[:, 0] if loaded_by_name[name].has_channels else scale_to_unit_interval(arr, cfg.default_segmentation.scale_mode)
        plot_histograms(hist_data, outdir / "figures" / "histograms_combined.png", colors=colors, bins=64)

    # Tables and phase statistics.
    phase_rows = phase_fraction_summary(labels_by_name, n_phases)
    if cfg.output.save_tables:
        _write_rows(outdir / "tables" / "phase_fractions_summary.csv", phase_rows)
        # Per sample table
        sample_rows = []
        from .descriptors import phase_fractions
        for name, labels in labels_by_name.items():
            fr = phase_fractions(labels, n_phases)
            for sample_idx in range(fr.shape[0]):
                row = {"dataset": name, "sample": sample_idx}
                for p in range(n_phases):
                    row[f"phase_{p}"] = float(fr[sample_idx, p])
                sample_rows.append(row)
        _write_rows(outdir / "tables" / "phase_fractions_per_sample.csv", sample_rows)
    plot_phase_fraction_boxplot(labels_by_name, outdir / "figures" / "phase_fraction_boxplot.png", colors=colors, num_phases=n_phases, dpi=cfg.output.dpi)

    descriptor_outputs: dict[str, Any] = {}
    for descriptor_item in cfg.descriptors:
        name, params = _descriptor_params(descriptor_item)
        phase = int(params.get("phase", cfg.default_segmentation.pore_label))
        orientations = params.get("orientations", ["xy"] if dimension == 2 else ["xy", "xz", "yz"])

        if name in {"phase_fractions", "porosity"}:
            continue

        if name in {"diversity_diagnosis", "std_diagnosis", "variability_diagnosis"}:
            gt_name = _find_gt_dataset_name(cfg, labels_by_name, params.get("gt_dataset"))
            min_samples = int(params.get("min_samples", 100))
            n_target = max(int(labels_by_name[gt_name].shape[0]), min_samples)
            std_ratio_threshold = float(params.get("std_ratio_threshold", 0.5))
            required_fraction = float(params.get("required_fraction", 0.75))
            phases = params.get("phases")
            if phases is None:
                phases = [int(params.get("phase", cfg.default_segmentation.pore_label))]
            phases = [int(p) for p in phases]
            radii = params.get("radii", [2, 4, 8, 16, 32])
            diag_orientations = params.get("orientations", orientations)
            bins = int(params.get("bins", 80))
            n_slices = int(params.get("n_slices", 3))

            phase_rows_all = phase_fraction_std_rows(
                labels_by_name,
                gt_name=gt_name,
                num_phases=n_phases,
                n_target=n_target,
                seed=cfg.seed,
                std_ratio_threshold=std_ratio_threshold,
            )
            s2_rows_all = []
            for diag_phase in phases:
                s2_rows_all.extend(two_point_std_rows(
                    labels_by_name,
                    gt_name=gt_name,
                    phase=diag_phase,
                    radii=radii,
                    orientations=diag_orientations,
                    bins=bins,
                    n_slices=n_slices,
                    n_target=n_target,
                    seed=cfg.seed,
                    std_ratio_threshold=std_ratio_threshold,
                ))

            summary_rows = []
            for ds_name in labels_by_name:
                if ds_name == gt_name:
                    continue
                rows_for_ds = [r for r in phase_rows_all + s2_rows_all if r.get("dataset") == ds_name]
                comparable = [r for r in rows_for_ds if np.isfinite(float(r.get("std_ratio_to_gt", np.nan)))]
                low_count = sum(bool(r.get("low_variability_vs_gt", False)) for r in comparable)
                total = len(comparable)
                fraction_low = float(low_count / total) if total else np.nan
                summary_rows.append({
                    "dataset": ds_name,
                    "gt_dataset": gt_name,
                    "target_n_samples": int(n_target),
                    "n_available": int(labels_by_name[ds_name].shape[0]),
                    "n_used": int(min(labels_by_name[ds_name].shape[0], n_target)),
                    "n_metrics_low_variability": int(low_count),
                    "n_metrics_compared": int(total),
                    "fraction_low_variability": fraction_low,
                    "required_fraction": required_fraction,
                    "std_ratio_threshold": std_ratio_threshold,
                    "diagnosis_holds": bool(np.isfinite(fraction_low) and fraction_low >= required_fraction),
                    "undersampled": bool(labels_by_name[ds_name].shape[0] < n_target),
                })

            descriptor_outputs["diversity_diagnosis"] = {
                "phase_fraction_std": phase_rows_all,
                "two_point_std": s2_rows_all,
                "summary": summary_rows,
            }
            if cfg.output.save_tables:
                _write_rows(outdir / "tables" / "diagnosis_phase_fraction_std.csv", phase_rows_all)
                _write_rows(outdir / "tables" / "diagnosis_s2_std.csv", s2_rows_all)
                _write_rows(outdir / "tables" / "diagnosis_summary.csv", summary_rows)
            continue

        if name in {"grayscale_spread", "grayscale_structural_spread", "grayscale_diagnosis", "grayscale_comparison"}:
            gt_name = _find_gt_dataset_name(cfg, raw_by_name, params.get("gt_dataset"))
            low_pct = float(params.get("low_pct", params.get("norm_low_pct", 1.0)))
            high_pct = float(params.get("high_pct", params.get("norm_high_pct", 99.0)))
            min_samples = int(params.get("min_samples", 100))
            n_target = max(int(raw_by_name[gt_name].shape[0]), min_samples)
            if params.get("max_volumes", None) is not None:
                n_target = min(n_target, int(params.get("max_volumes")))
            max_r = int(params.get("max_r", params.get("s2_max_r", 32)))
            radii = params.get("radii", [2, 4, 8, 16, 32])
            std_ratio_threshold = float(params.get("std_ratio_threshold", 0.5))
            required_fraction = float(params.get("required_fraction", 0.75))

            # Use the raw/filtered scalar data, robustly normalized per dataset.
            gray_raw = {}
            for ds_name, arr in raw_by_name.items():
                a = np.asarray(arr)
                if loaded_by_name[ds_name].has_channels and a.ndim in (4, 5):
                    a = a[:, 0]
                gray_raw[ds_name] = a
            gray_norm, norm_rows = grayscale_normalize_datasets(gray_raw, low_pct=low_pct, high_pct=high_pct)
            t1_rows, t1_sample_rows = grayscale_cross_volume_spread_rows(
                gray_norm, gt_name=gt_name, n_target=n_target, seed=cfg.seed, std_ratio_threshold=std_ratio_threshold
            )
            t2_rows = grayscale_intra_volume_texture_rows(
                gray_norm, gt_name=gt_name, n_target=n_target, seed=cfg.seed
            )
            s2_rows, s2_curves_by_axis = grayscale_s2_std_rows(
                gray_norm,
                gt_name=gt_name,
                radii=radii,
                max_r=max_r,
                n_target=n_target,
                seed=cfg.seed,
                std_ratio_threshold=std_ratio_threshold,
            )

            summary_rows = []
            for ds_name in gray_norm:
                if ds_name == gt_name:
                    continue
                rows_for_ds = [r for r in t1_rows + s2_rows if r.get("dataset") == ds_name]
                comparable = [r for r in rows_for_ds if np.isfinite(float(r.get("std_ratio_to_gt", np.nan)))]
                low_count = sum(bool(r.get("low_variability_vs_gt", False)) for r in comparable)
                total = len(comparable)
                fraction_low = float(low_count / total) if total else np.nan
                summary_rows.append({
                    "dataset": ds_name,
                    "gt_dataset": gt_name,
                    "target_n_samples": int(n_target),
                    "n_available": int(gray_norm[ds_name].shape[0]),
                    "n_used": int(min(gray_norm[ds_name].shape[0], n_target)),
                    "n_metrics_low_variability": int(low_count),
                    "n_metrics_compared": int(total),
                    "fraction_low_variability": fraction_low,
                    "required_fraction": required_fraction,
                    "std_ratio_threshold": std_ratio_threshold,
                    "diagnosis_holds": bool(np.isfinite(fraction_low) and fraction_low >= required_fraction),
                    "undersampled": bool(gray_norm[ds_name].shape[0] < n_target),
                })

            descriptor_outputs["grayscale_structural_spread"] = {
                "normalization_bounds": norm_rows,
                "t1_cross_volume_spread": t1_rows,
                "t2_intra_volume_texture": t2_rows,
                "s2_selected_radii": s2_rows,
                "summary": summary_rows,
                "s2_curves_by_axis": s2_curves_by_axis,
            }
            if cfg.output.save_tables:
                _write_rows(outdir / "tables" / "grayscale_norm_bounds.csv", norm_rows)
                _write_rows(outdir / "tables" / "grayscale_t1_cross_volume_spread.csv", t1_rows)
                _write_rows(outdir / "tables" / "grayscale_t1_per_sample_means.csv", t1_sample_rows)
                _write_rows(outdir / "tables" / "grayscale_t2_intra_volume_texture.csv", t2_rows)
                _write_rows(outdir / "tables" / "grayscale_s2_selected_radii_std.csv", s2_rows)
                _write_rows(outdir / "tables" / "grayscale_diagnosis_summary.csv", summary_rows)
                for axis_name, curves in s2_curves_by_axis.items():
                    _write_curve(outdir / "tables" / f"grayscale_s2_axis_{axis_name}.csv", curves)
            if cfg.output.save_descriptor_plots:
                for axis_name, curves in s2_curves_by_axis.items():
                    plot_curves(
                        curves,
                        outdir / "figures" / f"grayscale_s2_axis_{axis_name}.png",
                        xlabel="Distance [voxels]",
                        ylabel="Grayscale S2",
                        colors=colors,
                        title=f"Grayscale two-point correlation ({axis_name}; mean ± std)",
                        dpi=cfg.output.dpi,
                    )
            continue

        if name in {"two_point", "two_point_correlation", "tpc"}:
            bins = int(params.get("bins", 50))
            n_slices = int(params.get("n_slices", 3))
            for ori in orientations:
                curves = {ds: two_point_correlation_stats(labels, phase=phase, bins=bins, orientation=ori, n_slices=n_slices) for ds, labels in labels_by_name.items()}
                key = f"two_point_phase{phase}_{ori}"
                descriptor_outputs[key] = curves
                if cfg.output.save_tables:
                    _write_curve(outdir / "tables" / f"{key}.csv", curves)
                if cfg.output.save_descriptor_plots:
                    plot_curves(curves, outdir / "figures" / f"{key}.png", xlabel="Distance [pixels/voxels]", ylabel="Two-point probability", colors=colors, title=f"Two-point correlation phase {phase} ({ori})", dpi=cfg.output.dpi)

        elif name in {"chord", "chord_length", "chord_length_distribution"}:
            bins = params.get("bins", 32)
            n_slices = int(params.get("n_slices", 5))
            for ori in orientations:
                length_sets = {ds: collect_chord_lengths(labels, phase=phase, orientation=ori, n_slices=n_slices) for ds, labels in labels_by_name.items()}
                non_empty = [arr for sets in length_sets.values() for arr in sets if arr.size]
                if not non_empty:
                    continue
                all_lengths = np.concatenate(non_empty)
                if isinstance(bins, int):
                    xmax = max(1.0, float(np.percentile(all_lengths, float(params.get("percentile", 99.5)))))
                    bin_edges = np.linspace(0.5, np.ceil(xmax) + 0.5, int(bins) + 1)
                else:
                    bin_edges = np.asarray(bins, dtype=np.float64)
                curves = {ds: histogram_from_lengths(sets, bins=bin_edges) for ds, sets in length_sets.items()}
                key = f"chord_length_phase{phase}_{ori}"
                descriptor_outputs[key] = curves
                if cfg.output.save_tables:
                    _write_curve(outdir / "tables" / f"{key}.csv", curves)
                if cfg.output.save_descriptor_plots:
                    plot_curves(curves, outdir / "figures" / f"{key}.png", xlabel="Chord length [pixels/voxels]", ylabel="PDF", colors=colors, title=f"Chord length phase {phase} ({ori})", dpi=cfg.output.dpi)

        elif name in {"lineal", "lineal_path", "lineal_path_distribution"}:
            max_length = int(params.get("max_length", params.get("bins", 32)))
            n_slices = int(params.get("n_slices", 5))
            for ori in orientations:
                curves = {ds: lineal_path_stats(labels, phase=phase, max_length=max_length, orientation=ori, n_slices=n_slices) for ds, labels in labels_by_name.items()}
                key = f"lineal_path_phase{phase}_{ori}"
                descriptor_outputs[key] = curves
                if cfg.output.save_tables:
                    _write_curve(outdir / "tables" / f"{key}.csv", curves)
                if cfg.output.save_descriptor_plots:
                    plot_curves(curves, outdir / "figures" / f"{key}.png", xlabel="Path length [pixels/voxels]", ylabel="Lineal probability", colors=colors, title=f"Lineal path phase {phase} ({ori})", dpi=cfg.output.dpi)

        elif name in {"pore_size", "pore_size_distribution", "psd"}:
            bins = int(params.get("bins", 32))
            max_samples = params.get("max_samples")
            max_samples = None if max_samples is None else int(max_samples)
            curves = {ds: pore_size_distribution(labels, phase=phase, bins=bins, max_samples=max_samples, seed=cfg.seed + j) for j, (ds, labels) in enumerate(labels_by_name.items())}
            key = f"pore_size_distribution_phase{phase}"
            descriptor_outputs[key] = curves
            if cfg.output.save_tables:
                _write_curve(outdir / "tables" / f"{key}.csv", curves)
            if cfg.output.save_descriptor_plots:
                plot_curves(curves, outdir / "figures" / f"{key}.png", xlabel="Inscribed radius [pixels/voxels]", ylabel="PDF", colors=colors, title=f"Pore-size distribution phase {phase}", dpi=cfg.output.dpi)

        elif name in {"minkowski", "minkowski_basic"}:
            radii = [int(r) for r in params.get("radii", [0, 1, 2, 3])]
            rows = []
            for ds, labels in labels_by_name.items():
                for row in minkowski_basic(labels, phase=phase, dilation_radii=radii):
                    row["dataset"] = ds
                    rows.append(row)
            descriptor_outputs[f"minkowski_basic_phase{phase}"] = rows
            if cfg.output.save_tables:
                _write_rows(outdir / "tables" / f"minkowski_basic_phase{phase}.csv", rows)
        else:
            raise ValueError(f"Unknown descriptor: {name}")

    if cfg.output.save_vtk:
        if dimension != 3:
            raise ValueError("save_vtk is only valid for 3D datasets")
        for name, labels in labels_by_name.items():
            vtk_dir = save_samples_as_vtk(labels, outdir, prefix=name.replace(" ", "_"), max_samples=cfg.output.max_vtk_samples, num_phases=n_phases)
        if cfg.output.render_vtk:
            render_vtk_folder(vtk_dir)

    return PipelineResult({
        "outdir": outdir,
        "dimension": dimension,
        "num_phases": n_phases,
        "loaded": loaded_by_name,
        "labels": labels_by_name,
        "phase_summary": phase_rows,
        "descriptors": descriptor_outputs,
    })
