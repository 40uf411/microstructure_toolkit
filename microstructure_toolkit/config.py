from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
import yaml

Dimension = Literal[2, 3, "auto"]


@dataclass
class LoaderConfig:
    path: str
    npz_key: str | None = None
    pattern: str = "*.np*"
    sample_axis: int | None = 0
    channel_axis: int | Literal["auto", "none"] | None = "auto"
    max_samples: int | None = None
    seed: int | None = None


@dataclass
class SegmentationConfig:
    method: Literal["none", "binary", "multiphase", "from_channels"] = "binary"
    scale_mode: Literal["auto", "uint8", "tanh", "unit", "minmax", "none", "zscore", "standardize", "standardise", "normalize", "normalise", "sample_zscore", "sample_standardize", "sample_standardise", "sample_normalize", "sample_normalise"] = "auto"
    threshold: float = 0.5
    use_otsu: bool = False
    pores_are_dark: bool = True
    pore_label: int = 0
    num_phases: int = 2
    checkpoints: list[float] | None = None
    # For C-channel categorical tensors. With K phases represented by K-1 channels,
    # voxels with all channels == 0 are assigned to implicit_phase_label.
    channel_strategy: Literal["argmax", "threshold", "truncated_one_hot"] = "truncated_one_hot"
    channel_threshold: float = 0.5
    implicit_phase_label: int | None = None


@dataclass
class DatasetConfig:
    name: str
    loader: LoaderConfig
    segmentation: SegmentationConfig | None = None
    filters: list[dict[str, Any]] = field(default_factory=list)
    color: str | None = None
    role: str | None = None


@dataclass
class OutputConfig:
    outdir: str = "./microstructure_results"
    save_raw_images: bool = True
    save_segmented_images: bool = True
    save_histograms: bool = True
    save_descriptor_plots: bool = True
    save_tables: bool = True
    save_vtk: bool = False
    render_vtk: bool = False
    grid_rows: int = 4
    grid_cols: int = 4
    dpi: int = 300
    max_vtk_samples: int = 10


@dataclass
class PipelineConfig:
    dimension: Dimension = "auto"
    seed: int = 0
    datasets: list[DatasetConfig] = field(default_factory=list)
    default_segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    descriptors: list[dict[str, Any]] = field(default_factory=list)
    output: OutputConfig = field(default_factory=OutputConfig)
    colors: dict[str, str] = field(default_factory=dict)


def _construct_dataclass(cls, data: dict[str, Any]):
    # Minimal nested dataclass constructor with permissive unknown-key detection.
    import dataclasses

    field_names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - field_names
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name in data:
            kwargs[f.name] = data[f.name]
    return cls(**kwargs)


def load_config(path: str | Path) -> PipelineConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    datasets = []
    for ds in data.get("datasets", []):
        loader = _construct_dataclass(LoaderConfig, ds["loader"])
        seg = None
        if ds.get("segmentation") is not None:
            seg = _construct_dataclass(SegmentationConfig, ds["segmentation"])
        datasets.append(DatasetConfig(
            name=ds["name"],
            loader=loader,
            segmentation=seg,
            filters=ds.get("filters", []) or [],
            color=ds.get("color"),
            role=ds.get("role"),
        ))

    default_seg = _construct_dataclass(SegmentationConfig, data.get("default_segmentation", {}))
    output = _construct_dataclass(OutputConfig, data.get("output", {}))

    return PipelineConfig(
        dimension=data.get("dimension", "auto"),
        seed=int(data.get("seed", 0)),
        datasets=datasets,
        default_segmentation=default_seg,
        descriptors=data.get("descriptors", []) or [],
        output=output,
        colors=data.get("colors", {}) or {},
    )
