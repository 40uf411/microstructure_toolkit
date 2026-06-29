from pathlib import Path
import numpy as np

from microstructure_toolkit.config import (
    PipelineConfig, DatasetConfig, LoaderConfig, SegmentationConfig, OutputConfig
)
from microstructure_toolkit.pipeline import run_pipeline
from microstructure_toolkit.preprocessing import labels_from_channels


def _make_binary_samples(n, shape, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, *shape))
    # Add smooth-ish blobs using thresholded distance-like fields.
    return (x > 0.0).astype(np.float32)


def test_truncated_one_hot_encoding():
    arr = np.zeros((1, 2, 2, 2), dtype=np.float32)
    arr[:, 0, 0, 0] = 1.0
    arr[:, 1, 0, 1] = 1.0
    cfg = SegmentationConfig(method="from_channels", channel_strategy="truncated_one_hot", implicit_phase_label=2)
    labels = labels_from_channels(arr, cfg)
    assert labels.shape == (1, 2, 2)
    assert labels[0, 0, 0] == 0
    assert labels[0, 0, 1] == 1
    assert labels[0, 1, 1] == 2


def test_pipeline_2d_smoke(tmp_path: Path):
    paths = {}
    for i, name in enumerate(["GT", "WGAN-GP", "DDPM"]):
        p = tmp_path / f"{name}.npy"
        np.save(p, _make_binary_samples(3, (16, 16), seed=i))
        paths[name] = p
    cfg = PipelineConfig(
        dimension=2,
        seed=0,
        datasets=[DatasetConfig(name=n, loader=LoaderConfig(path=str(p), sample_axis=0, channel_axis="auto")) for n, p in paths.items()],
        default_segmentation=SegmentationConfig(method="binary", threshold=0.5, pores_are_dark=False, pore_label=0),
        descriptors=[
            {"name": "phase_fractions"},
            {"name": "two_point", "bins": 8, "phase": 0},
            {"name": "chord_length", "bins": 8, "phase": 0},
            {"name": "lineal_path", "max_length": 8, "phase": 0},
            {"name": "pore_size", "bins": 8, "phase": 0, "max_samples": 2},
        ],
        output=OutputConfig(outdir=str(tmp_path / "out2d"), grid_rows=1, grid_cols=2, save_histograms=True),
    )
    result = run_pipeline(cfg)
    assert result["dimension"] == 2
    assert (tmp_path / "out2d" / "tables" / "phase_fractions_summary.csv").exists()
    assert (tmp_path / "out2d" / "figures" / "phase_fraction_boxplot.png").exists()


def test_pipeline_3d_smoke(tmp_path: Path):
    folder = tmp_path / "folder"
    folder.mkdir()
    # Folder loading: multiple files concatenate over sample axis.
    for j in range(2):
        np.save(folder / f"batch_{j}.npy", _make_binary_samples(2, (12, 12, 12), seed=j))
    cfg = PipelineConfig(
        dimension=3,
        seed=0,
        datasets=[DatasetConfig(name="GT", loader=LoaderConfig(path=str(folder), sample_axis=0, channel_axis="auto"))],
        default_segmentation=SegmentationConfig(method="binary", threshold=0.5, pores_are_dark=False, pore_label=0),
        descriptors=[
            {"name": "phase_fractions"},
            {"name": "two_point", "bins": 6, "phase": 0, "orientations": ["xy"], "n_slices": 1},
            {"name": "chord_length", "bins": 6, "phase": 0, "orientations": ["xy"], "n_slices": 1},
            {"name": "lineal_path", "max_length": 6, "phase": 0, "orientations": ["xy"], "n_slices": 1},
        ],
        output=OutputConfig(outdir=str(tmp_path / "out3d"), grid_rows=1, grid_cols=2, save_vtk=True, max_vtk_samples=1),
    )
    result = run_pipeline(cfg)
    assert result["dimension"] == 3
    assert (tmp_path / "out3d" / "vtk" / "GT_0000.vtk").exists()


def test_zscore_normalization_modes():
    from microstructure_toolkit.preprocessing import scale_to_unit_interval, segment_binary
    arr = np.array([[[[0.0, 2.0], [4.0, 6.0]]]], dtype=np.float32)
    z = scale_to_unit_interval(arr, "zscore")
    assert np.isclose(float(z.mean()), 0.0, atol=1e-6)
    assert np.isclose(float(z.std()), 1.0, atol=1e-6)

    cfg = SegmentationConfig(method="binary", scale_mode="normalize", threshold=0.0, pores_are_dark=True, pore_label=0)
    labels = segment_binary(arr, cfg)
    # Values below the dataset mean become pore label 0.
    assert labels.shape == arr.shape
    assert labels[0, 0, 0, 0] == 0
    assert labels[0, 0, 1, 1] == 1


def test_grayscale_structural_spread_descriptor(tmp_path: Path):
    rng = np.random.default_rng(123)
    gt = rng.normal(loc=0.0, scale=1.0, size=(4, 8, 8, 8)).astype(np.float32)
    gen = rng.normal(loc=0.1, scale=0.7, size=(5, 8, 8, 8)).astype(np.float32)
    p_gt = tmp_path / "gt_gray.npy"
    p_gen = tmp_path / "gen_gray.npy"
    np.save(p_gt, gt)
    np.save(p_gen, gen)
    cfg = PipelineConfig(
        dimension=3,
        seed=0,
        datasets=[
            DatasetConfig(name="GT", loader=LoaderConfig(path=str(p_gt), sample_axis=0, channel_axis="none")),
            DatasetConfig(name="GEN", loader=LoaderConfig(path=str(p_gen), sample_axis=0, channel_axis="none")),
        ],
        default_segmentation=SegmentationConfig(method="binary", scale_mode="minmax", threshold=0.5),
        descriptors=[
            {"name": "phase_fractions"},
            {
                "name": "grayscale_structural_spread",
                "gt_dataset": "GT",
                "low_pct": 1.0,
                "high_pct": 99.0,
                "min_samples": 4,
                "max_r": 4,
                "radii": [1, 2, 3],
            },
        ],
        output=OutputConfig(outdir=str(tmp_path / "out_gray"), grid_rows=1, grid_cols=2),
    )
    run_pipeline(cfg)
    assert (tmp_path / "out_gray" / "tables" / "grayscale_norm_bounds.csv").exists()
    assert (tmp_path / "out_gray" / "tables" / "grayscale_t1_cross_volume_spread.csv").exists()
    assert (tmp_path / "out_gray" / "tables" / "grayscale_s2_selected_radii_std.csv").exists()
    assert (tmp_path / "out_gray" / "figures" / "grayscale_s2_axis_x.png").exists()


def test_singleton_channel_scalar_3d_is_squeezed(tmp_path: Path):
    from microstructure_toolkit.data import load_dataset

    arr = np.zeros((4, 1, 8, 8, 8), dtype=np.float32)
    arr[:, :, 2:6, 2:6, 2:6] = 1.0
    p = tmp_path / "generated_volumes.npy"
    np.save(p, arr)

    loaded = load_dataset(
        "generated",
        LoaderConfig(path=str(p), sample_axis=0, channel_axis="none"),
        configured_dimension=3,
    )

    assert loaded.raw.shape == (4, 8, 8, 8)
    assert loaded.has_channels is False
