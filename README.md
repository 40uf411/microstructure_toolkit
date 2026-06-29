# Microstructure Toolkit

A modular replacement for the original monolithic 2D, 3D, and VTK scripts. The toolkit loads arbitrary named datasets from `.npy`/`.npz` files or folders, applies dataset-specific preprocessing and segmentation, saves visualizations, computes porous-media descriptors, and optionally exports 3D labels as legacy VTK files for ParaView rendering.

## Main features

- **Dynamic datasets**: any number of datasets with arbitrary names, colors, and paths.
- **Flexible input**: a single `.npy`/`.npz` file, or a folder containing many `.npy`/`.npz` files.
- **2D and 3D support**: one config can run either 2D or 3D analyses.
- **Binary and multiphase segmentation**:
  - binary thresholding with fixed or Otsu threshold;
  - multiphase equal-bin or explicit checkpoint segmentation;
  - truncated one-hot / channel encoding, e.g. a 3-phase material stored as 2 channels, where `(0, 0)` is mapped to the implicit third phase.
- **Filtering pipeline**: ordered list of filters per dataset, each optionally repeated: mean/uniform, median, Gaussian, binary erosion, dilation, opening, and closing.
- **Outputs**: raw/segmented grids, histograms, phase-fraction boxplots, descriptor plots, CSV tables, VTK volumes.
- **Descriptors**:
  - porosity / phase fraction;
  - two-point correlation;
  - chord-length distribution;
  - lineal-path function;
  - pore-size distribution from Euclidean distance transform;
  - basic Minkowski-style sweep: volume fraction, boundary fraction, Euler number.

## Install

From the extracted folder:

```bash
pip install -e .
```

## Run

```bash
microstructure-toolkit configs/example_3d.yaml
# or
python -m microstructure_toolkit.cli configs/example_2d.yaml
```

Results are written to the configured `output.outdir` and include:

```text
results/
  manifest.json
  figures/
  tables/
  vtk/              # only when output.save_vtk: true for 3D
```

## Configuration structure

Each dataset has its own loader, optional segmentation override, and optional filter list. If no per-dataset segmentation is provided, `default_segmentation` is used.

```yaml
dimension: 3
seed: 0

default_segmentation:
  method: binary
  scale_mode: auto
  threshold: 0.51
  pores_are_dark: true
  pore_label: 0

datasets:
  - name: GT
    color: "#E69F00"
    loader:
      path: /path/to/gt_or_folder
      pattern: "*.np*"
      npz_key: null
      sample_axis: 0
      channel_axis: auto
      max_samples: 20
    filters: []

  - name: DDPM
    color: "#009E73"
    loader:
      path: /path/to/ddpm_or_folder
      sample_axis: 0
      channel_axis: auto
    filters:
      - name: median
        size: 3
        times: 1

descriptors:
  - name: phase_fractions
  - name: two_point
    phase: 0
    bins: 50
    orientations: [xy, xz, yz]
  - name: chord_length
    phase: 0
    bins: 32
    orientations: [xy, xz, yz]
  - name: lineal_path
    phase: 0
    max_length: 32
    orientations: [xy, xz, yz]
  - name: pore_size
    phase: 0
    bins: 32
    max_samples: 5

output:
  outdir: ./results
  save_raw_images: true
  save_segmented_images: true
  save_histograms: true
  save_descriptor_plots: true
  save_tables: true
  save_vtk: false
  render_vtk: false
```

## Multiphase channel encoding

For a three-phase system stored with two channels `(N, 2, H, W)` or `(N, 2, H, W, D)`, use:

```yaml
default_segmentation:
  method: from_channels
  scale_mode: unit
  channel_strategy: truncated_one_hot
  channel_threshold: 0.5
  implicit_phase_label: 2
```

A voxel/pixel with channel vector `[1, 0]` maps to phase 0, `[0, 1]` maps to phase 1, and `[0, 0]` maps to phase 2.

## Notes

- The descriptor implementation is pure NumPy/SciPy/scikit-image and does not require PoreSpy. This makes smoke testing possible in lightweight environments.
- ParaView rendering still requires `pvpython`; the VTK writer works with regular Python.
- For very large 3D data, start with small `max_samples`, fewer descriptor bins, and fewer slices per orientation.

Scale modes accepted in segmentation include `auto`, `uint8`, `tanh`, `unit`, `minmax`, `zscore`/`normalize`, and `sample_zscore`. The `zscore`/`normalize` modes standardize the full dataset as `(x - mean) / std` and do not clip to `[0, 1]`; use `threshold: 0.0` to threshold at the dataset mean. `sample_zscore` applies the same operation independently to each sample.

## Grayscale structural spread descriptor

The pipeline includes a grayscale comparison descriptor for cases where thresholding or multiphase binning may distort the comparison. It robustly normalizes each dataset independently using percentile bounds and computes spread diagnostics on the normalized grayscale volumes.

```yaml
- name: grayscale_structural_spread
  gt_dataset: GT
  low_pct: 1.0
  high_pct: 99.0
  min_samples: 100
  max_r: 32
  radii: [2, 4, 8, 16, 32]
  std_ratio_threshold: 0.5
  required_fraction: 0.75
```

Outputs:

- `tables/grayscale_norm_bounds.csv`
- `tables/grayscale_t1_cross_volume_spread.csv`
- `tables/grayscale_t1_per_sample_means.csv`
- `tables/grayscale_t2_intra_volume_texture.csv`
- `tables/grayscale_s2_selected_radii_std.csv`
- `tables/grayscale_diagnosis_summary.csv`
- `figures/grayscale_s2_axis_x.png`, `figures/grayscale_s2_axis_y.png`, and `figures/grayscale_s2_axis_z.png` for 3D data.

The S2 plots show mean ± standard deviation across volumes, so they directly display the spread of the grayscale structural descriptor.
