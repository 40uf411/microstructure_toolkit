# Code conception

## Design goals

The original scripts were separated into a maintainable package in which each module owns one responsibility:

| Module | Responsibility |
|---|---|
| `config.py` | YAML loading and typed configuration objects. |
| `data.py` | Dataset discovery and loading from single `.npy`/`.npz` files or folders containing many `.npy`/`.npz` files. |
| `preprocessing.py` | Scaling, filtering, binary segmentation, multiphase segmentation, and conversion from multichannel phase encodings. |
| `slicing.py` | 2D/3D slice extraction and orientation handling. |
| `descriptors.py` | Porosity/phase fractions and structural descriptors. |
| `visualization.py` | Histograms, random grids, phase-fraction boxplots, and descriptor plots. |
| `vtk_io.py` | Legacy ASCII VTK export and optional ParaView rendering dispatch. |
| `pipeline.py` | Orchestrates the full analysis run from config to saved outputs. |
| `cli.py` | Command-line entry point. |
| `scripts/paraview_render.py` | ParaView-only rendering script adapted from the original VTK renderer. |

## Data model

Each dataset is represented by a named entry in the config. Dataset names are not hard-coded. A run may compare one, two, four, or any number of datasets.

Input sources may be:

1. a single `.npy` file;
2. a single `.npz` file with optional `npz_key`;
3. a folder containing many `.npy` and/or `.npz` files, concatenated over the sample axis.

The loader normalizes arrays into one of these internal layouts:

- unchanneled 2D: `(N, H, W)`;
- unchanneled 3D: `(N, H, W, D)`;
- channeled 2D: `(N, C, H, W)`;
- channeled 3D: `(N, C, H, W, D)`.

## Segmentation model

The segmentation block is explicit and can be defined globally or overridden per dataset.

Supported modes:

1. `binary`: threshold-based pore/solid labels.
2. `multiphase`: equal-width phase bins or user-specified checkpoints.
3. `from_channels`: converts phase channels to labels.
4. `none`: assumes the input is already labeled.

For the requested three-phase/two-channel case, `from_channels` with `truncated_one_hot` maps:

- `[1, 0] -> phase 0`;
- `[0, 1] -> phase 1`;
- `[0, 0] -> implicit phase 2`.

## Filtering model

Each dataset can define an ordered list of filters. Every filter may have parameters and a `times` field. Implemented filters are:

- `mean` / `uniform` / `box`;
- `median`;
- `gaussian`;
- `erosion` / `binary_erosion`;
- `dilation` / `binary_dilation`;
- `opening` / `binary_opening`;
- `closing` / `binary_closing`.

## Descriptor registry

Descriptors are requested through the YAML list `descriptors`. Implemented descriptors are:

- `phase_fractions` / `porosity`;
- `two_point` / `two_point_correlation` / `tpc`;
- `chord_length`;
- `lineal_path`;
- `pore_size` / `pore_size_distribution` / `psd`;
- `minkowski_basic`.

The descriptor functions accept per-descriptor parameters such as phase label, bin count, orientations, number of slices per 3D volume, and sample limits.

## 3D-specific behavior retained and improved

The latest 3D script behavior is retained in three places:

1. orientation-based analysis over `xy`, `xz`, and `yz` planes;
2. common-bin chord-length plotting to avoid inconsistent x-axes between datasets;
3. legacy VTK export compatible with the ParaView rendering workflow.

The new implementation improves this by making dataset names dynamic, making descriptor selection config-driven, exposing VTK export through config, and avoiding hard-coded GT/WGAN/DDPM/FM assumptions.

## Test status

The package includes smoke tests for:

- truncated one-hot multiphase channel conversion;
- 2D pipeline execution on synthetic data;
- 3D folder loading, descriptor execution, and VTK export on synthetic data.

The tests passed in the build environment.


## Additional normalization modes

Segmentation supports dataset-level z-score normalization through `scale_mode: zscore` or `scale_mode: normalize`, and per-sample z-score normalization through `scale_mode: sample_zscore`. These modes standardize values before thresholding and are useful when generated datasets have different raw intensity ranges.
