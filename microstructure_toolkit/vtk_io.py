from __future__ import annotations

from pathlib import Path
import subprocess
import numpy as np


def write_legacy_vtk_volume(volume: np.ndarray, file_path: str | Path, spacing=(1.0, 1.0, 1.0), scalar_name: str = "volume") -> Path:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vol = np.asarray(volume)
    if vol.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {vol.shape}")
    nx, ny, nz = vol.shape
    flat = vol.astype(np.float32, copy=False).ravel(order="F")
    header = [
        "# vtk DataFile Version 3.0",
        path.stem,
        "ASCII",
        "DATASET STRUCTURED_POINTS",
        f"DIMENSIONS {nx} {ny} {nz}",
        "ORIGIN 0 0 0",
        f"SPACING {float(spacing[0])} {float(spacing[1])} {float(spacing[2])}",
        f"POINT_DATA {nx * ny * nz}",
        f"SCALARS {scalar_name} float 1",
        "LOOKUP_TABLE default",
    ]
    with path.open("w", encoding="utf-8") as f:
        f.write("\n".join(header) + "\n")
        for i in range(0, flat.size, 9):
            f.write(" ".join(f"{v:.6g}" for v in flat[i:i + 9]) + "\n")
    return path


def labels_to_vtk_uint8(labels: np.ndarray, num_phases: int | None = None) -> np.ndarray:
    lab = np.asarray(labels)
    if num_phases is None:
        num_phases = int(lab.max()) + 1 if lab.size else 1
    scale = 255.0 / max(1, int(num_phases) - 1)
    return np.clip(np.rint(lab.astype(np.float32) * scale), 0, 255).astype(np.uint8)


def save_samples_as_vtk(samples: np.ndarray, outdir: str | Path, prefix: str, spacing=(1.0, 1.0, 1.0), max_samples: int = 10, num_phases: int | None = None) -> Path:
    arr = np.asarray(samples)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4:
        raise ValueError(f"Expected (N,H,W,D) or (H,W,D), got {arr.shape}")
    vtk_dir = Path(outdir) / "vtk"
    vtk_dir.mkdir(parents=True, exist_ok=True)
    n = arr.shape[0] if max_samples == 0 else min(int(max_samples), arr.shape[0])
    encoded = labels_to_vtk_uint8(arr[:n], num_phases)
    for i, vol in enumerate(encoded):
        write_legacy_vtk_volume(vol, vtk_dir / f"{prefix}_{i:04d}.vtk", spacing=spacing)
    return vtk_dir


def render_vtk_folder(vtk_dir: str | Path, script_path: str | Path | None = None, pvpython: str = "pvpython") -> None:
    vtk_dir = Path(vtk_dir)
    if script_path is None:
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "paraview_render.py"
    cmd = [pvpython, str(script_path), "--folder", str(vtk_dir)]
    subprocess.run(cmd, check=True)
