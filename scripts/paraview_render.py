#!/usr/bin/env pvpython
"""Batch-render legacy VTK volumes with ParaView.

This script is intentionally kept outside the core package because it must be
executed with `pvpython`, not regular Python. It preserves the clean volume
rendering behavior of the original `new_vtk.py` while exposing CLI options.
"""

from __future__ import annotations
import argparse
import os
from paraview.simple import *  # type: ignore

paraview.simple._DisableFirstRenderCameraReset()


def render_vtk_and_save_screenshot(vtk_path, out_path, image_resolution=(720, 720)):
    reader = LegacyVTKReader(registrationName=os.path.basename(vtk_path), FileNames=[vtk_path])
    SetActiveSource(reader)
    view = GetActiveViewOrCreate("RenderView")
    display = Show(reader, view, "UniformGridRepresentation")

    display.Representation = "Outline"
    display.ColorArrayName = ["POINTS", ""]
    display.PointSize = 2.0
    display.ScaleFactor = 6.3
    display.DataAxesGrid = "GridAxesRepresentation"
    display.PolarAxes = "PolarAxesRepresentation"
    display.SliceFunction = "Plane"
    display.SliceFunction.Origin = [31.5, 31.5, 31.5]
    display.SliceFunction.Normal = [1.0, 0.0, 0.0]
    display.SliceMode = "XY Plane"
    display.Slice = 31

    view.CameraPosition = [-107.14506934120007, 135.1746175693636, 151.7773768625782]
    view.CameraFocalPoint = [31.5, 31.5, 31.5]
    view.CameraViewUp = [0.37482314643081116, 0.8706912212195761, -0.3184405850246952]
    view.CameraParallelScale = 54.559600438419636

    ColorBy(display, ("POINTS", "volume"))
    display.RescaleTransferFunctionToDataRange(True, True)
    display.SetRepresentationType("Volume")
    display.RescaleTransferFunctionToDataRange(True, False)

    tf2d = GetTransferFunction2D("volume")
    tf2d.Range = [0.0, 255.0, 0.0, 1.0]
    lut = GetColorTransferFunction("volume")
    lut.RGBPoints = [0.0, 1.0, 1.0, 1.0, 255.0, 0.0, 0.0, 0.0]
    pwf = GetOpacityTransferFunction("volume")
    pwf.Points = [0.0, 1.0, 0.5, 0.0, 255.0, 1.0, 0.5, 0.0]

    SaveScreenshot(
        out_path,
        view,
        ImageResolution=list(image_resolution),
        FontScaling="Scale fonts proportionally",
        TransparentBackground=1,
        CompressionLevel="5",
        MetaData=["Application", "ParaView"],
    )
    Delete(reader)
    del reader


def main():
    parser = argparse.ArgumentParser(description="Batch render legacy VTK files to PNG screenshots.")
    parser.add_argument("--folder", required=True, help="Folder containing .vtk files")
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    folder = os.path.abspath(args.folder)
    if not os.path.isdir(folder):
        raise ValueError(f"Folder does not exist: {folder}")
    out_dir = os.path.join(folder, "img")
    os.makedirs(out_dir, exist_ok=True)
    vtk_files = sorted(f for f in os.listdir(folder) if f.lower().endswith(".vtk"))
    print(f"Found {len(vtk_files)} VTK files.")
    for fname in vtk_files:
        render_vtk_and_save_screenshot(
            os.path.join(folder, fname),
            os.path.join(out_dir, os.path.splitext(fname)[0] + ".png"),
            image_resolution=(args.width, args.height),
        )
    print("Done")


if __name__ == "__main__":
    main()
