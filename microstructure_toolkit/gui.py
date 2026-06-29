from __future__ import annotations

"""Tkinter desktop GUI for building configs and running the microstructure pipeline.

The GUI deliberately uses only the Python standard-library GUI stack so it can run
without PyQt/PySide installation. It writes the same YAML schema consumed by the
command-line pipeline and can also run that pipeline directly in a worker thread.
"""

from dataclasses import asdict
from pathlib import Path
import io
import queue
import sys
import threading
import traceback
from typing import Any

import tkinter as tk
from tkinter import filedialog, messagebox, colorchooser
from tkinter import ttk

import yaml

from .config import (
    DatasetConfig,
    LoaderConfig,
    OutputConfig,
    PipelineConfig,
    SegmentationConfig,
    load_config,
)
from .pipeline import run_pipeline


FILTER_PRESETS = {
    "median": {"size": 3, "times": 1},
    "mean": {"size": 3, "times": 1},
    "gaussian": {"sigma": 1.0, "times": 1},
    "erosion": {"iterations": 1, "times": 1},
    "dilation": {"iterations": 1, "times": 1},
    "opening": {"iterations": 1, "times": 1},
    "closing": {"iterations": 1, "times": 1},
}

DESCRIPTOR_PRESETS = {
    "phase_fractions": {},
    "two_point": {"phase": 0, "bins": 50, "orientations": ["xy", "xz", "yz"], "n_slices": 3},
    "chord_length": {"phase": 0, "bins": 32, "orientations": ["xy", "xz", "yz"], "n_slices": 5},
    "lineal_path": {"phase": 0, "max_length": 32, "orientations": ["xy", "xz", "yz"], "n_slices": 5},
    "pore_size": {"phase": 0, "bins": 32, "max_samples": 5},
    "minkowski": {"phase": 0, "radii": [0, 1, 2, 3]},
    "diversity_diagnosis": {
        "gt_dataset": "GT",
        "phases": [0],
        "radii": [2, 4, 8, 16, 32],
        "orientations": ["xy", "xz", "yz"],
        "min_samples": 100,
        "bins": 80,
        "n_slices": 5,
        "std_ratio_threshold": 0.5,
        "required_fraction": 0.75,
    },
    "grayscale_structural_spread": {
        "gt_dataset": "GT",
        "low_pct": 1.0,
        "high_pct": 99.0,
        "min_samples": 100,
        "max_r": 32,
        "radii": [2, 4, 8, 16, 32],
        "std_ratio_threshold": 0.5,
        "required_fraction": 0.75,
    },
}

METHODS = ["none", "binary", "multiphase", "from_channels"]
SCALE_MODES = ["auto", "uint8", "tanh", "unit", "minmax", "zscore", "normalize", "sample_zscore", "none"]
CHANNEL_AXES = ["auto", "none", "0", "1", "2", "3", "4"]
SAMPLE_AXES = ["0", "1", "2", "3", "4", "none"]
CHANNEL_STRATEGIES = ["truncated_one_hot", "threshold", "argmax"]


def _none_if_blank(value: str) -> str | None:
    value = value.strip()
    return None if value == "" or value.lower() in {"none", "null"} else value


def _int_or_none(value: str) -> int | None:
    value = value.strip()
    if value == "" or value.lower() in {"none", "null"}:
        return None
    return int(value)


def _axis_value(value: str) -> int | str | None:
    value = value.strip().lower()
    if value in {"", "none", "null"}:
        return None
    if value == "auto":
        return "auto"
    return int(value)


def _float_or_none(value: str) -> float | None:
    value = value.strip()
    if value == "" or value.lower() in {"none", "null"}:
        return None
    return float(value)


def _bool_var(value: bool) -> tk.BooleanVar:
    v = tk.BooleanVar()
    v.set(bool(value))
    return v


def _parse_scalar_list(value: str) -> list[Any] | None:
    value = value.strip()
    if not value or value.lower() in {"none", "null"}:
        return None
    parsed = yaml.safe_load(value)
    if parsed is None:
        return None
    if not isinstance(parsed, list):
        raise ValueError("Expected a list, for example [0.0, 0.33, 0.66, 1.0]")
    return parsed


def _dump_yaml(data: Any) -> str:
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=False)


def _clean_dict(obj: Any) -> Any:
    """Drop None values recursively but preserve False, 0, and empty lists where meaningful."""
    if isinstance(obj, dict):
        return {k: _clean_dict(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_clean_dict(v) for v in obj]
    return obj


def config_to_dict(cfg: PipelineConfig) -> dict[str, Any]:
    return _clean_dict(asdict(cfg))


class TextRedirector(io.TextIOBase):
    def __init__(self, log_queue: queue.Queue[str], prefix: str = ""):
        self.log_queue = log_queue
        self.prefix = prefix

    def write(self, s: str) -> int:
        if s:
            self.log_queue.put(self.prefix + s)
        return len(s)

    def flush(self) -> None:  # pragma: no cover - no-op for queue target
        pass


class ScrollableFrame(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.inner.bind("<Configure>", lambda event: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.window = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")
        self.canvas.bind("<Configure>", self._resize_inner)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _resize_inner(self, event):
        self.canvas.itemconfigure(self.window, width=event.width)

    def _on_mousewheel(self, event):
        try:
            if self.winfo_containing(event.x_root, event.y_root) is not None:
                self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        except Exception:
            pass


class KeyValueEditor(tk.Toplevel):
    def __init__(self, parent, title: str, item: dict[str, Any], presets: dict[str, dict[str, Any]]):
        super().__init__(parent)
        self.title(title)
        self.geometry("560x440")
        self.transient(parent)
        self.grab_set()
        self.result: dict[str, Any] | None = None
        self.presets = presets

        ttk.Label(self, text="Name/type").pack(anchor="w", padx=10, pady=(10, 2))
        self.name_var = tk.StringVar(value=str(item.get("name") or item.get("type") or next(iter(presets))))
        self.name_combo = ttk.Combobox(self, textvariable=self.name_var, values=list(presets), state="normal")
        self.name_combo.pack(fill="x", padx=10)
        self.name_combo.bind("<<ComboboxSelected>>", self._load_preset)

        ttk.Label(self, text="Parameters as YAML mapping. Include times here for filters if needed.").pack(anchor="w", padx=10, pady=(10, 2))
        self.text = tk.Text(self, height=14, wrap="none")
        self.text.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        params = {k: v for k, v in item.items() if k not in {"name", "type"}}
        if not params and self.name_var.get() in presets:
            params = presets[self.name_var.get()].copy()
        self.text.insert("1.0", _dump_yaml(params).strip() or "{}")

        row = ttk.Frame(self)
        row.pack(fill="x", padx=10, pady=(0, 10))
        ttk.Button(row, text="Use preset", command=self._load_preset).pack(side="left")
        ttk.Button(row, text="Cancel", command=self.destroy).pack(side="right")
        ttk.Button(row, text="OK", command=self._accept).pack(side="right", padx=(0, 8))

    def _load_preset(self, *_):
        name = self.name_var.get().strip()
        preset = self.presets.get(name, {})
        self.text.delete("1.0", "end")
        self.text.insert("1.0", _dump_yaml(preset).strip() or "{}")

    def _accept(self):
        try:
            name = self.name_var.get().strip()
            if not name:
                raise ValueError("Name/type cannot be empty")
            params = yaml.safe_load(self.text.get("1.0", "end"))
            if params is None:
                params = {}
            if not isinstance(params, dict):
                raise ValueError("Parameters must be a YAML mapping")
            self.result = {"name": name, **params}
            self.destroy()
        except Exception as exc:
            messagebox.showerror("Invalid item", str(exc), parent=self)


class DatasetEditor(tk.Toplevel):
    def __init__(self, parent, dataset: dict[str, Any] | None = None):
        super().__init__(parent)
        self.title("Dataset")
        self.geometry("760x680")
        self.transient(parent)
        self.grab_set()
        self.result: dict[str, Any] | None = None
        dataset = dataset or self._default_dataset()
        self.filters: list[dict[str, Any]] = [dict(f) for f in dataset.get("filters", [])]

        sf = ScrollableFrame(self)
        sf.pack(fill="both", expand=True)
        root = sf.inner

        general = ttk.LabelFrame(root, text="Dataset identity")
        general.pack(fill="x", padx=10, pady=8)
        self.name_var = tk.StringVar(value=dataset.get("name", "Dataset"))
        self.color_var = tk.StringVar(value=dataset.get("color", ""))
        self.role_var = tk.StringVar(value=dataset.get("role", ""))
        self._entry(general, "Name", self.name_var, row=0, required=True)
        self._entry(general, "Color", self.color_var, row=1)
        ttk.Button(general, text="Choose", command=self._choose_color).grid(row=1, column=2, padx=4, pady=4)
        self._entry(general, "Role", self.role_var, row=2)

        loader = dataset.get("loader", {})
        lf = ttk.LabelFrame(root, text="Loader")
        lf.pack(fill="x", padx=10, pady=8)
        self.path_var = tk.StringVar(value=loader.get("path", ""))
        self.pattern_var = tk.StringVar(value=loader.get("pattern", "*.np*"))
        self.npz_key_var = tk.StringVar(value="" if loader.get("npz_key") is None else str(loader.get("npz_key")))
        self.sample_axis_var = tk.StringVar(value="none" if loader.get("sample_axis", 0) is None else str(loader.get("sample_axis", 0)))
        self.channel_axis_var = tk.StringVar(value="none" if loader.get("channel_axis", "auto") is None else str(loader.get("channel_axis", "auto")))
        self.max_samples_var = tk.StringVar(value="" if loader.get("max_samples") is None else str(loader.get("max_samples")))
        self.seed_var = tk.StringVar(value="" if loader.get("seed") is None else str(loader.get("seed")))
        self._entry(lf, "Path", self.path_var, row=0, required=True)
        ttk.Button(lf, text="File", command=self._browse_file).grid(row=0, column=2, padx=4, pady=4)
        ttk.Button(lf, text="Folder", command=self._browse_folder).grid(row=0, column=3, padx=4, pady=4)
        self._entry(lf, "Folder pattern", self.pattern_var, row=1)
        self._entry(lf, "NPZ key", self.npz_key_var, row=2)
        self._combo(lf, "Sample axis", self.sample_axis_var, SAMPLE_AXES, row=3)
        self._combo(lf, "Channel axis", self.channel_axis_var, CHANNEL_AXES, row=4)
        self._entry(lf, "Max samples", self.max_samples_var, row=5)
        self._entry(lf, "Dataset seed", self.seed_var, row=6)

        self.use_default_seg_var = tk.BooleanVar(value=dataset.get("segmentation") is None)
        seg_data = dataset.get("segmentation") or {}
        sf2 = ttk.LabelFrame(root, text="Segmentation override")
        sf2.pack(fill="x", padx=10, pady=8)
        ttk.Checkbutton(sf2, text="Use project default segmentation", variable=self.use_default_seg_var, command=self._toggle_segmentation).grid(row=0, column=0, columnspan=2, sticky="w", padx=4, pady=4)
        self.seg_method_var = tk.StringVar(value=seg_data.get("method", "binary"))
        self.seg_scale_var = tk.StringVar(value=seg_data.get("scale_mode", "auto"))
        self.seg_threshold_var = tk.StringVar(value=str(seg_data.get("threshold", 0.5)))
        self.seg_otsu_var = tk.BooleanVar(value=bool(seg_data.get("use_otsu", False)))
        self.seg_dark_var = tk.BooleanVar(value=bool(seg_data.get("pores_are_dark", True)))
        self.seg_pore_label_var = tk.StringVar(value=str(seg_data.get("pore_label", 0)))
        self.seg_num_phases_var = tk.StringVar(value=str(seg_data.get("num_phases", 2)))
        self.seg_checkpoints_var = tk.StringVar(value="" if seg_data.get("checkpoints") is None else str(seg_data.get("checkpoints")))
        self.seg_channel_strategy_var = tk.StringVar(value=seg_data.get("channel_strategy", "truncated_one_hot"))
        self.seg_channel_threshold_var = tk.StringVar(value=str(seg_data.get("channel_threshold", 0.5)))
        self.seg_implicit_var = tk.StringVar(value="" if seg_data.get("implicit_phase_label") is None else str(seg_data.get("implicit_phase_label")))

        self.seg_widgets: list[tk.Widget] = []
        self._combo(sf2, "Method", self.seg_method_var, METHODS, row=1, target=self.seg_widgets)
        self._combo(sf2, "Scale mode", self.seg_scale_var, SCALE_MODES, row=2, target=self.seg_widgets)
        self._entry(sf2, "Binary threshold", self.seg_threshold_var, row=3, target=self.seg_widgets)
        w = ttk.Checkbutton(sf2, text="Use Otsu", variable=self.seg_otsu_var)
        w.grid(row=4, column=1, sticky="w", padx=4, pady=4); self.seg_widgets.append(w)
        w = ttk.Checkbutton(sf2, text="Pores are dark", variable=self.seg_dark_var)
        w.grid(row=5, column=1, sticky="w", padx=4, pady=4); self.seg_widgets.append(w)
        self._entry(sf2, "Pore label", self.seg_pore_label_var, row=6, target=self.seg_widgets)
        self._entry(sf2, "Number of phases", self.seg_num_phases_var, row=7, target=self.seg_widgets)
        self._entry(sf2, "Checkpoints", self.seg_checkpoints_var, row=8, target=self.seg_widgets)
        self._combo(sf2, "Channel strategy", self.seg_channel_strategy_var, CHANNEL_STRATEGIES, row=9, target=self.seg_widgets)
        self._entry(sf2, "Channel threshold", self.seg_channel_threshold_var, row=10, target=self.seg_widgets)
        self._entry(sf2, "Implicit phase label", self.seg_implicit_var, row=11, target=self.seg_widgets)

        ff = ttk.LabelFrame(root, text="Filters for this dataset")
        ff.pack(fill="both", expand=True, padx=10, pady=8)
        self.filter_list = tk.Listbox(ff, height=7)
        self.filter_list.pack(side="left", fill="both", expand=True, padx=(4, 0), pady=4)
        btns = ttk.Frame(ff)
        btns.pack(side="left", fill="y", padx=4, pady=4)
        ttk.Button(btns, text="Add", command=self._add_filter).pack(fill="x", pady=2)
        ttk.Button(btns, text="Edit", command=self._edit_filter).pack(fill="x", pady=2)
        ttk.Button(btns, text="Remove", command=self._remove_filter).pack(fill="x", pady=2)
        ttk.Button(btns, text="Up", command=lambda: self._move_filter(-1)).pack(fill="x", pady=2)
        ttk.Button(btns, text="Down", command=lambda: self._move_filter(1)).pack(fill="x", pady=2)
        self._refresh_filters()

        bottom = ttk.Frame(self)
        bottom.pack(fill="x", padx=10, pady=10)
        ttk.Button(bottom, text="Cancel", command=self.destroy).pack(side="right")
        ttk.Button(bottom, text="OK", command=self._accept).pack(side="right", padx=(0, 8))
        self._toggle_segmentation()

    @staticmethod
    def _default_dataset() -> dict[str, Any]:
        return {
            "name": "Dataset",
            "loader": {"path": "", "pattern": "*.np*", "sample_axis": 0, "channel_axis": "auto"},
            "filters": [],
        }

    def _entry(self, parent, label: str, variable: tk.StringVar, row: int, required: bool = False, target: list[tk.Widget] | None = None):
        lab = ttk.Label(parent, text=label + (" *" if required else ""))
        ent = ttk.Entry(parent, textvariable=variable)
        lab.grid(row=row, column=0, sticky="w", padx=4, pady=4)
        ent.grid(row=row, column=1, sticky="ew", padx=4, pady=4)
        parent.columnconfigure(1, weight=1)
        if target is not None:
            target.extend([lab, ent])

    def _combo(self, parent, label: str, variable: tk.StringVar, values: list[str], row: int, target: list[tk.Widget] | None = None):
        lab = ttk.Label(parent, text=label)
        combo = ttk.Combobox(parent, textvariable=variable, values=values, state="normal")
        lab.grid(row=row, column=0, sticky="w", padx=4, pady=4)
        combo.grid(row=row, column=1, sticky="ew", padx=4, pady=4)
        parent.columnconfigure(1, weight=1)
        if target is not None:
            target.extend([lab, combo])

    def _choose_color(self):
        chosen = colorchooser.askcolor(color=self.color_var.get() or None, parent=self)
        if chosen and chosen[1]:
            self.color_var.set(chosen[1])

    def _browse_file(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[("NumPy files", "*.npy *.npz"), ("All files", "*.*")])
        if path:
            self.path_var.set(path)

    def _browse_folder(self):
        path = filedialog.askdirectory(parent=self)
        if path:
            self.path_var.set(path)

    def _toggle_segmentation(self):
        state = "disabled" if self.use_default_seg_var.get() else "normal"
        for w in self.seg_widgets:
            try:
                w.configure(state=state)
            except tk.TclError:
                pass

    def _refresh_filters(self):
        self.filter_list.delete(0, "end")
        for i, f in enumerate(self.filters):
            params = {k: v for k, v in f.items() if k != "name"}
            self.filter_list.insert("end", f"{i + 1}. {f.get('name', '?')} {params}")

    def _selected_filter_index(self) -> int | None:
        sel = self.filter_list.curselection()
        return int(sel[0]) if sel else None

    def _add_filter(self):
        editor = KeyValueEditor(self, "Add filter", {"name": "median", **FILTER_PRESETS["median"]}, FILTER_PRESETS)
        self.wait_window(editor)
        if editor.result is not None:
            self.filters.append(editor.result)
            self._refresh_filters()

    def _edit_filter(self):
        idx = self._selected_filter_index()
        if idx is None:
            return
        editor = KeyValueEditor(self, "Edit filter", self.filters[idx], FILTER_PRESETS)
        self.wait_window(editor)
        if editor.result is not None:
            self.filters[idx] = editor.result
            self._refresh_filters()

    def _remove_filter(self):
        idx = self._selected_filter_index()
        if idx is not None:
            self.filters.pop(idx)
            self._refresh_filters()

    def _move_filter(self, delta: int):
        idx = self._selected_filter_index()
        if idx is None:
            return
        new = idx + delta
        if 0 <= new < len(self.filters):
            self.filters[idx], self.filters[new] = self.filters[new], self.filters[idx]
            self._refresh_filters()
            self.filter_list.selection_set(new)

    def _segmentation_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "method": self.seg_method_var.get().strip(),
            "scale_mode": self.seg_scale_var.get().strip(),
            "threshold": float(self.seg_threshold_var.get()),
            "use_otsu": bool(self.seg_otsu_var.get()),
            "pores_are_dark": bool(self.seg_dark_var.get()),
            "pore_label": int(self.seg_pore_label_var.get()),
            "num_phases": int(self.seg_num_phases_var.get()),
            "checkpoints": _parse_scalar_list(self.seg_checkpoints_var.get()),
            "channel_strategy": self.seg_channel_strategy_var.get().strip(),
            "channel_threshold": float(self.seg_channel_threshold_var.get()),
            "implicit_phase_label": _int_or_none(self.seg_implicit_var.get()),
        }
        return _clean_dict(d)

    def _accept(self):
        try:
            name = self.name_var.get().strip()
            path = self.path_var.get().strip()
            if not name:
                raise ValueError("Dataset name is required")
            if not path:
                raise ValueError("Dataset path is required")
            dataset: dict[str, Any] = {
                "name": name,
                "loader": {
                    "path": path,
                    "npz_key": _none_if_blank(self.npz_key_var.get()),
                    "pattern": self.pattern_var.get().strip() or "*.np*",
                    "sample_axis": _axis_value(self.sample_axis_var.get()),
                    "channel_axis": _axis_value(self.channel_axis_var.get()),
                    "max_samples": _int_or_none(self.max_samples_var.get()),
                    "seed": _int_or_none(self.seed_var.get()),
                },
                "filters": self.filters,
                "color": _none_if_blank(self.color_var.get()),
                "role": _none_if_blank(self.role_var.get()),
            }
            if not self.use_default_seg_var.get():
                dataset["segmentation"] = self._segmentation_dict()
            self.result = _clean_dict(dataset)
            self.destroy()
        except Exception as exc:
            messagebox.showerror("Invalid dataset", str(exc), parent=self)


class ConfigBuilderApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Microstructure Toolkit Config Builder")
        self.geometry("1120x760")
        self.minsize(980, 680)
        self.datasets: list[dict[str, Any]] = []
        self.descriptors: list[dict[str, Any]] = [
            {"name": "phase_fractions"},
            {"name": "two_point", **DESCRIPTOR_PRESETS["two_point"]},
            {"name": "chord_length", **DESCRIPTOR_PRESETS["chord_length"]},
            {"name": "lineal_path", **DESCRIPTOR_PRESETS["lineal_path"]},
            {"name": "pore_size", **DESCRIPTOR_PRESETS["pore_size"]},
        ]
        self.run_queue: queue.Queue[str] = queue.Queue()
        self.worker: threading.Thread | None = None
        self._build_ui()
        self._refresh_datasets()
        self._refresh_descriptors()
        self.after(100, self._drain_log_queue)

    def _build_ui(self):
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=8)
        self.project_tab = ttk.Frame(self.notebook)
        self.datasets_tab = ttk.Frame(self.notebook)
        self.desc_tab = ttk.Frame(self.notebook)
        self.output_tab = ttk.Frame(self.notebook)
        self.yaml_tab = ttk.Frame(self.notebook)
        self.run_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.project_tab, text="Project")
        self.notebook.add(self.datasets_tab, text="Datasets")
        self.notebook.add(self.desc_tab, text="Descriptors")
        self.notebook.add(self.output_tab, text="Output")
        self.notebook.add(self.yaml_tab, text="YAML preview")
        self.notebook.add(self.run_tab, text="Run")

        self._build_project_tab()
        self._build_datasets_tab()
        self._build_descriptors_tab()
        self._build_output_tab()
        self._build_yaml_tab()
        self._build_run_tab()

        bottom = ttk.Frame(self)
        bottom.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Button(bottom, text="Load YAML", command=self.load_yaml).pack(side="left")
        ttk.Button(bottom, text="Save YAML", command=self.save_yaml).pack(side="left", padx=6)
        ttk.Button(bottom, text="Refresh preview", command=self.refresh_yaml_preview).pack(side="left")
        ttk.Button(bottom, text="Run pipeline", command=self.run_pipeline_from_gui).pack(side="right")

    def _build_project_tab(self):
        frame = ttk.LabelFrame(self.project_tab, text="Global settings")
        frame.pack(fill="x", padx=12, pady=12)
        self.dimension_var = tk.StringVar(value="auto")
        self.seed_var = tk.StringVar(value="0")
        self._combo(frame, "Dimension", self.dimension_var, ["auto", "2", "3"], row=0)
        self._entry(frame, "Seed", self.seed_var, row=1)

        seg = ttk.LabelFrame(self.project_tab, text="Default segmentation")
        seg.pack(fill="x", padx=12, pady=12)
        self.def_method_var = tk.StringVar(value="binary")
        self.def_scale_var = tk.StringVar(value="auto")
        self.def_threshold_var = tk.StringVar(value="0.5")
        self.def_otsu_var = tk.BooleanVar(value=False)
        self.def_dark_var = tk.BooleanVar(value=True)
        self.def_pore_label_var = tk.StringVar(value="0")
        self.def_num_phases_var = tk.StringVar(value="2")
        self.def_checkpoints_var = tk.StringVar(value="")
        self.def_channel_strategy_var = tk.StringVar(value="truncated_one_hot")
        self.def_channel_threshold_var = tk.StringVar(value="0.5")
        self.def_implicit_var = tk.StringVar(value="")
        self._combo(seg, "Method", self.def_method_var, METHODS, row=0)
        self._combo(seg, "Scale mode", self.def_scale_var, SCALE_MODES, row=1)
        self._entry(seg, "Binary threshold", self.def_threshold_var, row=2)
        ttk.Checkbutton(seg, text="Use Otsu", variable=self.def_otsu_var).grid(row=3, column=1, sticky="w", padx=4, pady=4)
        ttk.Checkbutton(seg, text="Pores are dark", variable=self.def_dark_var).grid(row=4, column=1, sticky="w", padx=4, pady=4)
        self._entry(seg, "Pore label", self.def_pore_label_var, row=5)
        self._entry(seg, "Number of phases", self.def_num_phases_var, row=6)
        self._entry(seg, "Checkpoints", self.def_checkpoints_var, row=7)
        self._combo(seg, "Channel strategy", self.def_channel_strategy_var, CHANNEL_STRATEGIES, row=8)
        self._entry(seg, "Channel threshold", self.def_channel_threshold_var, row=9)
        self._entry(seg, "Implicit phase label", self.def_implicit_var, row=10)

    def _build_datasets_tab(self):
        main = ttk.Frame(self.datasets_tab)
        main.pack(fill="both", expand=True, padx=12, pady=12)
        self.dataset_list = tk.Listbox(main, height=18)
        self.dataset_list.pack(side="left", fill="both", expand=True)
        btns = ttk.Frame(main)
        btns.pack(side="left", fill="y", padx=8)
        ttk.Button(btns, text="Add", command=self.add_dataset).pack(fill="x", pady=2)
        ttk.Button(btns, text="Edit", command=self.edit_dataset).pack(fill="x", pady=2)
        ttk.Button(btns, text="Duplicate", command=self.duplicate_dataset).pack(fill="x", pady=2)
        ttk.Button(btns, text="Remove", command=self.remove_dataset).pack(fill="x", pady=2)
        ttk.Button(btns, text="Up", command=lambda: self.move_dataset(-1)).pack(fill="x", pady=2)
        ttk.Button(btns, text="Down", command=lambda: self.move_dataset(1)).pack(fill="x", pady=2)
        hint = ttk.Label(self.datasets_tab, text="Each dataset can point to one .npy/.npz file or a folder of .npy/.npz files. Each dataset has its own ordered filter list.")
        hint.pack(fill="x", padx=12, pady=(0, 12))

    def _build_descriptors_tab(self):
        main = ttk.Frame(self.desc_tab)
        main.pack(fill="both", expand=True, padx=12, pady=12)
        self.desc_list = tk.Listbox(main, height=18)
        self.desc_list.pack(side="left", fill="both", expand=True)
        btns = ttk.Frame(main)
        btns.pack(side="left", fill="y", padx=8)
        ttk.Button(btns, text="Add", command=self.add_descriptor).pack(fill="x", pady=2)
        ttk.Button(btns, text="Edit", command=self.edit_descriptor).pack(fill="x", pady=2)
        ttk.Button(btns, text="Remove", command=self.remove_descriptor).pack(fill="x", pady=2)
        ttk.Button(btns, text="Up", command=lambda: self.move_descriptor(-1)).pack(fill="x", pady=2)
        ttk.Button(btns, text="Down", command=lambda: self.move_descriptor(1)).pack(fill="x", pady=2)

    def _build_output_tab(self):
        frame = ttk.LabelFrame(self.output_tab, text="Output")
        frame.pack(fill="x", padx=12, pady=12)
        self.outdir_var = tk.StringVar(value="./microstructure_results")
        self.grid_rows_var = tk.StringVar(value="4")
        self.grid_cols_var = tk.StringVar(value="4")
        self.dpi_var = tk.StringVar(value="300")
        self.max_vtk_var = tk.StringVar(value="10")
        self.save_raw_var = tk.BooleanVar(value=True)
        self.save_seg_var = tk.BooleanVar(value=True)
        self.save_hist_var = tk.BooleanVar(value=True)
        self.save_desc_plots_var = tk.BooleanVar(value=True)
        self.save_tables_var = tk.BooleanVar(value=True)
        self.save_vtk_var = tk.BooleanVar(value=False)
        self.render_vtk_var = tk.BooleanVar(value=False)
        self._entry(frame, "Output directory", self.outdir_var, row=0)
        ttk.Button(frame, text="Browse", command=self._browse_outdir).grid(row=0, column=2, padx=4, pady=4)
        self._entry(frame, "Grid rows", self.grid_rows_var, row=1)
        self._entry(frame, "Grid cols", self.grid_cols_var, row=2)
        self._entry(frame, "DPI", self.dpi_var, row=3)
        self._entry(frame, "Max VTK samples", self.max_vtk_var, row=4)
        checks = [
            ("Save raw image grids", self.save_raw_var),
            ("Save segmented image grids", self.save_seg_var),
            ("Save histograms", self.save_hist_var),
            ("Save descriptor plots", self.save_desc_plots_var),
            ("Save CSV tables", self.save_tables_var),
            ("Save 3D VTK", self.save_vtk_var),
            ("Render VTK using pvpython", self.render_vtk_var),
        ]
        for i, (text, var) in enumerate(checks, start=5):
            ttk.Checkbutton(frame, text=text, variable=var).grid(row=i, column=1, sticky="w", padx=4, pady=4)

    def _build_yaml_tab(self):
        self.yaml_text = tk.Text(self.yaml_tab, wrap="none")
        self.yaml_text.pack(fill="both", expand=True, padx=12, pady=12)

    def _build_run_tab(self):
        self.log_text = tk.Text(self.run_tab, wrap="word", state="disabled")
        self.log_text.pack(fill="both", expand=True, padx=12, pady=12)

    def _entry(self, parent, label: str, variable: tk.StringVar, row: int):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=4, pady=4)
        parent.columnconfigure(1, weight=1)

    def _combo(self, parent, label: str, variable: tk.StringVar, values: list[str], row: int):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=4)
        ttk.Combobox(parent, textvariable=variable, values=values, state="normal").grid(row=row, column=1, sticky="ew", padx=4, pady=4)
        parent.columnconfigure(1, weight=1)

    def _browse_outdir(self):
        path = filedialog.askdirectory(parent=self)
        if path:
            self.outdir_var.set(path)

    def _refresh_datasets(self):
        self.dataset_list.delete(0, "end")
        for i, ds in enumerate(self.datasets):
            filters = ds.get("filters") or []
            seg = ds.get("segmentation", "default")
            seg_name = "default" if seg == "default" or seg is None else seg.get("method", "custom")
            self.dataset_list.insert("end", f"{i + 1}. {ds.get('name', '?')} | filters={len(filters)} | segmentation={seg_name} | {ds.get('loader', {}).get('path', '')}")

    def _refresh_descriptors(self):
        self.desc_list.delete(0, "end")
        for i, desc in enumerate(self.descriptors):
            params = {k: v for k, v in desc.items() if k != "name"}
            self.desc_list.insert("end", f"{i + 1}. {desc.get('name', '?')} {params}")

    def _selected_index(self, listbox: tk.Listbox) -> int | None:
        sel = listbox.curselection()
        return int(sel[0]) if sel else None

    def add_dataset(self):
        editor = DatasetEditor(self)
        self.wait_window(editor)
        if editor.result is not None:
            self.datasets.append(editor.result)
            self._refresh_datasets()

    def edit_dataset(self):
        idx = self._selected_index(self.dataset_list)
        if idx is None:
            return
        editor = DatasetEditor(self, self.datasets[idx])
        self.wait_window(editor)
        if editor.result is not None:
            self.datasets[idx] = editor.result
            self._refresh_datasets()

    def duplicate_dataset(self):
        idx = self._selected_index(self.dataset_list)
        if idx is None:
            return
        import copy
        ds = copy.deepcopy(self.datasets[idx])
        ds["name"] = f"{ds.get('name', 'Dataset')}_copy"
        self.datasets.insert(idx + 1, ds)
        self._refresh_datasets()

    def remove_dataset(self):
        idx = self._selected_index(self.dataset_list)
        if idx is not None:
            self.datasets.pop(idx)
            self._refresh_datasets()

    def move_dataset(self, delta: int):
        idx = self._selected_index(self.dataset_list)
        if idx is None:
            return
        new = idx + delta
        if 0 <= new < len(self.datasets):
            self.datasets[idx], self.datasets[new] = self.datasets[new], self.datasets[idx]
            self._refresh_datasets()
            self.dataset_list.selection_set(new)

    def add_descriptor(self):
        editor = KeyValueEditor(self, "Add descriptor", {"name": "two_point", **DESCRIPTOR_PRESETS["two_point"]}, DESCRIPTOR_PRESETS)
        self.wait_window(editor)
        if editor.result is not None:
            self.descriptors.append(editor.result)
            self._refresh_descriptors()

    def edit_descriptor(self):
        idx = self._selected_index(self.desc_list)
        if idx is None:
            return
        editor = KeyValueEditor(self, "Edit descriptor", self.descriptors[idx], DESCRIPTOR_PRESETS)
        self.wait_window(editor)
        if editor.result is not None:
            self.descriptors[idx] = editor.result
            self._refresh_descriptors()

    def remove_descriptor(self):
        idx = self._selected_index(self.desc_list)
        if idx is not None:
            self.descriptors.pop(idx)
            self._refresh_descriptors()

    def move_descriptor(self, delta: int):
        idx = self._selected_index(self.desc_list)
        if idx is None:
            return
        new = idx + delta
        if 0 <= new < len(self.descriptors):
            self.descriptors[idx], self.descriptors[new] = self.descriptors[new], self.descriptors[idx]
            self._refresh_descriptors()
            self.desc_list.selection_set(new)

    def _default_segmentation_dict(self) -> dict[str, Any]:
        return _clean_dict({
            "method": self.def_method_var.get().strip(),
            "scale_mode": self.def_scale_var.get().strip(),
            "threshold": float(self.def_threshold_var.get()),
            "use_otsu": bool(self.def_otsu_var.get()),
            "pores_are_dark": bool(self.def_dark_var.get()),
            "pore_label": int(self.def_pore_label_var.get()),
            "num_phases": int(self.def_num_phases_var.get()),
            "checkpoints": _parse_scalar_list(self.def_checkpoints_var.get()),
            "channel_strategy": self.def_channel_strategy_var.get().strip(),
            "channel_threshold": float(self.def_channel_threshold_var.get()),
            "implicit_phase_label": _int_or_none(self.def_implicit_var.get()),
        })

    def _output_dict(self) -> dict[str, Any]:
        return {
            "outdir": self.outdir_var.get().strip() or "./microstructure_results",
            "save_raw_images": bool(self.save_raw_var.get()),
            "save_segmented_images": bool(self.save_seg_var.get()),
            "save_histograms": bool(self.save_hist_var.get()),
            "save_descriptor_plots": bool(self.save_desc_plots_var.get()),
            "save_tables": bool(self.save_tables_var.get()),
            "save_vtk": bool(self.save_vtk_var.get()),
            "render_vtk": bool(self.render_vtk_var.get()),
            "grid_rows": int(self.grid_rows_var.get()),
            "grid_cols": int(self.grid_cols_var.get()),
            "dpi": int(self.dpi_var.get()),
            "max_vtk_samples": int(self.max_vtk_var.get()),
        }

    def build_config_dict(self) -> dict[str, Any]:
        dim_raw = self.dimension_var.get().strip().lower()
        dimension: int | str = "auto" if dim_raw == "auto" else int(dim_raw)
        data = {
            "dimension": dimension,
            "seed": int(self.seed_var.get()),
            "default_segmentation": self._default_segmentation_dict(),
            "datasets": self.datasets,
            "descriptors": self.descriptors,
            "output": self._output_dict(),
            "colors": {ds["name"]: ds["color"] for ds in self.datasets if ds.get("color")},
        }
        return _clean_dict(data)

    def build_pipeline_config(self) -> PipelineConfig:
        data = self.build_config_dict()
        # Round-trip through YAML loader so GUI and CLI use exactly the same validation path.
        tmp = Path(self.outdir_var.get().strip() or ".") / ".microstructure_gui_config_tmp.yaml"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(_dump_yaml(data), encoding="utf-8")
        try:
            return load_config(tmp)
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass

    def refresh_yaml_preview(self):
        try:
            text = _dump_yaml(self.build_config_dict())
            self.yaml_text.delete("1.0", "end")
            self.yaml_text.insert("1.0", text)
            self.notebook.select(self.yaml_tab)
        except Exception as exc:
            messagebox.showerror("Invalid configuration", str(exc), parent=self)

    def save_yaml(self):
        try:
            data = self.build_config_dict()
            path = filedialog.asksaveasfilename(parent=self, defaultextension=".yaml", filetypes=[("YAML files", "*.yaml *.yml"), ("All files", "*.*")])
            if path:
                Path(path).write_text(_dump_yaml(data), encoding="utf-8")
                self._log(f"Saved config: {path}\n")
        except Exception as exc:
            messagebox.showerror("Could not save config", str(exc), parent=self)

    def load_yaml(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[("YAML files", "*.yaml *.yml"), ("All files", "*.*")])
        if not path:
            return
        try:
            cfg = load_config(path)
            data = config_to_dict(cfg)
            self._load_config_dict(data)
            self._log(f"Loaded config: {path}\n")
        except Exception as exc:
            messagebox.showerror("Could not load config", str(exc), parent=self)

    def _load_config_dict(self, data: dict[str, Any]):
        self.dimension_var.set(str(data.get("dimension", "auto")))
        self.seed_var.set(str(data.get("seed", 0)))
        seg = data.get("default_segmentation", {})
        self.def_method_var.set(seg.get("method", "binary"))
        self.def_scale_var.set(seg.get("scale_mode", "auto"))
        self.def_threshold_var.set(str(seg.get("threshold", 0.5)))
        self.def_otsu_var.set(bool(seg.get("use_otsu", False)))
        self.def_dark_var.set(bool(seg.get("pores_are_dark", True)))
        self.def_pore_label_var.set(str(seg.get("pore_label", 0)))
        self.def_num_phases_var.set(str(seg.get("num_phases", 2)))
        self.def_checkpoints_var.set("" if seg.get("checkpoints") is None else str(seg.get("checkpoints")))
        self.def_channel_strategy_var.set(seg.get("channel_strategy", "truncated_one_hot"))
        self.def_channel_threshold_var.set(str(seg.get("channel_threshold", 0.5)))
        self.def_implicit_var.set("" if seg.get("implicit_phase_label") is None else str(seg.get("implicit_phase_label")))
        self.datasets = [dict(ds) for ds in data.get("datasets", [])]
        self.descriptors = [dict(d) for d in data.get("descriptors", [])]
        out = data.get("output", {})
        self.outdir_var.set(out.get("outdir", "./microstructure_results"))
        self.grid_rows_var.set(str(out.get("grid_rows", 4)))
        self.grid_cols_var.set(str(out.get("grid_cols", 4)))
        self.dpi_var.set(str(out.get("dpi", 300)))
        self.max_vtk_var.set(str(out.get("max_vtk_samples", 10)))
        self.save_raw_var.set(bool(out.get("save_raw_images", True)))
        self.save_seg_var.set(bool(out.get("save_segmented_images", True)))
        self.save_hist_var.set(bool(out.get("save_histograms", True)))
        self.save_desc_plots_var.set(bool(out.get("save_descriptor_plots", True)))
        self.save_tables_var.set(bool(out.get("save_tables", True)))
        self.save_vtk_var.set(bool(out.get("save_vtk", False)))
        self.render_vtk_var.set(bool(out.get("render_vtk", False)))
        self._refresh_datasets()
        self._refresh_descriptors()
        self.refresh_yaml_preview()

    def run_pipeline_from_gui(self):
        if self.worker and self.worker.is_alive():
            messagebox.showwarning("Pipeline already running", "A pipeline run is already in progress.", parent=self)
            return
        try:
            cfg = self.build_pipeline_config()
            if not cfg.datasets:
                raise ValueError("Add at least one dataset before running")
        except Exception as exc:
            messagebox.showerror("Invalid configuration", str(exc), parent=self)
            return
        self.notebook.select(self.run_tab)
        self._log("Starting pipeline...\n")
        self.worker = threading.Thread(target=self._run_worker, args=(cfg,), daemon=True)
        self.worker.start()

    def _run_worker(self, cfg: PipelineConfig):
        stdout_old, stderr_old = sys.stdout, sys.stderr
        sys.stdout = TextRedirector(self.run_queue)
        sys.stderr = TextRedirector(self.run_queue)
        try:
            result = run_pipeline(cfg)
            self.run_queue.put(f"\nDone. Results written to: {Path(result['outdir']).resolve()}\n")
        except Exception:
            self.run_queue.put("\nERROR:\n" + traceback.format_exc() + "\n")
        finally:
            sys.stdout = stdout_old
            sys.stderr = stderr_old

    def _log(self, text: str):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _drain_log_queue(self):
        while True:
            try:
                text = self.run_queue.get_nowait()
            except queue.Empty:
                break
            self._log(text)
        self.after(100, self._drain_log_queue)


def main() -> int:
    app = ConfigBuilderApp()
    app.mainloop()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
