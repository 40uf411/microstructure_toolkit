from __future__ import annotations

import argparse
from pathlib import Path
from .config import load_config
from .pipeline import run_pipeline


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run configurable 2D/3D microstructure analysis.")
    parser.add_argument("config", type=str, help="Path to YAML config file")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    result = run_pipeline(cfg)
    print(f"Done. Results written to: {Path(result['outdir']).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
