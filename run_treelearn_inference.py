import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "input_files" / "new_08_07_2026_2" / "gs100i_2026-07-08-14-58-04_filter_map.laz"
TREELEARN_DIR = ROOT / "TreeLearn"
DEFAULT_WEIGHTS = TREELEARN_DIR / "data" / "model_weights" / "model_weights_20241213.pth"


def as_posix(path: Path) -> str:
    return path.resolve().as_posix()


def check_runtime(skip_cuda_check: bool) -> None:
    import torch
    import spconv.pytorch  # noqa: F401

    if not skip_cuda_check and not torch.cuda.is_available():
        raise RuntimeError("TreeLearn inference requires a CUDA-capable PyTorch runtime.")


def ensure_weights(weights_path: Path) -> None:
    if weights_path.exists():
        return

    cmd = [
        sys.executable,
        str(TREELEARN_DIR / "tree_learn" / "util" / "download.py"),
        "--dataset_name",
        "model_weights_20241213",
        "--root_folder",
        str(weights_path.parent),
    ]
    subprocess.run(cmd, cwd=TREELEARN_DIR, check=True)


def write_config(config_path: Path, forest_path: Path, weights_path: Path, args: argparse.Namespace) -> None:
    config = {
        "default_args": [
            "configs/_modular/sample_generation.yaml",
            "configs/_modular/model.yaml",
            "configs/_modular/grouping.yaml",
            "configs/_modular/dataset_test.yaml",
        ],
        "model": {
            "spatial_shape": [500, 500, 1000],
        },
        "forest_path": as_posix(forest_path),
        "pretrain": as_posix(weights_path),
        "fp16": True,
        "tile_generation": not args.reuse_tiles,
        "dataloader": {
            "batch_size": 1,
            "num_workers": args.num_workers,
        },
        "shape_cfg": {
            "outer_remove": args.outer_remove,
            "alpha": args.alpha,
            "buffer_size_to_determine_edge_trees": 0.3,
        },
        "save_cfg": {
            "save_formats": ["laz"],
            "save_treewise": not args.no_treewise,
            "save_pointwise": args.save_pointwise,
            "return_type": args.return_type,
            "results_dir": "results",
        },
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TreeLearn inference for a LAZ/LAS point cloud.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input .laz/.las/.npy/.npz/.txt point cloud.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "treelearn", help="Directory for TreeLearn run outputs.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="TreeLearn checkpoint path.")
    parser.add_argument("--reuse-tiles", action="store_true", help="Reuse already generated tiles in the run directory.")
    parser.add_argument("--return-type", choices=["original", "voxelized", "voxelized_and_filtered"], default="original")
    parser.add_argument("--outer-remove", type=float, default=None, help="Meters to crop from the point cloud edge.")
    parser.add_argument("--alpha", type=float, default=0.6, help="Alpha value for point cloud hull calculation.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers. 0 is the safest value on Windows.")
    parser.add_argument("--save-pointwise", action="store_true", help="Save pointwise network outputs.")
    parser.add_argument("--no-treewise", action="store_true", help="Do not save individual tree LAS files.")
    parser.add_argument("--skip-cuda-check", action="store_true", help="Let TreeLearn start even if CUDA is not detected.")
    args = parser.parse_args()

    input_path = args.input.resolve()
    if not input_path.exists():
        raise FileNotFoundError(input_path)

    check_runtime(args.skip_cuda_check)
    weights_path = args.weights.resolve()
    ensure_weights(weights_path)

    run_dir = args.output_dir.resolve() / input_path.stem
    forest_dir = run_dir / "forest"
    forest_dir.mkdir(parents=True, exist_ok=True)
    working_forest_path = forest_dir / input_path.name
    if not working_forest_path.exists() or working_forest_path.stat().st_size != input_path.stat().st_size:
        shutil.copy2(input_path, working_forest_path)

    config_path = run_dir / "pipeline_config.yaml"
    write_config(config_path, working_forest_path, weights_path, args)

    cmd = [sys.executable, "tools/pipeline/pipeline.py", "--config", str(config_path)]
    subprocess.run(cmd, cwd=TREELEARN_DIR, check=True)

    print(f"TreeLearn results: {run_dir / 'results'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
