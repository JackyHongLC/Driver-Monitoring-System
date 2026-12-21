"""Train the front-view eye and mouth detector on a local YOLO detection dataset.

Adapted from training/train.py in feature/fatigue (ddbda15).
The original baseline used the Kaggle dataset
aryansharma8911/open-closed-eyes-and-yawning-labelled and YOLOv8n weights.
Provide the prepared dataset and trusted initial weights locally.
"""
import argparse
from pathlib import Path

import yaml

from src.fatigue.adapter import LABELS


def local_path(base, value):
    if not isinstance(value, str) or not value.strip() or "://" in value:
        raise ValueError(f"Expected a local path, got {value!r}")
    return (base / value).resolve()


def dataset_config(source):
    """Resolve paths against the source YAML without modifying that file."""
    if source.suffix.lower() not in {".yaml", ".yml"} or not source.is_file():
        raise ValueError(f"Expected an existing dataset YAML file: {source}")
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("download"):
        raise ValueError("Provide a local dataset YAML without a download instruction.")
    root = local_path(source.parent, data.get("path", "."))
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    names = data.get("names")
    if isinstance(names, dict) and set(names) == set(range(len(LABELS))):
        names = [names[i] for i in range(len(LABELS))]
    if (not isinstance(names, list) or len(names) != len(LABELS)
            or not all(name in LABELS for name in names) or len(set(names)) != len(LABELS)
            or data.get("nc", len(names)) != len(names)):
        raise ValueError(f"Dataset class names must match {', '.join(LABELS)}.")
    config = {"path": str(root), "names": names}
    for key in ("train", "val", "test"):
        value = data.get(key)
        if key == "test" and not value:
            continue
        values = value if isinstance(value, list) else [value]
        if not values:
            raise ValueError(f"Empty dataset split: {key}")
        paths = [local_path(root, item) for item in values]
        for path in paths:
            if not (path.is_dir() or (path.is_file() and path.suffix.lower() == ".txt")):
                raise ValueError(f"{key} requires a local directory or image list: {path}")
        config[key] = [str(path) for path in paths] if isinstance(value, list) else str(paths[0])
    return config


def train(args, model_factory=None):
    if min(args.epochs, args.imgsz, args.batch) < 1 or min(args.patience, args.workers) < 0:
        raise ValueError("epochs, imgsz and batch must be positive; patience and workers must be nonnegative.")
    weights = args.weights.resolve()
    if weights.suffix.lower() != ".pt" or not weights.is_file():
        raise ValueError(f"Supply trusted local YOLO .pt weights: {weights}")
    config = dataset_config(args.data.resolve())
    output = args.output.resolve()
    if model_factory is None:
        from ultralytics import YOLO
        model_factory = YOLO
    output.mkdir(parents=True, exist_ok=False)
    local_yaml = output / "local_data.yaml"
    local_yaml.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    # This process just created the run directory exclusively. Keep YOLO in this directory.
    return model_factory(str(weights)).train(
        data=str(local_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        patience=args.patience, device=args.device, workers=args.workers,
        project=str(output.parent), name=output.name, exist_ok=True,
    )


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True, help="Local YOLO detection data.yaml")
    cli.add_argument("--weights", type=Path, required=True, help="Trusted local initial .pt weights")
    cli.add_argument("--output", type=Path, required=True, help="New run directory, must not already exist")
    cli.add_argument("--device", default="0", help="Ultralytics device, e.g. 0 or cpu")
    cli.add_argument("--epochs", type=int, default=30)
    cli.add_argument("--imgsz", type=int, default=640)
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument("--patience", type=int, default=10)
    cli.add_argument("--workers", type=int, default=1)
    return cli


def main(argv=None):
    cli = parser()
    try:
        train(cli.parse_args(argv))
    except (ValueError, OSError, yaml.YAMLError) as error:
        cli.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
