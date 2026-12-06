import os
import yaml
import kagglehub
from ultralytics import YOLO


def find_and_fix_yaml(dataset_path):
    yaml_file = None
    for root, dirs, files in os.walk(dataset_path):
        for f in files:
            if f.endswith(".yaml"):
                yaml_file = os.path.join(root, f)
                break
        if yaml_file:
            break

    if not yaml_file:
        raise FileNotFoundError("data.yaml not found")

    yaml_dir = os.path.dirname(yaml_file)
    with open(yaml_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["path"] = yaml_dir
    split_candidates = [
        ("train", ["train/images", "train"]),
        ("val", ["valid/images", "val/images", "valid", "val"]),
        ("test", ["test/images", "test"]),
    ]
    for split_key, candidates in split_candidates:
        for cand in candidates:
            if os.path.isdir(os.path.join(yaml_dir, cand)):
                cfg[split_key] = cand
                break

    fixed_yaml = os.path.abspath("local_data.yaml")
    with open(fixed_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True)

    return fixed_yaml


def main():
    dataset_path = kagglehub.dataset_download("aryansharma8911/open-closed-eyes-and-yawning-labelled")
    yaml_path = find_and_fix_yaml(dataset_path)
    model = YOLO("yolov8n.pt")
    model.train(
        data=yaml_path,
        epochs=30,
        imgsz=640,
        batch=32,
        patience=10,
        device=0,
        workers=1,
        project="runs_drowsiness",
        name="yolov8n_baseline_full",
    )


if __name__ == "__main__":
    main()