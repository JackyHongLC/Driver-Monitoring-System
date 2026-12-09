"""Train a State Farm or SAM-DD MobileNetV3-Small classifier from the project root."""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.distraction.model import CODES, PROFILES, build_model
from training.state_farm import DEFAULT_DATA, check_split, open_data


@torch.no_grad()
def extract_features(model, dataset, device, batch_size):
    """The frozen backbone and deterministic transforms produce identical inputs each epoch."""
    model.eval()
    features, labels = [], []
    loader = DataLoader(dataset, batch_size=batch_size)
    for step, (images, targets) in enumerate(loader, 1):
        encoded = model.features(images.to(device))
        features.append(model.avgpool(encoded).flatten(1).cpu())
        labels.append(targets)
        if step % 100 == 0 or step == len(loader):
            print(f"  encoding {step}/{len(loader)}", flush=True)
    return TensorDataset(torch.cat(features), torch.cat(labels))


def classification_metrics(confusion):
    counts = confusion.sum(dim=1)
    predictions = confusion.sum(dim=0)
    correct = confusion.diag()
    recall = correct / counts.clamp_min(1)
    f1 = 2 * correct / (counts + predictions).clamp_min(1)
    return {"macro_f1": f1.mean().item(), "recall": recall.tolist(),
            "normal_false_alarm": 1 - recall[0].item(),
            "predicted_counts": predictions.tolist()}


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    confusion = torch.zeros((len(CODES), len(CODES)), dtype=torch.long)
    loss_total = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.set_grad_enabled(training):
        for step, (images, targets) in enumerate(loader, 1):
            images, targets = images.to(device), targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Loss is not finite. Check the data and learning rate.")
            if training:
                loss.backward()
                optimizer.step()
            loss_total += loss.item() * len(images)
            indices = (targets * len(CODES) + logits.argmax(1)).cpu()
            confusion += torch.bincount(indices, minlength=len(CODES)**2).view_as(confusion)
            if step % 100 == 0:
                print(f"  batch {step}/{len(loader)}", flush=True)
    n = len(loader.dataset)
    return {"loss": loss_total / n, "accuracy": confusion.diag().sum().item() / n,
            "confusion": confusion.tolist(), **classification_metrics(confusion)}


def train(args, train_set, val_set, split):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", torch.cuda.get_device_name() if device.type == "cuda" else "CPU", flush=True)
    model = build_model(pretrained=True).to(device)
    out = args.output or DEFAULT_DATA.parents[1] / "runs" / "distraction" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    print("Run:", out, flush=True)
    codes, labels = PROFILES[args.profile]
    metadata = {
        "profile": args.profile, "codes": codes, "labels": labels,
        "seed": args.seed, "batch_size": args.batch_size,
        "epochs": args.epochs, "fine_tune_epochs": args.fine_tune_epochs,
        "split": split,
        "train_limit": args.train_per_class, "val_limit": args.val_per_class,
        "train_size": len(train_set), "validation_size": len(val_set),
        "validation_subjects": sorted({s[0] for s in val_set.samples}),
    }
    best = out / "best.pt"
    best_score = (-1.0, float("-inf"))
    for phase, epochs, lr in [("head", args.epochs, 1e-3), ("fine_tune", args.fine_tune_epochs, 1e-5)]:
        if not epochs:
            continue
        if phase == "head":
            network = model.classifier
            train_data = extract_features(model, train_set, device, args.batch_size)
            val_data = extract_features(model, val_set, device, args.batch_size)
        else:
            model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True)["state_dict"])
            network = model
            train_data, val_data = train_set, val_set
        train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=args.batch_size)
        optimizer = torch.optim.AdamW(network.parameters(), lr=lr)
        for epoch in range(1, epochs + 1):
            print(f"{phase} {epoch}/{epochs}", flush=True)
            training = run_epoch(network, train_loader, device, optimizer)
            validation = run_epoch(network, val_loader, device)
            record = {"phase": phase, "epoch": epoch, "train": training, "validation": validation}
            with (out / "metrics.jsonl").open("a", encoding="utf-8") as log:
                print(json.dumps(record), file=log)
            print(f"train={training['accuracy']:.2%} val={validation['accuracy']:.2%} val_loss={validation['loss']:.4f}")
            score = (validation["accuracy"], -validation["loss"])
            if score > best_score:
                torch.save({**metadata, **record, "state_dict": model.state_dict()}, out / "pending.pt")
                os.replace(out / "pending.pt", best)
                (out / "summary.json").write_text(
                    json.dumps({**metadata, **record}, ensure_ascii=False, indent=2), encoding="utf-8")
                best_score = score
    print(f"Best validation accuracy: {best_score[0]:.2%} | {best}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Kaggle ZIP or extracted directory")
    parser.add_argument("--check-only", action="store_true", help="Hash selected files and decode one image per split")
    parser.add_argument("--expect-split", help="Require the split SHA-256 from another run before training")
    parser.add_argument("--seed", type=int, default=58)
    parser.add_argument("--profile", choices=PROFILES, default="state_farm")
    parser.add_argument("--train-per-class", type=int)
    parser.add_argument("--val-per-class", type=int)
    parser.add_argument("--epochs", type=int, default=5, help="Epochs with frozen backbone")
    parser.add_argument("--fine-tune-epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, help="New run directory; defaults to runs/distraction/<time>")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.fine_tune_epochs < 0:
        parser.error("epochs and batch-size must be positive, fine-tune-epochs must be nonnegative")
    try:
        if args.profile == "sam_dd" and args.data == DEFAULT_DATA:
            parser.error("SAM-DD needs an explicit --data path to the converted archive")
        with open_data(args.data, args.seed, args.train_per_class, args.val_per_class, args.profile) as (train_set, val_set):
            report = check_split(train_set, val_set, args.profile)
            if args.expect_split is not None and args.expect_split.lower() != report["sha256"]:
                raise ValueError(f"分割 SHA-256 不符，本次為 {report['sha256']}。"
                                 "請核對資料版本、類別表、種子與每類抽樣上限。")
            if args.check_only:
                for dataset in (train_set, val_set):
                    dataset[0]
                print(json.dumps(report, indent=2))
                return
            print(json.dumps(report, indent=2), flush=True)
            train(args, train_set, val_set, report)
    except (FileNotFoundError, FileExistsError, ValueError, BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
