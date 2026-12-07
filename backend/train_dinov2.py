"""Fit a five-grade linear classifier on frozen DINOv2 embeddings."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .dinov2 import ARCHITECTURE, FEATURES, IMAGE_SIZE, embeddings, load_backbone, pixels
from .screening import GRADES
from .train_cnn import evaluate, read_splits


def embed_split(archive, rows, backbone, device, split, batch_size, feature_dir):
    rows = sorted(rows)
    features = torch.empty(len(rows), FEATURES)
    for start in range(0, len(rows), batch_size):
        images = []
        for path, _ in rows[start:start + batch_size]:
            try:
                with archive.open(path) as stream, Image.open(stream) as image:
                    images.append(pixels(image))
            except (OSError, ValueError) as exc:
                raise ValueError(f"Could not decode {path}") from exc
        end = start + len(images)
        with torch.no_grad():
            features[start:end] = embeddings(backbone, torch.stack(images).to(device)).cpu()
        if start // batch_size % 32 == 0 or end == len(rows):
            print(f"Embedded {split}: {end}/{len(rows)}", flush=True)
    labels = torch.tensor([grade for _, grade in rows])
    if feature_dir:
        feature_dir.mkdir(parents=True, exist_ok=True)
        with (feature_dir / f"{split}.pt").open("xb") as output:
            torch.save({"features": features, "labels": labels}, output)
    return TensorDataset(features, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", default=Path("data/dr-dinov2.pt"), type=Path)
    parser.add_argument("--epochs", default=30, type=int)
    parser.add_argument("--aptos-labels", type=Path)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--feature-dir", type=Path)
    parser.add_argument("--backbone-dir", type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.output.suffix != ".pt":
        parser.error("Epochs and batch size must be positive and output must end in .pt.")
    if args.aptos_labels and (
        not args.feature_dir or args.output == Path("data/dr-dinov2.pt")
        or args.output.exists() or args.output.with_suffix(".json").exists()
    ):
        parser.error("APTOS requires a feature directory and an unused output path.")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with ZipFile(args.archive) as archive:
        if args.aptos_labels:
            from .aptos import read_aptos_splits
            splits, excluded = read_aptos_splits(archive, args.aptos_labels)
        else:
            splits, excluded = read_splits(archive)
        if any(not rows for rows in splits.values()):
            raise ValueError("All dataset splits must contain annotated images.")
        backbone = (load_backbone(args.backbone_dir) if args.backbone_dir else load_backbone()).to(device)
        print(f"Frozen DINOv2 backbone loaded on {device}.", flush=True)

        def embed(split):
            return embed_split(archive, splits[split], backbone, device, split, args.batch_size, args.feature_dir)

        train = embed("train")
        valid = embed("valid")
        training = DataLoader(train, batch_size=64, shuffle=True)
        validation = DataLoader(valid, batch_size=64)
        head = nn.Linear(FEATURES, len(GRADES))
        counts = torch.bincount(train.tensors[1], minlength=len(GRADES)).float()
        if (counts == 0).any():
            raise ValueError("The training split must contain all grades.")
        loss_fn = nn.CrossEntropyLoss(weight=counts.rsqrt())
        optimizer = torch.optim.AdamW(head.parameters(), lr=.002)
        best = None
        for epoch in range(1, args.epochs + 1):
            head.train()
            for batch, labels in training:
                optimizer.zero_grad(set_to_none=True)
                loss_fn(head(batch), labels).backward()
                optimizer.step()
            metrics = evaluate(head, validation, "cpu")
            kappa = metrics["quadratic_weighted_kappa"]
            selection = (kappa if kappa is not None else -2, metrics["balanced_accuracy"])
            if best is None or selection > best[0]:
                best = (selection, epoch, {key: value.detach().clone() for key, value in head.state_dict().items()})
        _, epoch, weights = best
        head.load_state_dict(weights)
        print(f"Selected epoch {epoch}; validation kappa {best[0][0]:.4f}.", flush=True)
        test = embed("test")
        metrics = evaluate(head, DataLoader(test, batch_size=64), "cpu")
    metrics.pop("batched_ms_per_image")  # This timing covers only the linear head.
    report = {"architecture": ARCHITECTURE, "selected_epoch": epoch, "validation_kappa": best[0][0],
              "excluded_duplicates": excluded, "split_sizes": {k: len(v) for k, v in splits.items()}, "test": metrics}
    if args.aptos_labels:
        report["dataset"] = "APTOS 2019 labelled training release, internal stratified split (seed 42)"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    torch.save({"architecture": ARCHITECTURE, "image_size": IMAGE_SIZE, "grades": list(GRADES),
                "weights": weights}, temporary)
    temporary.replace(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
