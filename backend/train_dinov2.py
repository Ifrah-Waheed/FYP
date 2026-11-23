"""Fit a five-grade linear classifier on frozen DINOv2 embeddings."""
import argparse
import io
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


def embed_split(archive, rows, backbone, device, split):
    rows = sorted(rows)
    batches = []
    for start in range(0, len(rows), 16):
        images = []
        for path, _ in rows[start:start + 16]:
            with Image.open(io.BytesIO(archive.read(path))) as image:
                images.append(pixels(image))
        with torch.no_grad():
            batches.append(embeddings(backbone, torch.stack(images).to(device)).cpu())
        if start % 256 == 0 or start + 16 >= len(rows):
            print(f"Embedded {split}: {min(start + 16, len(rows))}/{len(rows)}", flush=True)
    return TensorDataset(torch.cat(batches), torch.tensor([grade for _, grade in rows]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", default=Path("data/dr-dinov2.pt"), type=Path)
    parser.add_argument("--epochs", default=30, type=int)
    args = parser.parse_args()
    if args.epochs < 1 or args.output.suffix != ".pt":
        parser.error("Epochs must be positive and output must end in .pt.")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone().to(device)
    print(f"Frozen DINOv2 backbone loaded on {device}.", flush=True)
    with ZipFile(args.archive) as archive:
        splits, excluded = read_splits(archive)
        if any(not rows for rows in splits.values()):
            raise ValueError("All dataset splits must contain annotated images.")
        train = embed_split(archive, splits["train"], backbone, device, "train")
        valid = embed_split(archive, splits["valid"], backbone, device, "valid")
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
        test = embed_split(archive, splits["test"], backbone, device, "test")
        metrics = evaluate(head, DataLoader(test, batch_size=64), "cpu")
    metrics.pop("batched_ms_per_image")  # This timing covers only the linear head.
    report = {"architecture": ARCHITECTURE, "selected_epoch": epoch, "validation_kappa": best[0][0],
              "excluded_duplicates": excluded, "split_sizes": {k: len(v) for k, v in splits.items()}, "test": metrics}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    torch.save({"architecture": ARCHITECTURE, "image_size": IMAGE_SIZE, "grades": list(GRADES),
                "weights": weights}, temporary)
    temporary.replace(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
