"""Train five-class DR grading directly from the provided ZIP."""
import argparse
import csv
import hashlib
import io
import json
import time
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image

PREFIX = "Diabetic Retinopathy"
SPLITS = ("test", "valid", "train")
CLASSES = 5


def read_splits(archive):
    names = set(archive.namelist())
    seen = set()
    fingerprints = defaultdict(list)
    result = {}
    for split in SPLITS:
        base = f"{PREFIX}/{split}"
        rows = result[split] = []
        with archive.open(base + "/annotations.csv") as source:
            for row in csv.DictReader(io.TextIOWrapper(source, encoding="utf-8-sig")):
                name = row["Image name"]
                grade = int(row["Retinopathy grade"])
                path = f"{base}/images/{name}"
                if name != PurePosixPath(name).name or path not in names or not 0 <= grade < CLASSES:
                    raise ValueError(f"Invalid annotation in {split}: {name}")
                if path in seen:
                    raise ValueError(f"Repeated annotation in {split}: {name}")
                seen.add(path)
                info = archive.getinfo(path)
                fingerprints[info.CRC, info.file_size].append((path, grade))
                rows.append((path, grade))
    excluded = set()
    for candidates in fingerprints.values():
        if len(candidates) < 2:
            continue
        exact = defaultdict(list)
        for path, grade in candidates:
            exact[hashlib.sha256(archive.read(path)).digest()].append((path, grade))
        for matches in exact.values():
            if len({grade for _, grade in matches}) > 1:
                excluded.update(path for path, _ in matches)
            else:
                excluded.update(path for path, _ in matches[1:])
    return {split: [row for row in rows if row[0] not in excluded] for split, rows in result.items()}, len(excluded)


def evaluate(model, loader, device):
    import torch
    matrix = torch.zeros((CLASSES, CLASSES), dtype=torch.float64)
    start = time.perf_counter()
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            predicted = model(images.to(device)).argmax(1).cpu()
            matrix += torch.bincount(labels * CLASSES + predicted, minlength=CLASSES ** 2).reshape(CLASSES, CLASSES)
    return {
        **classification_metrics(matrix),
        "batched_ms_per_image": (time.perf_counter() - start) * 1000 / matrix.sum().item(),
    }


def classification_metrics(matrix):
    """Summarize a five-grade confusion matrix."""
    import torch

    total = matrix.sum()
    actual, predicted = matrix.sum(1), matrix.sum(0)
    expected = actual[:, None] * predicted[None, :] / total
    grades = torch.arange(CLASSES)
    weights = (grades[:, None] - grades[None, :]).square()
    disagreement = (expected * weights).sum().item()
    support = actual > 0
    recall = matrix.diag() / actual.clamp(min=1)
    f1 = 2 * matrix.diag() / (actual + predicted).clamp(min=1)
    return {
        "samples": int(total),
        "accuracy": (matrix.diag().sum() / total).item(),
        "balanced_accuracy": recall[support].mean().item(),
        "macro_f1": f1[(actual + predicted) > 0].mean().item(),
        "recall_by_grade": [float(recall[i]) if support[i] else None for i in range(CLASSES)],
        "quadratic_weighted_kappa": 1 - (matrix * weights).sum().item() / disagreement if disagreement else None,
        "confusion_matrix": matrix.int().tolist(),
    }


def train(archive, splits, args):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from .cnn import ARCHITECTURE, IMAGE_SIZE, RetinalCNN, pixels
    from .screening import GRADES

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}", flush=True)

    class ZipImages(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            path, grade = self.rows[index]
            try:
                with archive.open(path) as stream, Image.open(stream) as image:
                    return pixels(image), grade
            except (OSError, ValueError) as exc:
                raise ValueError(f"Could not decode {path}") from exc

    def load(split, shuffle=False):
        return DataLoader(ZipImages(sorted(splits[split])), batch_size=args.batch_size, shuffle=shuffle)

    training, validation = load("train", shuffle=True), load("valid")
    model = RetinalCNN().to(device)
    counts = torch.bincount(torch.tensor([grade for _, grade in splits["train"]]), minlength=CLASSES).float()
    if min(counts) == 0:
        raise ValueError("The training split must contain all five grades.")
    weights = counts.rsqrt()
    loss_fn = nn.CrossEntropyLoss(weight=(weights / weights.mean()).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    best = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for images, labels in training:
            images, labels = images.to(device), labels.to(device)
            mask = torch.rand(len(images), device=device) < 0.5
            images[mask] = images[mask].flip(-1)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
        validation_metrics = evaluate(model, validation, device)
        history.append({"epoch": epoch, "training_loss": loss_sum / len(training.dataset),
                        "validation": validation_metrics})
        score = validation_metrics["quadratic_weighted_kappa"]
        print(f"Epoch {epoch}/{args.epochs}: loss {history[-1]['training_loss']:.4f}, validation QWK {score}", flush=True)
        selection = (score if score is not None else -2, validation_metrics["balanced_accuracy"])
        if best is None or selection > best[0]:
            best = selection, epoch, {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}

    _, best_epoch, best_weights = best
    model.load_state_dict(best_weights)
    metrics = {"architecture": ARCHITECTURE, "device": str(device), "seed": args.seed,
               "image_size": IMAGE_SIZE, "batch_size": args.batch_size,
               "split_sizes": {split: len(rows) for split, rows in splits.items()},
               "selected_epoch": best_epoch, "history": history,
               "test": evaluate(model, load("test"), device)}
    if args.aptos_labels:
        metrics["dataset"] = "APTOS 2019 labelled training release, internal stratified split (seed 42)"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    torch.save({"architecture": ARCHITECTURE, "image_size": IMAGE_SIZE, "grades": list(GRADES),
                "weights": best_weights}, temporary)
    temporary.replace(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"checkpoint": str(args.output), "best_epoch": best_epoch, "test": metrics["test"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--aptos-labels", type=Path, help="Read APTOS train.csv with the labelled train.zip.")
    parser.add_argument("--output", type=Path, default=Path("data/dr-cnn.pt"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.output.suffix != ".pt":
        parser.error("Epochs, batch size and threads must be positive and output must end in .pt.")
    with ZipFile(args.archive) as archive:
        if args.aptos_labels:
            from .aptos import read_aptos_splits
            if not args.inspect and (args.output == Path("data/dr-cnn.pt") or args.output.exists() or args.output.with_suffix(".json").exists()):
                parser.error("Choose an unused --output path for APTOS.")
            splits, excluded = read_aptos_splits(archive, args.aptos_labels)
        else:
            splits, excluded = read_splits(archive)
        if any(not rows for rows in splits.values()):
            raise ValueError("All three dataset splits must contain annotated images.")
        print(json.dumps({"excluded_duplicates": excluded, **{
            split: dict(sorted(Counter(grade for _, grade in rows).items())) for split, rows in splits.items()
        }}), flush=True)
        if not args.inspect:
            train(archive, splits, args)


if __name__ == "__main__":
    main()
