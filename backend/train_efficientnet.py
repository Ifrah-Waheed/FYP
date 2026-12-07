"""Train EfficientNet-B1 on RetinaCare's existing, deduplicated DR splits."""
import argparse
import io
import json
import random
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .efficientnet import ARCHITECTURE, IMAGE_SIZE, PRETRAINED, build_model, normalize, padded_pixels
from .screening import GRADES
from .train_cnn import classification_metrics, read_splits

EXPECTED = {"train": 1573, "valid": 339, "test": 338}


def load_split(archive, rows, batch_size, shuffle=False):
    images = torch.empty((len(rows), 3, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.uint8)
    for index, (path, _) in enumerate(rows):
        with Image.open(io.BytesIO(archive.read(path))) as image:
            images[index], _ = padded_pixels(image)
    labels = torch.tensor([label for _, label in rows])
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size, shuffle=shuffle)


def set_stage(model, fine_tune):
    model.features.requires_grad_(False)
    tail = model.features[-3:]
    if fine_tune:
        tail.requires_grad_(True)
    groups = [{"params": model.classifier.parameters(), "lr": 0.001}]
    if fine_tune:
        groups.append({"params": tail.parameters(), "lr": 0.0001})
    return torch.optim.AdamW(groups)


def train_epoch(model, loader, loss_fn, optimizer, device, fine_tune):
    model.train()
    model.features.eval()  # Frozen BN and stochastic depth stay in inference mode.
    if fine_tune:
        model.features[-3:].train()
    loss_sum = 0.0
    for pixels, labels in loader:
        pixels, labels = pixels.to(device), labels.to(device)
        flip = torch.rand(len(pixels), device=device) < 0.5
        pixels[flip] = pixels[flip].flip(-1)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(normalize(pixels)), labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(labels)
    return loss_sum / len(loader.dataset)


@torch.inference_mode()
def evaluate(model, loader, device, threshold, loss_fn, *, time_forward=False):
    model.eval()
    matrix = torch.zeros((5, 5), dtype=torch.float64)
    accepted = correct = loss_sum = elapsed = 0
    if time_forward:
        model(normalize(next(iter(loader))[0].to(device)))
    for pixels, labels in loader:
        inputs = normalize(pixels.to(device))
        if time_forward and device.type == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        logits = model(inputs)
        if time_forward and device.type == "cuda":
            torch.cuda.synchronize()
        elapsed += perf_counter() - start
        if not logits.isfinite().all():
            raise ValueError("Model produced nonfinite scores.")
        loss_sum += loss_fn(logits, labels.to(device)).item() * len(labels)
        score, predicted = logits.softmax(dim=1).max(dim=1)
        predicted, mask = predicted.cpu(), score.cpu() >= threshold
        accepted += int(mask.sum())
        correct += int(((predicted == labels) & mask).sum())
        matrix += torch.bincount(labels * 5 + predicted, minlength=25).reshape(5, 5)
    total = len(loader.dataset)
    precision = matrix.diag() / matrix.sum(0).clamp(min=1)
    recall = matrix.diag() / matrix.sum(1).clamp(min=1)
    return {
        **classification_metrics(matrix),
        "macro_precision": precision.mean().item(),
        "macro_recall": recall.mean().item(),
        "precision_by_grade": precision.tolist(),
        "grade4_correct": int(matrix[4, 4]),
        "grade4_total": int(matrix[4].sum()),
        "weighted_loss": loss_sum / total,
        "inference_ms": 1000 * elapsed / total if time_forward else None,
        "confidence_threshold": threshold,
        "accepted_predictions": accepted,
        "coverage": accepted / total,
        "accepted_accuracy": correct / accepted if accepted else None,
    }


def train(archive, splits, args):
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    model = build_model(pretrained=True).to(device)
    print(f"Training device: {device}. Preparing train and validation only.", flush=True)
    training = load_split(archive, splits["train"], args.batch_size, True)
    validation = load_split(archive, splits["valid"], args.batch_size)
    counts = torch.bincount(training.dataset.tensors[1], minlength=5).float()
    if (counts == 0).any():
        raise ValueError("All five DR grades must be present in training.")
    weights = counts.rsqrt()
    loss_fn = nn.CrossEntropyLoss(weight=(weights / weights.mean()).to(device))
    best, history = None, []
    for stage, epochs in ((1, 5), (2, args.fine_tune_epochs)):
        fine_tune = stage == 2
        if fine_tune:
            model.load_state_dict(best["weights"])
        optimizer = set_stage(model, fine_tune)
        stale = 0
        for _ in range(epochs):
            epoch = len(history) + 1
            loss = train_epoch(model, training, loss_fn, optimizer, device, fine_tune)
            valid = evaluate(model, validation, device, args.threshold, loss_fn)
            history.append({"stage": stage, "epoch": epoch, "training_loss": loss, "validation": valid})
            score = valid["quadratic_weighted_kappa"]
            if best is None or (score is not None and (best["qwk"] is None or score > best["qwk"])):
                best = {"epoch": epoch, "stage": stage, "qwk": score, "validation": valid,
                        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                        "weights": {key: p.detach().cpu().clone() for key, p in model.state_dict().items()}}
                stale = 0
            else:
                stale += 1
            print(f"Stage {stage} epoch {epoch}: loss {loss:.4f}, validation QWK {score}", flush=True)
            if fine_tune and stale >= args.patience:
                break
    model.load_state_dict(best["weights"])
    print(f"Selected epoch {best['epoch']}. Evaluating held-out test set once.", flush=True)
    test = evaluate(model, load_split(archive, splits["test"], args.batch_size), device, args.threshold, loss_fn, time_forward=True)
    return best, {
        "architecture": ARCHITECTURE, "pretrained_weights": PRETRAINED.name, "device": str(device), "seed": 42,
        "batch_size": args.batch_size, "split_sizes": EXPECTED, "selected_epoch": best["epoch"],
        "selected_stage": best["stage"], "validation": best["validation"], "history": history, "test": test,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters_at_selection": best["trainable_parameters"],
        "inference_timing": "Mean batched forward time per test image, excluding preprocessing and Grad-CAM.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/dr-efficientnet-b1.pt"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--fine-tune-epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    if not (min(args.batch_size, args.threads, args.patience) > 0 and 1 <= args.fine_tune_epochs <= 25
            and 0 <= args.threshold <= 1 and args.output.suffix == ".pt"):
        parser.error("Invalid batch size, threads, patience, epoch count, threshold, or output path.")
    report_path = args.output.with_suffix(".json")
    with ZipFile(args.archive) as archive:
        splits, excluded = read_splits(archive)
        sizes = {name: len(rows) for name, rows in splits.items()}
        if sizes != EXPECTED or excluded != 4:
            parser.error(f"Archive differs from the RetinaCare splits: {sizes}, excluded={excluded}.")
        print(json.dumps({"split_sizes": sizes, "excluded_duplicates": excluded}), flush=True)
        if args.inspect:
            return
        if args.output.exists() or report_path.exists() or args.output.stem in {"dr-cnn", "dr-dinov2"}:
            parser.error("Use an unused EfficientNet output path.")
        best, report = train(archive, splits, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as checkpoint:
        torch.save({"architecture": ARCHITECTURE, "image_size": IMAGE_SIZE, "grades": list(GRADES),
                    "weights": best["weights"]}, checkpoint)
    with report_path.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
    print(json.dumps({"checkpoint": str(args.output), "test": report["test"]}), flush=True)


if __name__ == "__main__":
    main()
