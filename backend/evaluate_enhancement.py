"""Compare original and repaired inputs on the labelled validation split."""

import argparse
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import torch
from PIL import Image

from .config import CNN_CHECKPOINT, DINO_CHECKPOINT
from .enhancement import assess_with_enhancement
from .train_cnn import CLASSES, classification_metrics, read_splits


def model_loaders(selection: str):
    if selection in {"both", "cnn"}:
        from .cnn import CNNInference, pixels
        checkpoint = Path(CNN_CHECKPOINT) if CNN_CHECKPOINT else None
        if checkpoint is None:
            raise ValueError("Configure RETINACARE_CNN_CHECKPOINT before evaluating CNN.")
        yield "cnn", CNNInference(checkpoint, 0).model, pixels
    if selection in {"both", "dinov2"}:
        from .dinov2 import DinoInference, embeddings, pixels
        checkpoint = Path(DINO_CHECKPOINT) if DINO_CHECKPOINT else None
        if checkpoint is None:
            raise ValueError("Configure RETINACARE_DINO_CHECKPOINT before evaluating DINOv2.")
        service = DinoInference(checkpoint, 0)
        yield "dinov2", lambda batch: service.head(embeddings(service.backbone, batch)), pixels


def compare(archive: Path, selection: str) -> dict:
    """Compare argmax on matched image pairs, including a separate accepted subset."""
    models = list(model_loaders(selection))
    shapes = ("all_attempts", "accepted_attempts")
    matrices = {name: {scope: torch.zeros((2, CLASSES, CLASSES), dtype=torch.float64) for scope in shapes}
                for name, _, _ in models}
    counts = Counter()
    with ZipFile(archive) as dataset, torch.inference_mode():
        splits, _ = read_splits(dataset)
        for filename, grade in splits["valid"]:
            with Image.open(BytesIO(dataset.read(filename))) as image:
                original = image.convert("RGB")
            result = assess_with_enhancement(original)
            outcome = result.report["decision"]
            counts[outcome] += 1
            if result.enhanced is None:
                continue
            for name, model, pixels in models:
                scores = model(torch.stack([pixels(original), pixels(result.enhanced)]))
                if not scores.isfinite().all():
                    raise ValueError(f"{name} produced nonfinite validation scores.")
                for variant, predicted in enumerate(scores.argmax(dim=1).tolist()):
                    matrices[name]["all_attempts"][variant, grade, predicted] += 1
                    if outcome == "enhanced_accepted":
                        matrices[name]["accepted_attempts"][variant, grade, predicted] += 1
    return {
        "split": "validation",
        "scoring": "Matched pairs using argmax before score-threshold abstention.",
        "quality_policy": "OpenCV quality checks and adaptive enhancement.",
        "outcomes": dict(counts),
        "rejection_rate": ((counts["unsuitable"] + counts["rejected_after_enhancement"]) / counts.total()
                           if counts.total() else None),
        "gradability_accuracy": None,
        "incorrect_acceptance_rate": None,
        "gradability_label_note": "The archive has DR grades and lacks independent gradability labels.",
        "models": {
            name: {scope: {
                variant: classification_metrics(matrix) if matrix.sum() else None
                for variant, matrix in zip(("original", "enhanced"), pair)
            } for scope, pair in scopes.items()} for name, scopes in matrices.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--model", choices=("both", "cnn", "dinov2"), default="both")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    print(json.dumps(compare(args.archive, args.model), indent=2))


if __name__ == "__main__":
    main()
