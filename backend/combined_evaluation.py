"""Evaluate five checkpoint variants on the protected test cohorts."""
import csv
import json
import time
from base64 import b64decode
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn import metrics
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from . import cnn, dinov2, efficientnet
from .screening import GRADES
from .train_combined import MODELS, ManifestImages, gpu, manifest_rows, model_for


def summarize(labels, scores, threshold):
    predicted = scores.argmax(axis=1)
    accepted = scores.max(axis=1) >= threshold
    grades = list(range(5))
    matrix = metrics.confusion_matrix(labels, predicted, labels=grades)
    precision, recall, f1, support = metrics.precision_recall_fscore_support(
        labels, predicted, labels=grades, zero_division=0
    )
    auc = [float(metrics.roc_auc_score(labels == grade, scores[:, grade]))
           if 0 < support[grade] < len(labels) else None for grade in grades]
    qwk = metrics.cohen_kappa_score(labels, predicted, labels=grades, weights="quadratic") if (
        len(np.unique(np.concatenate((labels, predicted)))) > 1
    ) else None
    return {
        "samples": len(labels), "accuracy": float(metrics.accuracy_score(labels, predicted)),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()), "weighted_f1": float(np.average(f1, weights=support)),
        "quadratic_weighted_kappa": None if qwk is None else float(qwk),
        "confusion_matrix": matrix.tolist(),
        "normalized_confusion_matrix": (matrix / support.clip(min=1)[:, None]).tolist(),
        "precision": precision.tolist(), "recall": recall.tolist(), "f1": f1.tolist(),
        "support": support.tolist(), "correct_grade_4": int(matrix[4, 4]), "roc_auc_ovr": auc,
        "coverage": float(accepted.mean()), "uncertain_rate": float((~accepted).mean()),
        "accepted_accuracy": float((labels[accepted] == predicted[accepted]).mean()) if accepted.any() else None,
    }


def evaluate(manifest, paths, drive, *, threshold=.5, batch_size=4):
    device = gpu()
    rows, digest = manifest_rows(manifest)
    rows = [row for row in rows if row["split"] == "test"]
    sources = np.array([row["source"] for row in rows])
    if not np.any(sources == "original") or not np.any(sources == "aptos"):
        raise ValueError("Both held-out cohorts must contain at least one test image.")
    results = drive / "results" / digest[:16]
    figures = drive / "figures" / digest[:16]
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    variants = [("Original CNN", "cnn", drive / "pretrained/dr-cnn.pt"),
                ("Original DINOv2", "dinov2", drive / "pretrained/dr-dinov2.pt")]
    variants.extend((f"Combined {name}", name, drive / "checkpoints" / name / digest[:16] / filename)
                    for name, (_, filename, _) in MODELS.items())
    missing = [str(path) for _, _, path in variants if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing evaluation checkpoints:\n" + "\n".join(missing))
    report = {}
    with ExitStack() as stack:
        archives = {name: stack.enter_context(ZipFile(path)) for name, path in paths.items()}
        for label, name, path in variants:
            model = model_for(name).to(device).eval()
            payload = torch.load(path, map_location="cpu", weights_only=True)
            module = MODELS[name][0]
            if (payload["architecture"], payload["image_size"], payload["grades"]) != (
                module.ARCHITECTURE, module.IMAGE_SIZE, list(GRADES)
            ) or (label.startswith("Combined") and payload["manifest_sha256"] != digest):
                raise ValueError(f"Checkpoint metadata mismatch: {path}")
            model.load_state_dict(payload["weights"])
            backbone = dinov2.load_backbone(drive / "pretrained").to(device) if name == "dinov2" else None
            dataset = ManifestImages(rows, archives, name)
            outputs, timings = [], []
            with torch.inference_mode():
                for values, _ in tqdm(DataLoader(dataset, batch_size=batch_size), desc=label):
                    values = values.to(device)
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    logits = model(dinov2.embeddings(backbone, values) if backbone is not None else values)
                    torch.cuda.synchronize()
                    timings.extend([(time.perf_counter() - started) * 1000 / len(values)] * len(values))
                    outputs.append(logits.softmax(1).cpu().numpy())
            scores = np.concatenate(outputs)
            timings = np.asarray(timings)
            actual = np.array([int(row["grade"]) for row in rows])
            slug = label.lower().replace(" ", "_")
            with (results / f"{slug}_predictions.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["source", "sha256", "grade", "predicted", "accepted", *GRADES])
                for row, probability in zip(rows, scores):
                    writer.writerow([row["source"], row["sha256"], row["grade"], probability.argmax(),
                                     probability.max() >= threshold, *probability])
            parameters = sum(parameter.numel() for parameter in model.parameters())
            total = parameters + (sum(parameter.numel() for parameter in backbone.parameters()) if backbone else 0)
            log = drive / "logs" / digest[:16] / f"{name}.json"
            training = json.loads(log.read_text(encoding="utf-8")) if label.startswith("Combined") and log.exists() else []
            report[label] = {
                "checkpoint_bytes": path.stat().st_size, "parameters": total,
                "trainable_parameters": payload.get("trainable", parameters if name in ("cnn", "dinov2") else None),
                "epoch_seconds": sum(entry["seconds"] for entry in training) if training else None,
                "cohorts": {},
            }
            for cohort in ("original", "aptos", "combined"):
                mask = np.ones(len(rows), dtype=bool) if cohort == "combined" else sources == cohort
                report[label]["cohorts"][cohort] = summarize(actual[mask], scores[mask], threshold) | {
                    "forward_ms_per_image": float(timings[mask].mean())
                }
            del model, backbone
            torch.cuda.empty_cache()
    comparison = {}
    for cohort in ("original", "aptos", "combined"):
        ordered = sorted(
            ((name, item["cohorts"][cohort]) for name, item in report.items()
             if name.startswith("Combined") and item["cohorts"][cohort]["quadratic_weighted_kappa"] is not None),
            key=lambda pair: (pair[1]["quadratic_weighted_kappa"], pair[1]["macro_f1"]), reverse=True,
        )
        comparison[cohort] = {
            "new_models_ranked_by_qwk_then_macro_f1": [name for name, _ in ordered],
            "recall_change_vs_original": {
                model: [new - old if new_support and old_support else None
                        for new, old, new_support, old_support in zip(
                            report[f"Combined {key}"]["cohorts"][cohort]["recall"],
                            report[f"Original {model}"]["cohorts"][cohort]["recall"],
                            report[f"Combined {key}"]["cohorts"][cohort]["support"],
                            report[f"Original {model}"]["cohorts"][cohort]["support"],
                        )]
                for model, key in (("CNN", "cnn"), ("DINOv2", "dinov2"))
            },
        }
    document = {"manifest_sha256": digest, "threshold": threshold, "models": report, "comparison": comparison}
    (results / "comparison.json").write_text(json.dumps(document, indent=2, allow_nan=False), encoding="utf-8")
    comparison_figures(report, figures)
    return document


def comparison_figures(report, figures):
    for cohort in ("original", "aptos", "combined"):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
        for axis, key in zip(axes.flat, ("accuracy", "balanced_accuracy", "macro_f1", "quadratic_weighted_kappa")):
            values = [result["cohorts"][cohort][key] for result in report.values()]
            rows = [(name, value) for name, value in zip(report, values) if value is not None]
            if rows:
                axis.barh([row[0] for row in rows], [row[1] for row in rows])
            axis.set_title(key.replace("_", " ").title())
        fig.savefig(figures / f"{cohort}_comparison.png", dpi=240)
        plt.show()
        plt.close(fig)
        fig, axes = plt.subplots(1, len(report), figsize=(19, 4), layout="constrained")
        for axis, (name, result) in zip(axes, report.items()):
            matrix = np.array(result["cohorts"][cohort]["confusion_matrix"])
            axis.imshow(matrix, cmap="Blues")
            for i in range(5):
                for j in range(5):
                    axis.text(j, i, matrix[i, j], ha="center", va="center")
            axis.set(title=name, xlabel="Predicted grade", ylabel="Actual grade",
                     xticks=range(5), yticks=range(5))
        fig.savefig(figures / f"{cohort}_confusion.png", dpi=240)
        plt.show()
        plt.close(fig)
        fig, axis = plt.subplots(figsize=(12, 5), layout="constrained")
        width = .8 / len(report)
        for index, (name, result) in enumerate(report.items()):
            axis.bar(np.arange(5) - .4 + width * (index + .5),
                     result["cohorts"][cohort]["recall"], width, label=name)
        axis.set(xlabel="DR grade", ylabel="Recall", xticks=range(5))
        axis.legend()
        fig.savefig(figures / f"{cohort}_recall.png", dpi=240)
        plt.show()
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), layout="constrained")
    for axis, key in zip(axes.flat, ("parameters", "trainable_parameters", "epoch_seconds", "forward_ms_per_image")):
        pairs = [(name, result["cohorts"]["combined"].get(key, result.get(key))) for name, result in report.items()]
        pairs = [(name, value) for name, value in pairs if value is not None]
        if pairs:
            axis.barh([name for name, _ in pairs], [value for _, value in pairs])
        axis.set_title(key.replace("_", " ").title())
    fig.savefig(figures / "compute_comparison.png", dpi=240)
    plt.show()
    plt.close(fig)


def training_figures(history_path: Path, output: Path):
    history = json.loads(history_path.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    epochs = [row["epoch"] for row in history]
    for axis, key in zip(axes.flat, ("loss", "accuracy", "quadratic_weighted_kappa")):
        for split in ("train", "valid"):
            axis.plot(epochs, [row[split][key] for row in history], label=split)
        axis.set(xlabel="Epoch", title=key.replace("_", " ").title())
        axis.legend()
    for index in range(max(len(row["learning_rates"]) for row in history)):
        axes.flat[3].semilogy(epochs, [row["learning_rates"][index] if index < len(row["learning_rates"])
                                      else np.nan for row in history], label=f"Parameter group {index + 1}")
    axes.flat[3].set(xlabel="Epoch", title="Learning rate")
    axes.flat[3].legend()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=240)
    plt.show()
    plt.close(fig)


def attribution_examples(manifest, paths, drive, *, threshold=.5):
    """Compare the same correct, incorrect, and uncertain cases across new models."""
    device = gpu()
    rows, digest = manifest_rows(manifest)
    test = {row["sha256"]: row for row in rows if row["split"] == "test"}
    prediction_path = drive / "results" / digest[:16] / "combined_cnn_predictions.csv"
    cases = {}
    with prediction_path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            category = ("Uncertain" if row["accepted"] == "False" else
                        "Correct" if row["predicted"] == row["grade"] else "Incorrect")
            cases.setdefault(category, test[row["sha256"]])
    originals = {}
    for category, row in cases.items():
        with ZipFile(paths[row["source"]]) as archive:
            image = Image.open(BytesIO(archive.read(row["image_path"])))
            originals[category] = ImageOps.exif_transpose(image).convert("RGB")
    fig, axes = plt.subplots(len(cases), 7, figsize=(21, 3.6 * len(cases)), squeeze=False, layout="constrained")
    for index, (category, row) in enumerate(cases.items()):
        axes[index, 0].imshow(originals[category])
        axes[index, 0].set_title(f"{category} (CNN)\nActual grade {row['grade']}")
    for column, (name, (_, filename, _)) in enumerate(MODELS.items(), start=1):
        model = model_for(name).to(device).eval().requires_grad_(False)
        checkpoint = drive / "checkpoints" / name / digest[:16] / filename
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["weights"])
        backbone = dinov2.load_backbone(drive / "pretrained").to(device) if name == "dinov2" else None
        for index, (category, image) in enumerate(originals.items()):
            box = None
            if name == "dinov2":
                values = dinov2.pixels(image).unsqueeze(0).to(device).requires_grad_(True)
                with torch.no_grad():
                    reference = model(dinov2.embeddings(backbone, values))
                logits = model(dinov2.embeddings(backbone, values))
                torch.testing.assert_close(logits.detach(), reference)
                grade = logits.argmax()
                gradient, = torch.autograd.grad(logits[0, grade], values)
                activation = (gradient * values.detach()).abs().sum(1)[0]
            else:
                if name == "cnn":
                    values = cnn.pixels(image)
                    pool = lambda feature: feature
                else:
                    pixels, box = efficientnet.padded_pixels(image)
                    values = efficientnet.normalize(pixels)
                    pool = lambda feature: model.avgpool(feature).flatten(1)
                values = values.unsqueeze(0).to(device)
                feature_input = values.float().div(255) if name == "cnn" else values
                feature = model.features(feature_input).detach().requires_grad_(True)
                logits = model.classifier(pool(feature))
                with torch.no_grad():
                    torch.testing.assert_close(logits.detach(), model(values))
                grade = logits.argmax()
                gradient, = torch.autograd.grad(logits[0, grade], feature)
                activation = (gradient.mean(dim=(2, 3), keepdim=True) * feature.detach()).sum(1)[0].relu()
            scores = logits.detach().softmax(1)[0]
            score = scores[grade].item()
            artifact = cnn.gradcam_images(activation.cpu(), image, MODELS[name][0].IMAGE_SIZE, box)
            heat_axis, overlay_axis = axes[index, 2 * column - 1:2 * column + 1]
            method = "Input gradient × input" if name == "dinov2" else "Grad-CAM"
            status = "uncertain" if score < threshold else "accepted"
            heat_axis.set_title(f"{name} · {method}\nRaw grade {grade.item()} · {score:.2f} · {status}")
            overlay_axis.set_title("Attribution overlay")
            if artifact:
                heat = Image.open(BytesIO(b64decode(artifact["heatmap"])))
                overlay = Image.open(BytesIO(b64decode(artifact["overlay"])))
                heat_axis.imshow(heat)
                overlay_axis.imshow(Image.alpha_composite(image.resize(overlay.size).convert("RGBA"), overlay))
            else:
                heat_axis.text(.5, .5, "No spatial variation", ha="center")
        del model, backbone, logits, activation
        torch.cuda.empty_cache()
    for axis in axes.flat:
        axis.axis("off")
    fig.suptitle("Class-specific model attribution maps")
    fig.savefig(drive / "figures" / digest[:16] / "attribution_examples.png", dpi=240)
    plt.show()
    plt.close(fig)
