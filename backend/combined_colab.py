"""Drive paths, pretrained assets, and dataset figures for the Colab notebooks."""
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile


BACKBONE_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"


def paths_for(drive):
    for folder in ("datasets/original", "datasets/aptos2019", "manifests", "pretrained",
                   "checkpoints/cnn", "checkpoints/dinov2", "checkpoints/efficientnet_b1",
                   "feature_cache", "results", "figures", "logs"):
        (drive / folder).mkdir(parents=True, exist_ok=True)
    return {"original": drive / "datasets/original/archive.zip",
            "aptos": drive / "datasets/aptos2019/train.zip"}


def runtime_info(drive, require_gpu=False):
    import psutil
    import torch

    gib = 1024 ** 3
    print(f"RAM available: {psutil.virtual_memory().available / gib:.1f} GiB")
    for path in (Path("/content"), drive):
        print(f"{path}: {shutil.disk_usage(path).free / gib:.1f} GiB free")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"{torch.cuda.get_device_name()}: {free / gib:.1f} / {total / gib:.1f} GiB GPU memory free")
    elif require_gpu:
        raise RuntimeError("Enable a GPU under Runtime → Change runtime type, then rerun setup.")
    else:
        print("CPU runtime. Select a GPU before training.")


def setup_backbone(drive):
    pretrained = drive / "pretrained"
    source = pretrained / "dinov2-source"
    weights = pretrained / "dinov2-vits14-backbone.pth"
    if not source.is_dir():
        temporary = pretrained / "dinov2-source.partial"
        if not temporary.exists():
            subprocess.run(["git", "clone", "https://github.com/facebookresearch/dinov2.git", str(temporary)],
                           check=True)
        subprocess.run(["git", "-C", str(temporary), "checkout", "--detach", BACKBONE_REVISION], check=True)
        temporary.rename(source)
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != BACKBONE_REVISION:
        raise ValueError(f"DINOv2 source must be checked out at {BACKBONE_REVISION}.")
    if not weights.is_file():
        temporary = weights.with_suffix(".partial")
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(temporary),
                        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"], check=True)
        temporary.replace(weights)


def download_aptos(destination):
    """Use a Colab secret only in the Kaggle subprocess environment."""
    from google.colab import userdata

    destination.mkdir(parents=True, exist_ok=True)
    names = ("train.zip", "train.csv")
    if all((destination / name).is_file() for name in names):
        print("Both labelled APTOS files are already present.")
        return
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle"], check=True)
    env = os.environ | {"KAGGLE_API_TOKEN": userdata.get("KAGGLE_API_TOKEN")}
    for name in names:
        if not (destination / name).is_file():
            command = ["kaggle", "competitions", "download", "-c", "aptos2019-blindness-detection",
                       "-f", name, "-p", str(destination)]
            result = subprocess.run(command, env=env, capture_output=True)
            if result.returncode:
                raise RuntimeError(f"Kaggle could not download {name}. Check that your token is valid and "
                                   "that you accepted the competition rules, or upload the file manually.")
    compressed_csv = destination / "train.csv.zip"
    if not (destination / "train.csv").is_file() and compressed_csv.is_file():
        with ZipFile(compressed_csv) as archive:
            (destination / "train.csv").write_bytes(archive.read("train.csv"))
    if missing := [name for name in names if not (destination / name).is_file()]:
        raise FileNotFoundError(f"Kaggle did not produce {missing}. Use the official manual downloads.")


def dataset_figures(manifest, paths, output):
    import random
    from collections import Counter
    from io import BytesIO

    import matplotlib.pyplot as plt
    from PIL import Image, ImageOps

    output.mkdir(parents=True, exist_ok=True)
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    audit = json.loads(manifest.with_name("audit.json").read_text(encoding="utf-8"))
    print("Annotations by source:", audit["annotation_counts"])
    print("Final images:", len(rows), "| Removed:", sum(audit["annotation_counts"].values()) - len(rows))
    print("Duplicate/conflict groups:", len(audit["duplicate_groups"]))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for axis, key, value in zip(axes.flat, ("source", "source", None, "split", "split", "split"),
                               ("original", "aptos", "combined", "train", "valid", "test")):
        if key == "source":
            counts = {row["grade"]: row["count"] for row in audit["valid_input_distribution"]
                      if row["source"] == value}
        else:
            counts = Counter(int(row["grade"]) for row in rows if key is None or row[key] == value)
        axis.bar(range(5), [counts[grade] for grade in range(5)])
        axis.set(title=value.title(), xlabel="DR grade", ylabel="Images", xticks=range(5))
    fig.savefig(output / "dataset_distribution.png", dpi=240)
    plt.show()
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    for key in ("width", "height"):
        axis.hist([int(row[key]) for row in rows], bins=35, alpha=.55, label=key.title())
    axis.set(xlabel="Native pixels", ylabel="Images")
    axis.legend()
    fig.savefig(output / "image_dimensions.png", dpi=240)
    plt.show()
    plt.close(fig)
    rng = random.Random(42)
    fig, axes = plt.subplots(4, 5, figsize=(13, 10), layout="constrained")
    for grade in range(5):
        candidates = [row for row in rows if row["split"] == "train" and int(row["grade"]) == grade]
        row = rng.choice(candidates)
        with ZipFile(paths[row["source"]]) as archive:
            with Image.open(BytesIO(archive.read(row["image_path"]))) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
        images = [image] + [ImageOps.pad(image, (size, size), resampling)
                            for size, resampling in ((160, Image.Resampling.BILINEAR),
                                                     (224, Image.Resampling.BICUBIC),
                                                     (240, Image.Resampling.BILINEAR))]
        for axis, pixels, label in zip(axes[:, grade], images, ("Original", "CNN", "DINOv2", "EfficientNet-B1")):
            axis.imshow(pixels)
            axis.set_title(f"Grade {grade} · {label}")
            axis.axis("off")
    fig.savefig(output / "sample_preprocessing.png", dpi=240)
    plt.show()
    plt.close(fig)
