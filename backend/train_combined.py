"""Train RetinaCare models from the same audited manifest on a CUDA runtime."""
import csv
import copy
import hashlib
import io
import json
import random
import time
from contextlib import ExitStack
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm.auto import tqdm

from . import cnn, dinov2, efficientnet
from .screening import GRADES
from .train_cnn import classification_metrics
from .train_efficientnet import set_stage

MODELS = {
    "cnn": (cnn, "dr-cnn-combined-v2.pt", 32),
    "dinov2": (dinov2, "dr-dinov2-combined-v2.pt", 64),
    "efficientnet_b1": (efficientnet, "dr-efficientnet-b1-combined-v1.pt", 16),
}


def gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU under Runtime → Change runtime type in Colab.")
    return torch.device("cuda")


def manifest_rows(manifest):
    raw = manifest.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    audit = json.loads(manifest.with_name("audit.json").read_text(encoding="utf-8"))
    if digest != audit["manifest_sha256"]:
        raise ValueError("Manifest hash differs from the audit report.")
    return list(csv.DictReader(raw.decode("utf-8").splitlines())), digest


def atomic_save(value, path):
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(value, temporary)
    temporary.replace(path)


class ManifestImages(Dataset):
    def __init__(self, rows, archives, name, augment=False):
        self.rows, self.archives, self.name, self.augment = rows, archives, name, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        raw = self.archives[row["source"]].read(row["image_path"])
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Image changed since audit: {row['image_path']}")
        with Image.open(io.BytesIO(raw)) as image:
            if self.name == "cnn":
                pixels = cnn.pixels(image)
            elif self.name == "dinov2":
                pixels = dinov2.pixels(image)
            else:
                pixels = efficientnet.normalize(efficientnet.padded_pixels(image)[0])
        if self.augment and torch.rand(()) < .5:
            pixels = pixels.flip(-1)
        return pixels, int(row["grade"])


def dino_features(dataset, backbone_path, cache, device, batch_size):
    with (backbone_path / "dinov2-vits14-backbone.pth").open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    from .combined_colab import BACKBONE_REVISION

    cache = cache / f"vit-s14-{BACKBONE_REVISION[:12]}-{digest}-cls-mean-imagenet224-v1"
    cache.mkdir(parents=True, exist_ok=True)
    backbone = None
    vectors = []
    index = 0
    progress = tqdm(total=len(dataset), desc="DINOv2 feature cache")
    with progress, torch.inference_mode():
        while index < len(dataset):
            rows = dataset.rows[index:index + batch_size]
            paths = [cache / f"{row['sha256']}.pt" for row in rows]
            missing = [offset for offset, path in enumerate(paths) if not path.is_file()]
            if missing:
                if backbone is None:
                    backbone = dinov2.load_backbone(backbone_path).to(device)
                images = None
                try:
                    images = torch.stack([dataset[index + offset][0] for offset in missing]).to(device)
                    extracted = dinov2.embeddings(backbone, images).float().cpu()
                except torch.OutOfMemoryError:
                    if batch_size == 1:
                        raise
                    batch_size = max(1, batch_size // 2)
                    del images
                    torch.cuda.empty_cache()
                    continue
                del images
                for offset, vector in zip(missing, extracted):
                    atomic_save(vector.clone(), paths[offset])
            for path in paths:
                vector = torch.load(path, weights_only=True, map_location="cpu")
                if vector.shape != (dinov2.FEATURES,) or not vector.isfinite().all():
                    raise ValueError(f"Invalid cached embedding: {path.name}")
                vectors.append(vector)
            index += len(rows)
            progress.update(len(rows))
    del backbone
    return TensorDataset(torch.stack(vectors), torch.tensor([int(row["grade"]) for row in dataset.rows]))


def model_for(name, pretrained=False):
    if name == "cnn":
        return cnn.RetinalCNN()
    if name == "dinov2":
        return nn.Linear(dinov2.FEATURES, len(GRADES))
    return efficientnet.build_model(pretrained=pretrained)


def pass_batches(model, dataset, batch_size, device, loss_fn, optimizer=None, scaler=None, stage=None):
    training = optimizer is not None
    model.train(training)
    if training and stage is not None:
        model.features.eval()
        if stage:
            model.features[-3:].train()
    matrix = torch.zeros((5, 5), dtype=torch.float64)
    total_loss = 0.0
    with torch.set_grad_enabled(training):
        for values, labels in tqdm(DataLoader(dataset, batch_size=batch_size, shuffle=training),
                                  desc="Train" if training else "Validation", leave=False):
            values, labels = values.to(device), labels.to(device)
            with torch.autocast(device_type="cuda", enabled=training):
                logits = model(values)
                loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * len(labels)
            outcomes = (labels * 5 + logits.detach().argmax(1)).cpu()
            matrix += torch.bincount(outcomes, minlength=25).reshape(5, 5)
    return classification_metrics(matrix) | {"loss": total_loss / len(dataset)}


def train(name, manifest, paths, drive, *, epochs=30, batch_size=None, embedding_batch=16):
    device = gpu()
    rows, digest = manifest_rows(manifest)
    module, filename, default_batch = MODELS[name]
    batch_size = batch_size or default_batch
    if not 1 <= epochs <= 30 or batch_size < 1 or embedding_batch < 1:
        raise ValueError("Use 1–30 epochs and positive batch sizes.")
    folder = drive / "checkpoints" / name / digest[:16]
    folder.mkdir(parents=True, exist_ok=True)
    log_dir = drive / "logs" / digest[:16]
    log_dir.mkdir(parents=True, exist_ok=True)
    latest, best = folder / "resume.pt", folder / filename
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    with ExitStack() as stack:
        archives = {key: stack.enter_context(ZipFile(path)) for key, path in paths.items()}
        train_rows, valid_rows = ([row for row in rows if row["split"] == split] for split in ("train", "valid"))
        training = ManifestImages(train_rows, archives, name, augment=name != "dinov2")
        validation = ManifestImages(valid_rows, archives, name)
        if name == "dinov2":
            training, validation = [
                dino_features(dataset, drive / "pretrained", drive / "feature_cache", device, embedding_batch)
                for dataset in (training, validation)
            ]
        counts = torch.bincount(torch.tensor([int(row["grade"]) for row in train_rows], dtype=torch.long), minlength=5)
        if not len(validation) or (counts == 0).any():
            raise ValueError("Training requires all five grades and a nonempty validation split.")
        weights = counts.float().rsqrt().to(device)
        loss_fn = nn.CrossEntropyLoss(weight=weights / weights.mean())
        model = model_for(name, pretrained=not latest.exists()).to(device)
        scaler = torch.amp.GradScaler("cuda")
        state = torch.load(latest, weights_only=True, map_location="cpu") if latest.exists() else None
        if state and state["manifest_sha256"] != digest:
            raise ValueError("Resume checkpoint belongs to a different manifest.")
        history = state["history"] if state else []
        log = log_dir / f"{name}.json"
        if state:
            log.write_text(json.dumps(history, indent=2), encoding="utf-8")
            batch_size = min(batch_size, state.get("batch_size", batch_size))
        best_score = state["best_score"] if state else -float("inf")
        stale = state["stale"] if state else 0
        if state and state.get("early_stopped"):
            return best
        stage = None
        print(model)
        for epoch in range(len(history), epochs):
            fine_tune = name == "efficientnet_b1" and epoch >= 5
            if stage != fine_tune:
                optimizer = (set_stage(model, fine_tune) if name == "efficientnet_b1" else
                             torch.optim.AdamW(model.parameters(), lr=.002 if name == "dinov2" else .001))
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2)
                if stage is not None:
                    stale = 0
                stage = fine_tune
                print("Parameters:", sum(p.numel() for p in model.parameters()),
                      "Trainable:", sum(p.numel() for p in model.parameters() if p.requires_grad))
            if state:
                model.load_state_dict(state["weights"])
                scaler.load_state_dict(state["scaler"])
                if state["stage"] == stage:
                    optimizer.load_state_dict(state["optimizer"])
                    scheduler.load_state_dict(state["scheduler"])
                else:
                    stale = 0
                torch.set_rng_state(state["rng"])
                torch.cuda.set_rng_state_all(state["cuda_rng"])
                state = None
            start = time.perf_counter()
            before = {
                "weights": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                "optimizer": copy.deepcopy(optimizer.state_dict()), "scaler": scaler.state_dict(),
                "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
            }
            while True:
                try:
                    train_stats = pass_batches(model, training, batch_size, device, loss_fn, optimizer, scaler,
                                               stage=fine_tune if name == "efficientnet_b1" else None)
                    valid_stats = pass_batches(model, validation, batch_size, device, loss_fn)
                    break
                except torch.OutOfMemoryError:
                    if batch_size == 1:
                        raise
                    batch_size = max(1, batch_size // 2)
                    print(f"CUDA memory exhausted. Retrying epoch with batch size {batch_size}.")
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                model.load_state_dict(before["weights"])
                optimizer.load_state_dict(copy.deepcopy(before["optimizer"]))
                scaler.load_state_dict(before["scaler"])
                torch.set_rng_state(before["rng"])
                torch.cuda.set_rng_state_all(before["cuda_rng"])
            qwk = valid_stats["quadratic_weighted_kappa"]
            score = qwk if qwk is not None else -2.0
            rates = [group["lr"] for group in optimizer.param_groups]
            scheduler.step(score)
            entry = dict(epoch=epoch + 1, train=train_stats, valid=valid_stats,
                         learning_rates=rates, seconds=time.perf_counter() - start,
                         batch_size=batch_size, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
            history.append(entry)
            payload = dict(architecture=module.ARCHITECTURE, image_size=module.IMAGE_SIZE,
                           grades=list(GRADES), manifest_sha256=digest, weights=model.state_dict(),
                           parameters=sum(p.numel() for p in model.parameters()), trainable=entry["trainable"])
            if score > best_score:
                atomic_save(payload, best)
                best_score, stale = score, 0
                print("Best checkpoint:", best)
            else:
                stale += 1
            early_stopped = stale >= 6 and (name != "efficientnet_b1" or fine_tune)
            atomic_save(payload | dict(optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                                       scheduler=scheduler.state_dict(), history=history, stage=stage,
                                       rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                                       best_score=best_score, stale=stale, early_stopped=early_stopped,
                                       batch_size=batch_size), latest)
            log.write_text(json.dumps(history, indent=2), encoding="utf-8")
            print(json.dumps(entry))
            if early_stopped:
                break
    return best
