"""Audit two DR archives and write a shared, duplicate-aware experiment manifest."""
import csv
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath
from zipfile import ZipFile

from PIL import Image, ImageOps


@dataclass
class Sample:
    source: str
    image_path: str
    grade: int
    split: str
    patient_id: str
    sha256: str
    dhash: str
    width: int
    height: int
    format: str


def annotations(original, aptos, labels):
    for split in ("test", "valid", "train"):
        folder = f"Diabetic Retinopathy/{split}"
        with original.open(f"{folder}/annotations.csv") as stream:
            for row in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")):
                name = row["Image name"]
                if name != PurePosixPath(name).name or "\\" in name:
                    raise ValueError(f"Invalid original image basename: {name}")
                yield "original", f"{folder}/images/{name}", row["Retinopathy grade"], split
    members = defaultdict(list)
    for name in aptos.namelist():
        if PurePosixPath(name).suffix.lower() == ".png":
            members[PurePosixPath(name).stem].append(name)
    with labels.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["id_code"]
            matches = members[key]
            yield "aptos", matches[0] if len(matches) == 1 else key, row["diagnosis"], None


def fingerprint(raw):
    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        oriented = ImageOps.exif_transpose(image)
        miniature = oriented.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
        bits = 0
        for y in range(8):
            for x in range(8):
                bits = (bits << 1) | (miniature[y * 9 + x] > miniature[y * 9 + x + 1])
        return f"{bits:016x}", *oriented.size, image.format


def group_samples(samples, distance=4):
    parent = list(range(len(samples)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def connect(left, right):
        parent[root(left)] = root(right)

    exact, patients = {}, {}
    # Five bands guarantee a shared band for any pair at Hamming distance <= 4.
    bands = defaultdict(list)
    for index, sample in enumerate(samples):
        bits = int(sample.dhash, 16)
        connect(index, exact.setdefault(sample.sha256, index))
        if sample.patient_id:
            connect(index, patients.setdefault(sample.patient_id, index))
        candidates = set()
        for shift, width in ((0, 13), (13, 13), (26, 13), (39, 13), (52, 12)):
            bucket = bands[shift, (bits >> shift) & ((1 << width) - 1)]
            candidates.update(bucket)
            bucket.append(index)
        for candidate in candidates:
            if (bits ^ int(samples[candidate].dhash, 16)).bit_count() <= distance:
                connect(index, candidate)
    groups = defaultdict(list)
    for index, sample in enumerate(samples):
        groups[root(index)].append(sample)
    return groups.values()


def prepare(original_path, aptos_path, labels, output, patient_csv=None, *, show_progress=True):
    output.mkdir(parents=True, exist_ok=True)
    patients = {}
    if patient_csv:
        with patient_csv.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["source"], row["image_path"]
                identifier = row["patient_id"].strip()
                if key in patients and patients[key] != identifier:
                    raise ValueError(f"Conflicting patient IDs for {key}")
                patients[key] = identifier
    rejected, samples = [], []
    counts = Counter()
    with ZipFile(original_path) as original, ZipFile(aptos_path) as aptos:
        archives = {"original": original, "aptos": aptos}
        rows = list(annotations(original, aptos, labels))
        repeated = Counter((source, path) for source, path, _, _ in rows)
        members = {source: Counter(archive.namelist()) for source, archive in archives.items()}
        image_members = {
            source: {name for name in entries if PurePosixPath(name).suffix.lower() in
                     {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
                     and (source == "aptos" or name.startswith("Diabetic Retinopathy/"))}
            for source, entries in members.items()
        }
        labelled = {source: {path for row_source, path, _, _ in rows if row_source == source}
                    for source in archives}
        for source, entries in image_members.items():
            rejected.extend(dict(source=source, image_path=path, reason="Image has no matching label")
                            for path in sorted(entries - labelled[source]))
        if show_progress:
            from tqdm.auto import tqdm
            rows = tqdm(rows, desc="Auditing retinal images")
        for source, path, grade, split in rows:
            counts[source] += 1
            try:
                if repeated[source, path] != 1 or members[source][path] > 1:
                    raise ValueError("Repeated annotation or archive member")
                grade = int(grade)
                if not 0 <= grade <= 4:
                    raise ValueError("Grade outside 0–4")
                raw = archives[source].read(path)
                samples.append(Sample(source, path, grade, split, patients.get((source, path), ""),
                                      hashlib.sha256(raw).hexdigest(), *fingerprint(raw)))
            except (KeyError, ValueError, OSError, Image.DecompressionBombError) as error:
                rejected.append(dict(source=source, image_path=path, reason=str(error)))
    final, pending, duplicates = [], defaultdict(list), []
    priority = {"test": 0, "valid": 1, "train": 2, None: 3}
    for group in group_samples(samples):
        ordered = sorted(group, key=lambda row: (priority[row.split], row.image_path))
        # Known patients may have distinct grades. Keep their distinct images together.
        visual_groups = list(group_samples([
            Sample(**(asdict(row) | {"patient_id": ""})) for row in ordered
        ])) if len(ordered) > 1 else [ordered]
        if any(len({row.grade for row in images}) > 1 for images in visual_groups):
            duplicates.append(dict(reason="conflicting grades in visual duplicate group",
                                   images=[asdict(row) for row in ordered]))
            continue
        chosen = {(images[0].source, images[0].image_path) for images in visual_groups}
        kept = [row for row in ordered if (row.source, row.image_path) in chosen]
        if len(ordered) != len(kept):
            duplicates.append(dict(reason="exact or perceptual duplicate",
                                   images=[asdict(row) for row in ordered],
                                   kept=[row.image_path for row in kept]))
        anchor = kept[0]
        if anchor.split:
            for row in kept:
                if row.source != "original" or row.split != anchor.split:
                    rejected.append(dict(source=row.source, image_path=row.image_path,
                                         reason="patient overlaps protected original split"))
                else:
                    final.append(row)
        else:
            pending[anchor.grade].append(kept)
    rng = random.Random(42)
    for grade in range(5):
        groups = sorted(pending[grade], key=lambda group: group[0].image_path)
        if len(groups) < 3:
            raise ValueError(f"APTOS grade {grade} has fewer than three independent groups")
        rng.shuffle(groups)
        held_out = max(1, round(len(groups) * .15))
        for index, group in enumerate(groups):
            for row in group:
                row.split = "test" if index < held_out else "valid" if index < held_out * 2 else "train"
                final.append(row)
    manifest = output / "combined.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(Sample.__annotations__))
        writer.writeheader()
        writer.writerows(asdict(row) for row in sorted(final, key=lambda row: (row.source, row.image_path)))
    distribution = Counter((row.source, row.split, row.grade) for row in final)
    before = Counter((row.source, row.grade) for row in samples)
    report = {
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "seed": 42, "perceptual_hamming_distance": 4, "annotation_counts": dict(counts),
        "archive_image_counts": {source: len(entries) for source, entries in image_members.items()},
        "valid_before_deduplication": len(samples), "final_images": len(final),
        "images_with_patient_ids": sum(bool(row.patient_id) for row in samples),
        "format_counts": dict(Counter(row.format for row in samples)),
        "valid_input_distribution": [{"source": source, "grade": grade, "count": count}
                                     for (source, grade), count in sorted(before.items())],
        "split_distribution": [{"source": source, "split": split, "grade": grade, "count": count}
                               for (source, split, grade), count in sorted(distribution.items())],
        "rejected": rejected, "duplicate_groups": duplicates,
    }
    (output / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
