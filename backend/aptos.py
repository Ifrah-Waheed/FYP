"""Create deterministic stratified splits from the labelled APTOS download."""
import csv
import hashlib
import random
from collections import defaultdict
from pathlib import PurePosixPath


def read_aptos_splits(archive, labels_path):
    """Read train.csv and train.zip without extracting any image files."""
    members = {}
    for info in archive.infolist():
        name = PurePosixPath(info.filename)
        if info.is_dir() or name.suffix.lower() != ".png":
            continue
        if name.stem in members:
            raise ValueError(f"Duplicate ZIP member for image ID {name.stem}.")
        members[name.stem] = info
    seen, groups = set(), defaultdict(list)
    with labels_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key, grade = row["id_code"], int(row["diagnosis"])
            if key in seen or key not in members or not 0 <= grade <= 4:
                raise ValueError(f"Invalid, repeated or missing labelled image: {key}.")
            seen.add(key)
            info = members[key]
            groups[info.CRC, info.file_size].append((info.filename, grade))
    classes = defaultdict(list)
    excluded = 0
    for candidates in groups.values():
        if len(candidates) == 1:
            path, grade = candidates[0]
            classes[grade].append((path, grade))
            continue
        exact = defaultdict(list)
        for path, grade in candidates:
            digest = hashlib.sha256()
            with archive.open(path) as image:
                while block := image.read(1024 * 1024):
                    digest.update(block)
            exact[digest.digest()].append((path, grade))
        for matches in exact.values():
            if len({grade for _, grade in matches}) != 1:
                excluded += len(matches)
                continue
            path, grade = min(matches)
            classes[grade].append((path, grade))
            excluded += len(matches) - 1
    rng = random.Random(42)
    splits = {"train": [], "valid": [], "test": []}
    for grade in range(5):
        rows = sorted(classes[grade])
        if len(rows) < 3:
            raise ValueError(f"Grade {grade} needs at least three distinct labelled images.")
        rng.shuffle(rows)
        held_out = max(1, round(len(rows) * .15))
        splits["valid"].extend(rows[:held_out])
        splits["test"].extend(rows[held_out:2 * held_out])
        splits["train"].extend(rows[2 * held_out:])
    return splits, excluded
